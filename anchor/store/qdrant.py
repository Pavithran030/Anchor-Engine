"""Qdrant Store adapter: SQLite system of record + Qdrant dense vector index.

Documents, chunks, generations, BM25 (FTS5), and ACL metadata live in the embedded SQLite store
(so every Store-port operation, including erasure and rollback, behaves exactly like
:class:`EmbeddedStore`). Dense retrieval is delegated to Qdrant with tenant / collection /
generation / ACL / metadata filters pushed into the Qdrant query, then hydrated from SQLite and
re-checked in Python (defense in depth).

``url=":memory:"`` uses qdrant-client's embedded local mode (handy for tests and demos).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from anchor.core.errors import AnchorError
from anchor.core.errors import ValidationError as AnchorValidationError
from anchor.core.models import ChunkRecord, DocumentRecord, Principal, ScoredChunk
from anchor.security.acl import _SAFE_META_KEY, is_principal_authorized, validate_metadata_filter
from anchor.store.embedded import EmbeddedStore

_POINT_NAMESPACE = uuid.UUID("6f1d3c2e-8a4b-4f7e-9c1d-2b5a7e9f0c11")


def build_qdrant_acl_filter_dict(
    *,
    tenant_id: str,
    collection_id: str,
    generation_id: str,
    principal: Principal,
    require_acl: bool = True,
    metadata_filter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Qdrant filter payload enforcing tenant, collection, generation, ACL, and metadata."""
    must: list[dict[str, Any]] = [
        {"key": "tenant_id", "match": {"value": tenant_id}},
        {"key": "collection_id", "match": {"value": collection_id}},
        {"key": "generation_id", "match": {"value": generation_id}},
        {"key": "is_parent", "match": {"value": False}},
    ]
    if require_acl:
        should: list[dict[str, Any]] = [
            {"key": "visibility", "match": {"value": "public"}},
            {"key": "owner_id", "match": {"value": principal.user_id}},
            {"key": "allowed_users", "match": {"any": [principal.user_id]}},
        ]
        if principal.roles:
            should.append({"key": "allowed_roles", "match": {"any": sorted(set(principal.roles))}})
        must.append({"should": should})
    validate_metadata_filter(metadata_filter)
    for key, value in sorted((metadata_filter or {}).items()):
        if not _SAFE_META_KEY.match(key):
            raise AnchorValidationError(f"Unsupported metadata filter key: {key!r}")
        path = f"metadata.{key}"
        if isinstance(value, list):
            if not value:
                must.append({"key": "tenant_id", "match": {"any": []}})
                continue
            must.append({"key": path, "match": {"any": value}})
        elif value is None:
            must.append({"is_null": {"key": path}})
        else:
            must.append({"key": path, "match": {"value": value}})
    return {"must": must}


def _point_id(tenant_id: str, collection_id: str, generation_id: str, chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{tenant_id}|{collection_id}|{generation_id}|{chunk_id}"))


class QdrantStore(EmbeddedStore):
    """Store port backed by SQLite (records, BM25) plus Qdrant (dense vectors)."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        url: str = "http://localhost:6333",
        api_key: str | None = None,
        qdrant_collection: str = "anchor_chunks",
        embedding_dim: int = 384,
    ) -> None:
        super().__init__(db_path)
        self.url = url
        self.api_key = api_key
        self.qdrant_collection = qdrant_collection
        self.embedding_dim = embedding_dim
        self._client: Any = None
        self._models: Any = None

    async def initialize(self) -> None:
        try:
            from qdrant_client import AsyncQdrantClient, models
        except ImportError as exc:
            raise AnchorError(
                "QdrantStore requires optional extra 'anchor-rag[qdrant]' (qdrant-client)."
            ) from exc
        await super().initialize()
        self._models = models
        if self.url == ":memory:":
            self._client = AsyncQdrantClient(location=":memory:")
        else:
            self._client = AsyncQdrantClient(url=self.url, api_key=self.api_key)
        if not await self._client.collection_exists(self.qdrant_collection):
            await self._client.create_collection(
                collection_name=self.qdrant_collection,
                vectors_config=models.VectorParams(size=self.embedding_dim, distance=models.Distance.COSINE),
            )
            if self.url == ":memory:":
                return  # payload indexes are a no-op in qdrant-client's local mode
            for field, schema in (
                ("tenant_id", models.PayloadSchemaType.KEYWORD),
                ("collection_id", models.PayloadSchemaType.KEYWORD),
                ("generation_id", models.PayloadSchemaType.KEYWORD),
                ("document_id", models.PayloadSchemaType.KEYWORD),
            ):
                await self._client.create_payload_index(
                    self.qdrant_collection, field_name=field, field_schema=schema
                )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
        await super().close()

    def _filter(self, conditions: dict[str, Any]) -> Any:
        return self._models.Filter.model_validate(conditions)

    async def _delete_points(self, tenant_id: str, collection_id: str, document_ids: list[str]) -> None:
        if not document_ids:
            return
        await self._client.delete(
            collection_name=self.qdrant_collection,
            points_selector=self._models.FilterSelector(
                filter=self._filter(
                    {
                        "must": [
                            {"key": "tenant_id", "match": {"value": tenant_id}},
                            {"key": "collection_id", "match": {"value": collection_id}},
                            {"key": "document_id", "match": {"any": document_ids}},
                        ]
                    }
                )
            ),
            wait=True,
        )

    async def _doc_ids_where(self, tenant_id: str, collection_id: str, column: str, value: str) -> list[str]:
        assert column in {"document_id", "source_uri", "owner_id"}

        def _q(conn: Any) -> list[str]:
            rows = conn.execute(
                f"SELECT DISTINCT document_id FROM documents WHERE tenant_id = ? AND collection_id = ? AND {column} = ?",
                (tenant_id, collection_id, value),
            ).fetchall()
            return [str(r["document_id"]) for r in rows]

        return await self._read(_q)

    # ------------------------------------------------------------------ writes

    async def upsert_document_and_chunks(
        self,
        document: DocumentRecord,
        chunks: list[ChunkRecord],
        *,
        generation_id: str | None = None,
    ) -> tuple[int, int]:
        col = await self.ensure_collection(document.tenant_id, document.collection_id)
        gen_id = generation_id or document.generation_id or col.active_generation_id
        t_id, c_id = document.tenant_id, document.collection_id
        await self._client.delete(
            collection_name=self.qdrant_collection,
            points_selector=self._models.FilterSelector(
                filter=self._filter(
                    {
                        "must": [
                            {"key": "tenant_id", "match": {"value": t_id}},
                            {"key": "collection_id", "match": {"value": c_id}},
                            {"key": "generation_id", "match": {"value": gen_id}},
                            {"key": "document_id", "match": {"value": document.document_id}},
                        ]
                    }
                )
            ),
            wait=True,
        )
        points = [
            self._models.PointStruct(
                id=_point_id(t_id, c_id, gen_id, c.chunk_id),
                vector=[float(x) for x in c.embedding],
                payload={
                    "tenant_id": t_id,
                    "collection_id": c_id,
                    "generation_id": gen_id,
                    "document_id": document.document_id,
                    "chunk_id": c.chunk_id,
                    "is_parent": c.is_parent,
                    "visibility": c.acl.visibility,
                    "owner_id": c.acl.owner_id,
                    "allowed_users": list(c.acl.allowed_users),
                    "allowed_roles": list(c.acl.allowed_roles),
                    "metadata": c.metadata,
                },
            )
            for c in chunks
            if c.embedding is not None and not c.is_parent
        ]
        if points:
            await self._client.upsert(collection_name=self.qdrant_collection, points=points, wait=True)
        # Vectors are served from Qdrant, so SQLite keeps records without embedding blobs.
        stripped = [c.model_copy(update={"embedding": None}) for c in chunks]
        return await super().upsert_document_and_chunks(document, stripped, generation_id=gen_id)

    async def _delete_and_sync(self, tenant_id: str, collection_id: str, column: str, value: str) -> int:
        doc_ids = await self._doc_ids_where(tenant_id, collection_id, column, value)
        await self._delete_points(tenant_id, collection_id, doc_ids)
        return await self._delete_where(tenant_id, collection_id, column, value)

    async def delete_document(self, tenant_id: str, collection_id: str, document_id: str) -> int:
        return await self._delete_and_sync(tenant_id, collection_id, "document_id", document_id)

    async def delete_by_source(self, tenant_id: str, collection_id: str, source_uri: str) -> int:
        return await self._delete_and_sync(tenant_id, collection_id, "source_uri", source_uri)

    async def delete_by_owner(self, tenant_id: str, collection_id: str, owner_id: str) -> int:
        return await self._delete_and_sync(tenant_id, collection_id, "owner_id", owner_id)

    async def update_document_acl(
        self, tenant_id: str, collection_id: str, document_id: str, acl: dict[str, Any]
    ) -> bool:
        ok = await super().update_document_acl(tenant_id, collection_id, document_id, acl)
        if ok:
            await self._client.set_payload(
                collection_name=self.qdrant_collection,
                payload={
                    "visibility": acl.get("visibility", "restricted"),
                    "owner_id": acl.get("owner_id"),
                    "allowed_users": list(acl.get("allowed_users") or []),
                    "allowed_roles": list(acl.get("allowed_roles") or []),
                },
                points=self._filter(
                    {
                        "must": [
                            {"key": "tenant_id", "match": {"value": tenant_id}},
                            {"key": "collection_id", "match": {"value": collection_id}},
                            {"key": "document_id", "match": {"value": document_id}},
                        ]
                    }
                ),
                wait=True,
            )
        return ok

    async def reset_collection(self, tenant_id: str, collection_id: str) -> None:
        await self._client.delete(
            collection_name=self.qdrant_collection,
            points_selector=self._models.FilterSelector(
                filter=self._filter(
                    {
                        "must": [
                            {"key": "tenant_id", "match": {"value": tenant_id}},
                            {"key": "collection_id", "match": {"value": collection_id}},
                        ]
                    }
                )
            ),
            wait=True,
        )
        await super().reset_collection(tenant_id, collection_id)

    async def purge_generations(
        self, tenant_id: str, collection_id: str, *, keep_retired: int = 1
    ) -> int:
        before = {g.generation_id for g in await self.list_generations(tenant_id, collection_id)}
        purged = await super().purge_generations(tenant_id, collection_id, keep_retired=keep_retired)
        after = {g.generation_id for g in await self.list_generations(tenant_id, collection_id)}
        gone = sorted(before - after)
        if gone:
            await self._client.delete(
                collection_name=self.qdrant_collection,
                points_selector=self._models.FilterSelector(
                    filter=self._filter(
                        {
                            "must": [
                                {"key": "tenant_id", "match": {"value": tenant_id}},
                                {"key": "collection_id", "match": {"value": collection_id}},
                                {"key": "generation_id", "match": {"any": gone}},
                            ]
                        }
                    )
                ),
                wait=True,
            )
        return purged

    # ------------------------------------------------------------------ dense retrieval

    async def search_dense(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        query_embedding: list[float],
        principal: Principal,
        top_k: int = 20,
        metadata_filter: dict[str, Any] | None = None,
        require_acl: bool = True,
        generation_id: str | None = None,
    ) -> list[ScoredChunk]:
        if not query_embedding:
            return []
        gen_id = generation_id or await self._read(
            lambda conn: self._active_generation_sync(conn, tenant_id, collection_id)
        )
        if gen_id is None:
            return []
        flt = build_qdrant_acl_filter_dict(
            tenant_id=tenant_id,
            collection_id=collection_id,
            generation_id=gen_id,
            principal=principal,
            require_acl=require_acl,
            metadata_filter=metadata_filter,
        )
        res = await self._client.query_points(
            collection_name=self.qdrant_collection,
            query=[float(x) for x in query_embedding],
            query_filter=self._filter(flt),
            limit=top_k,
            with_payload=["chunk_id"],
        )
        hits = [(float(p.score), str((p.payload or {}).get("chunk_id", ""))) for p in res.points]
        ids = [cid for _, cid in hits if cid]
        if not ids:
            return []

        def _hydrate(conn: Any) -> list[Any]:
            placeholders = ",".join("?" for _ in ids)
            return conn.execute(
                f"SELECT * FROM chunks WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? "
                f"AND chunk_id IN ({placeholders})",
                [tenant_id, collection_id, gen_id, *ids],
            ).fetchall()

        by_id = {str(r["chunk_id"]): self._row_to_chunk(r) for r in await self._read(_hydrate)}
        out: list[ScoredChunk] = []
        rank = 0
        for score, cid in sorted(hits, key=lambda h: (-h[0], h[1])):
            chunk = by_id.get(cid)
            if chunk is None:
                continue
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            rank += 1
            out.append(
                ScoredChunk(
                    chunk=chunk,
                    dense_score=score,
                    dense_rank=rank,
                    why={"dense_cosine": round(score, 4), "dense_rank": rank},
                )
            )
        return out
