"""Qdrant Store adapter: SQLite system of record + Qdrant dense vector index.

Documents, chunks, generations, BM25 (FTS5), and ACL metadata live in the embedded SQLite store
(so every Store-port operation, including erasure and rollback, behaves exactly like
:class:`EmbeddedStore`). Dense retrieval is delegated to Qdrant with tenant / collection /
generation / ACL / metadata filters pushed into the Qdrant query, then hydrated from SQLite and
re-checked in Python (defense in depth).

``url=":memory:"`` uses qdrant-client's embedded local mode (handy for tests and demos).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from anchor.core.errors import AnchorError
from anchor.core.errors import ValidationError as AnchorValidationError
from anchor.core.models import Principal, ScoredChunk
from anchor.security.acl import (
    _SAFE_META_KEY,
    is_principal_authorized,
    matches_metadata_filter,
    validate_metadata_filter,
)
from anchor.store.embedded import EmbeddedStore, T

_POINT_NAMESPACE = uuid.UUID("6f1d3c2e-8a4b-4f7e-9c1d-2b5a7e9f0c11")


def _metadata_token(key: str, value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return hashlib.sha256(json.dumps([key, value]).encode()).hexdigest()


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
        values = value if isinstance(value, list) else [value]
        must.append({"key": "metadata_tokens", "match": {"any": [_metadata_token(key, v) for v in values]}})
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
        self._sync_lock = asyncio.Lock()
        self._sync_ready = False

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
        missing = not await self._client.collection_exists(self.qdrant_collection)
        # Persist the rebuild before creating the remote collection. If the process
        # stops after creation, the next startup sees the pending changes.
        await self._prepare_changes(rebuild=missing)
        if missing:
            await self._client.create_collection(
                collection_name=self.qdrant_collection,
                vectors_config=models.VectorParams(size=self.embedding_dim, distance=models.Distance.COSINE),
            )
            if self.url != ":memory:":
                for field in ("tenant_id", "collection_id", "generation_id", "document_id"):
                    await self._client.create_payload_index(
                        self.qdrant_collection, field_name=field,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
        self._sync_ready = True
        await self._drain_changes()

    async def _prepare_changes(self, *, rebuild: bool) -> None:
        def setup(conn: sqlite3.Connection) -> None:
            first_open = conn.execute("SELECT 1 FROM sqlite_master WHERE name='vector_changes'").fetchone() is None
            conn.execute("CREATE TABLE IF NOT EXISTS vector_changes (revision INTEGER PRIMARY KEY AUTOINCREMENT, "
                         "tenant_id TEXT, collection_id TEXT, generation_id TEXT, chunk_id TEXT, "
                         "UNIQUE(tenant_id, collection_id, generation_id, chunk_id))")
            keys = ("tenant_id", "collection_id", "generation_id", "chunk_id")
            columns = ", ".join(keys)
            for event in ("INSERT", "UPDATE", "DELETE"):
                row = "old" if event == "DELETE" else "new"
                values = ", ".join(f"{row}.{key}" for key in keys)
                conn.execute(f"CREATE TRIGGER IF NOT EXISTS vector_change_{event} AFTER {event} ON chunks "
                             f"WHEN {row}.is_parent=0 BEGIN INSERT INTO vector_changes ({columns}) VALUES ({values}) "
                             f"ON CONFLICT ({columns}) DO UPDATE SET revision=(SELECT IFNULL(MAX(revision),0)+1 FROM vector_changes); END")
            if rebuild or first_open:
                conn.execute(f"INSERT OR REPLACE INTO vector_changes ({columns}) SELECT {columns} FROM chunks WHERE is_parent=0")

        await super()._write(setup)

    async def _write(self, fn: Callable[..., T], *args: Any) -> T:
        result = await super()._write(fn, *args)
        if self._sync_ready:
            await self._drain_changes()
        return result

    async def _drain_changes(self) -> None:
        async with self._sync_lock:
            while True:
                rows = await self._read(lambda conn: conn.execute(
                    "SELECT v.revision, v.tenant_id AS t, v.collection_id AS c, v.generation_id AS g, "
                    "v.chunk_id AS id, ch.* FROM vector_changes v LEFT JOIN chunks ch "
                    "USING(tenant_id,collection_id,generation_id,chunk_id) ORDER BY v.revision LIMIT 128"
                ).fetchall())
                if not rows:
                    return
                points, removed = [], []
                for row in rows:
                    pid = _point_id(row["t"], row["c"], row["g"], row["id"])
                    if row["document_id"] is None:
                        removed.append(pid)
                        continue
                    chunk = self._row_to_chunk(row)
                    payload = {"tenant_id": row["t"], "collection_id": row["c"], "generation_id": row["g"],
                               "document_id": chunk.document_id, "chunk_id": chunk.chunk_id, "is_parent": False,
                               "metadata": chunk.metadata, "metadata_tokens": [_metadata_token(k, v) for k, v in chunk.metadata.items()],
                               **chunk.acl.model_dump()}
                    if row["embedding_blob"] is None:
                        # Pre-migration chunks have vectors only in Qdrant.
                        await self._client.set_payload(self.qdrant_collection, payload, points=[pid], wait=True)
                    else:
                        points.append(self._models.PointStruct(id=pid, payload=payload,
                                      vector=np.frombuffer(row["embedding_blob"], dtype=np.float32).tolist()))
                if points:
                    await self._client.upsert(self.qdrant_collection, points=points, wait=True)
                if removed:
                    await self._client.delete(self.qdrant_collection, points_selector=removed, wait=True)
                await super()._write(lambda conn, revisions: conn.executemany(
                    "DELETE FROM vector_changes WHERE revision=?", revisions
                ).rowcount, [(r["revision"],) for r in rows])

    async def close(self) -> None:
        self._sync_ready = False
        if self._client is not None:
            await self._client.close()
            self._client = None
        await super().close()

    def _filter(self, conditions: dict[str, Any]) -> Any:
        return self._models.Filter.model_validate(conditions)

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
        await self._drain_changes()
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
            if not matches_metadata_filter(chunk.metadata, metadata_filter):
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
