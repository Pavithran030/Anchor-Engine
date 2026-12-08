"""Qdrant Store adapter (optional scalable vector + payload ACL filter adapter)."""

from __future__ import annotations

from typing import Any

from anchor.core.errors import AnchorError
from anchor.core.models import (
    ACL,
    ChunkRecord,
    CollectionInfo,
    DocumentRecord,
    IndexGeneration,
    Principal,
    ScoredChunk,
    new_id,
)
from anchor.security.acl import is_principal_authorized
from anchor.store._utils import compute_collection_fingerprint


def build_qdrant_acl_filter_dict(
    *,
    tenant_id: str,
    collection_id: str,
    generation_id: str,
    principal: Principal,
    require_acl: bool = True,
) -> dict[str, Any]:
    """Build a Qdrant filter payload enforcing tenant, collection, generation, and ACLs."""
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
            should.append({"key": "allowed_roles", "match": {"any": list(set(principal.roles))}})
        must.append({"should": should})
    return {"must": must}


class QdrantStore:
    """Qdrant vector store adapter implementing Anchor's Store port."""

    def __init__(self, url: str = "http://localhost:6333", *, qdrant_collection: str = "anchor_chunks") -> None:
        self.url = url
        self.qdrant_collection = qdrant_collection
        self._client: Any = None
        self._collections: dict[tuple[str, str], CollectionInfo] = {}

    async def initialize(self) -> None:
        try:
            from qdrant_client import AsyncQdrantClient  # type: ignore[import-not-found]
        except ImportError as exc:
            raise AnchorError(
                "QdrantStore requires optional extra 'anchor-engine[qdrant]' (qdrant-client)."
            ) from exc
        self._client = AsyncQdrantClient(url=self.url)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def ensure_collection(
        self, tenant_id: str, collection_id: str, *, config_json: dict[str, Any] | None = None
    ) -> CollectionInfo:
        key = (tenant_id, collection_id)
        if key not in self._collections:
            self._collections[key] = CollectionInfo(
                tenant_id=tenant_id,
                collection_id=collection_id,
                active_generation_id=new_id("gen"),
                version_fingerprint=compute_collection_fingerprint([]),
                config_json=dict(config_json or {}),
            )
        return self._collections[key]

    async def get_collection(self, tenant_id: str, collection_id: str) -> CollectionInfo | None:
        return self._collections.get((tenant_id, collection_id))

    async def list_collections(self, tenant_id: str) -> list[CollectionInfo]:
        return [c for (t, _), c in self._collections.items() if t == tenant_id]

    async def update_collection_settings(
        self, tenant_id: str, collection_id: str, updates: dict[str, Any]
    ) -> CollectionInfo:
        col = await self.ensure_collection(tenant_id, collection_id)
        for k, v in updates.items():
            if hasattr(col, k):
                setattr(col, k, v)
        return col

    async def create_generation(self, tenant_id: str, collection_id: str) -> IndexGeneration:
        return IndexGeneration(
            generation_id=new_id("gen"), tenant_id=tenant_id, collection_id=collection_id
        )

    async def activate_generation(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> CollectionInfo:
        col = await self.ensure_collection(tenant_id, collection_id)
        col.active_generation_id = generation_id
        return col

    async def rollback_generation(
        self, tenant_id: str, collection_id: str, target_generation_id: str | None = None
    ) -> CollectionInfo:
        if target_generation_id is None:
            raise AnchorError("QdrantStore requires explicit target_generation_id")
        return await self.activate_generation(tenant_id, collection_id, target_generation_id)

    async def list_generations(self, tenant_id: str, collection_id: str) -> list[IndexGeneration]:
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            return []
        return [
            IndexGeneration(
                generation_id=col.active_generation_id,
                tenant_id=tenant_id,
                collection_id=collection_id,
                status="active",
            )
        ]

    async def upsert_document_and_chunks(
        self,
        document: DocumentRecord,
        chunks: list[ChunkRecord],
        *,
        generation_id: str | None = None,
    ) -> tuple[int, int]:
        col = await self.ensure_collection(document.tenant_id, document.collection_id)
        gen_id = generation_id or col.active_generation_id
        points = []
        for c in chunks:
            if c.embedding is None:
                continue
            points.append(
                {
                    "id": c.chunk_id,
                    "vector": c.embedding,
                    "payload": {
                        "tenant_id": c.tenant_id,
                        "collection_id": c.collection_id,
                        "generation_id": gen_id,
                        "document_id": c.document_id,
                        "text": c.text,
                        "display_name": c.display_name,
                        "is_parent": c.is_parent,
                        "visibility": c.acl.visibility,
                        "owner_id": c.acl.owner_id,
                        "allowed_users": c.acl.allowed_users,
                        "allowed_roles": c.acl.allowed_roles,
                        "metadata": c.metadata,
                    },
                }
            )
        if points and self._client is not None:
            await self._client.upsert(collection_name=self.qdrant_collection, points=points)
        return len(points), 0

    async def get_existing_chunk_hashes(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> dict[str, str]:
        return {}

    async def get_document(
        self, tenant_id: str, collection_id: str, document_id: str
    ) -> DocumentRecord | None:
        return None

    async def list_documents(
        self, tenant_id: str, collection_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[DocumentRecord]:
        return []

    async def delete_document(self, tenant_id: str, collection_id: str, document_id: str) -> int:
        return 0

    async def delete_by_source(self, tenant_id: str, collection_id: str, source_uri: str) -> int:
        return 0

    async def delete_by_owner(self, tenant_id: str, collection_id: str, owner_id: str) -> int:
        return 0

    async def update_document_acl(
        self, tenant_id: str, collection_id: str, document_id: str, acl: dict[str, Any]
    ) -> bool:
        return False

    async def reset_collection(self, tenant_id: str, collection_id: str) -> None:
        self._collections.pop((tenant_id, collection_id), None)

    async def search_sparse(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        query: str,
        principal: Principal,
        top_k: int = 20,
        metadata_filter: dict[str, Any] | None = None,
        require_acl: bool = True,
        generation_id: str | None = None,
    ) -> list[ScoredChunk]:
        return []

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
        col = await self.get_collection(tenant_id, collection_id)
        if col is None or self._client is None:
            return []
        gen_id = generation_id or col.active_generation_id
        flt = build_qdrant_acl_filter_dict(
            tenant_id=tenant_id,
            collection_id=collection_id,
            generation_id=gen_id,
            principal=principal,
            require_acl=require_acl,
        )
        hits = await self._client.search(
            collection_name=self.qdrant_collection,
            query_vector=query_embedding,
            query_filter=flt,
            limit=top_k,
        )
        out: list[ScoredChunk] = []
        for idx, hit in enumerate(hits, start=1):
            p = hit.payload or {}
            acl = ACL(
                visibility=p.get("visibility", "restricted"),
                owner_id=p.get("owner_id"),
                allowed_users=p.get("allowed_users", []),
                allowed_roles=p.get("allowed_roles", []),
            )
            if require_acl and not is_principal_authorized(principal, acl, tenant_id=tenant_id):
                continue
            chunk = ChunkRecord(
                chunk_id=str(hit.id),
                tenant_id=tenant_id,
                collection_id=collection_id,
                generation_id=gen_id,
                document_id=str(p.get("document_id", "")),
                text=str(p.get("text", "")),
                display_name=str(p.get("display_name", "Document")),
                metadata=p.get("metadata", {}),
                acl=acl,
            )
            out.append(ScoredChunk(chunk=chunk, dense_score=float(hit.score), dense_rank=idx))
        return out

    async def get_chunks_by_ids(
        self,
        tenant_id: str,
        collection_id: str,
        chunk_ids: list[str],
        principal: Principal,
        *,
        require_acl: bool = True,
    ) -> list[ChunkRecord]:
        return []

    async def get_sibling_chunks(
        self,
        tenant_id: str,
        collection_id: str,
        document_id: str,
        generation_id: str,
        positions: list[int],
        principal: Principal,
        *,
        require_acl: bool = True,
    ) -> list[ChunkRecord]:
        return []
