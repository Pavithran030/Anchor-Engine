"""Hexagonal ports (Protocol interfaces) for Anchor subsystems."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from anchor.core.models import (
    AuditEvent,
    ChunkRecord,
    CollectionInfo,
    DocumentInput,
    DocumentRecord,
    DocumentRevision,
    IndexGeneration,
    JobRecord,
    Principal,
    ScoredChunk,
)


@runtime_checkable
class Embedder(Protocol):
    """Port for dense text embedding models."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, query: str) -> list[float]: ...


@runtime_checkable
class Reranker(Protocol):
    """Port for cross-encoder reranking models."""

    @property
    def model_name(self) -> str: ...

    async def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]: ...


@runtime_checkable
class LLMProvider(Protocol):
    """Port for LLM completion and streaming providers."""

    @property
    def name(self) -> str: ...

    @property
    def policy(self) -> str: ...

    def is_configured(self) -> bool: ...

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout_s: float = 30.0,
    ) -> str: ...

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
    ) -> AsyncIterator[str]: ...


@runtime_checkable
class Store(Protocol):
    """Port for chunk storage, sparse+dense ACL-in-query retrieval, and generations."""

    async def initialize(self) -> None: ...

    async def close(self) -> None: ...

    async def ensure_collection(
        self,
        tenant_id: str,
        collection_id: str,
        *,
        config_json: dict[str, Any] | None = None,
    ) -> CollectionInfo: ...

    async def get_collection(self, tenant_id: str, collection_id: str) -> CollectionInfo | None: ...

    async def list_collections(self, tenant_id: str) -> list[CollectionInfo]: ...

    async def update_collection_settings(
        self, tenant_id: str, collection_id: str, updates: dict[str, Any]
    ) -> CollectionInfo: ...

    async def create_generation(self, tenant_id: str, collection_id: str) -> IndexGeneration: ...

    async def fail_generation(self, tenant_id: str, collection_id: str, generation_id: str) -> None: ...

    async def activate_generation(
        self, tenant_id: str, collection_id: str, generation_id: str,
        *, expected_collection: CollectionInfo | None = None,
    ) -> CollectionInfo: ...

    async def rollback_generation(
        self, tenant_id: str, collection_id: str, target_generation_id: str | None = None
    ) -> CollectionInfo: ...

    async def list_generations(
        self, tenant_id: str, collection_id: str
    ) -> list[IndexGeneration]: ...

    async def upsert_document_and_chunks(
        self,
        document: DocumentRecord,
        chunks: list[ChunkRecord],
        *,
        generation_id: str | None = None,
        expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> tuple[int, int]: ...

    async def get_existing_chunk_hashes(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> dict[str, str]: ...

    async def get_document(
        self, tenant_id: str, collection_id: str, document_id: str
    ) -> DocumentRecord | None: ...

    async def list_documents(
        self, tenant_id: str, collection_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[DocumentRecord]: ...

    async def get_document_chunks(
        self,
        tenant_id: str,
        collection_id: str,
        document_id: str,
        *,
        generation_id: str | None = None,
    ) -> list[ChunkRecord]: ...

    async def purge_generations(
        self, tenant_id: str, collection_id: str, *, keep_retired: int = 1
    ) -> int: ...

    async def delete_document(self, tenant_id: str, collection_id: str, document_id: str, *, expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> int: ...

    async def delete_by_source(self, tenant_id: str, collection_id: str, source_uri: str) -> int: ...

    async def delete_by_owner(self, tenant_id: str, collection_id: str, owner_id: str) -> int: ...

    async def update_document_acl(
        self, tenant_id: str, collection_id: str, document_id: str, acl: dict[str, Any], *, expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> bool: ...

    async def reset_collection(self, tenant_id: str, collection_id: str) -> None: ...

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
    ) -> list[ScoredChunk]: ...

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
    ) -> list[ScoredChunk]: ...

    async def get_chunks_by_ids(
        self,
        tenant_id: str,
        collection_id: str,
        chunk_ids: list[str],
        principal: Principal,
        *,
        require_acl: bool = True,
        generation_id: str | None = None,
    ) -> list[ChunkRecord]: ...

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
    ) -> list[ChunkRecord]: ...


@runtime_checkable
class Connector(Protocol):
    """Port for external data-source ingestion connectors."""

    @property
    def source_type(self) -> str: ...

    async def fetch_documents(self, config: dict[str, Any]) -> list[DocumentInput]: ...


@runtime_checkable
class CacheBackend(Protocol):
    """Port for scoped semantic cache persistence."""

    async def get_exact(self, scope_key: str, normalized_query: str) -> dict[str, Any] | None: ...

    async def list_scope_entries(self, scope_key: str) -> list[dict[str, Any]]: ...

    async def put_entry(
        self,
        *,
        scope_key: str,
        collection_key: str,
        normalized_query: str,
        embedding: list[float] | None,
        payload: dict[str, Any],
        ttl_s: int,
        max_entries: int,
        tenant_id: str = "",
        max_entries_per_tenant: int | None = None,
    ) -> None: ...

    async def invalidate_collection(self, collection_key: str) -> int: ...

    async def flush_all(self) -> int: ...

    async def stats(self) -> dict[str, Any]: ...


@runtime_checkable
class JobQueue(Protocol):
    """Port for asynchronous ingestion and sync job queues."""

    async def enqueue(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        job_type: str,
        idempotency_key: str,
        payload: dict[str, Any],
        max_attempts: int = 3,
    ) -> JobRecord: ...

    async def get(self, job_id: str) -> JobRecord | None: ...

    async def list_jobs(
        self, tenant_id: str, *, collection_id: str | None = None, limit: int = 50
    ) -> list[JobRecord]: ...


@runtime_checkable
class AuditLogger(Protocol):
    """Port for immutable security and query audit logs."""

    async def record(self, event: AuditEvent) -> None: ...

    async def query_events(
        self,
        *,
        tenant_id: str | None = None,
        collection_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]: ...
