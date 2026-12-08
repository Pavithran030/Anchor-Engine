"""In-process AnchorEngine assembling storage, ingestion, retrieval, CRAG control, cache, and audit."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from anchor.cache.semantic import EmbeddedCacheBackend, InMemoryCacheBackend, SemanticCache
from anchor.control.state_machine import CRAGController
from anchor.core.config import PipelineConfig, load_anchor_env, load_pipeline_config
from anchor.core.interfaces import AuditLogger, CacheBackend, Embedder, LLMProvider, Reranker, Store
from anchor.core.models import (
    ACL,
    AnswerResponse,
    AuditEvent,
    CollectionInfo,
    DocumentInput,
    Principal,
    SearchResponse,
    Visibility,
    new_id,
)
from anchor.core.telemetry import MetricsRegistry, TraceRecorder
from anchor.generate.cascade import ProviderCascade
from anchor.generate.providers import auto_discover_providers, build_providers
from anchor.ingest.connectors import get_connector
from anchor.ingest.parsers import OCRCallable
from anchor.ingest.pipeline import IngestionPipeline, IngestResult
from anchor.ingest.queue import SQLitePersistentJobQueue
from anchor.retrieve.embedders import build_embedder
from anchor.retrieve.hybrid import HybridRetriever
from anchor.retrieve.rerankers import build_reranker
from anchor.retrieve.router import AdaptiveQueryRouter
from anchor.security.audit import InMemoryAuditLogger, SQLiteAuditLogger
from anchor.security.auth import AuthManager
from anchor.security.compliance import ComplianceReport, evaluate_compliance
from anchor.store.embedded import EmbeddedStore
from anchor.store.memory import InMemoryStore


class AnchorEngine:
    """Self-contained embeddable RAG engine supporting zero-infra local and scalable adapters."""

    def __init__(
        self,
        *,
        config: PipelineConfig | None = None,
        config_path: str | Path | None = None,
        env_path: str | Path | None = None,
        store: Store | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        providers: list[LLMProvider] | None = None,
        cache_backend: CacheBackend | None = None,
        audit_logger: AuditLogger | None = None,
        auth_manager: AuthManager | None = None,
        ocr_fn: OCRCallable | None = None,
    ) -> None:
        load_anchor_env(env_path=env_path)
        if config is not None:
            self.config = config
        elif config_path is not None:
            self.config = load_pipeline_config(config_path)
        else:
            self.config = PipelineConfig()

        self.data_dir = Path(self.config.store.data_dir)
        self.metrics = MetricsRegistry()
        self.traces = TraceRecorder(metrics=self.metrics)
        self.auth = auth_manager or AuthManager()

        if store is not None:
            self.store: Store = store
        elif self.config.store.backend == "memory":
            self.store = InMemoryStore()
        else:
            self.store = EmbeddedStore(self.data_dir / "anchor.db")

        if cache_backend is not None:
            self._cache_backend: CacheBackend = cache_backend
        elif self.config.store.backend == "memory":
            self._cache_backend = InMemoryCacheBackend()
        else:
            self._cache_backend = EmbeddedCacheBackend(self.data_dir / "cache.db")

        if audit_logger is not None:
            self.audit_logger: AuditLogger = audit_logger
        elif self.config.store.backend == "memory":
            self.audit_logger = InMemoryAuditLogger()
        else:
            self.audit_logger = SQLiteAuditLogger(self.data_dir / "audit.db")

        self.jobs = SQLitePersistentJobQueue(
            ":memory:" if self.config.store.backend == "memory" else (self.data_dir / "jobs.db")
        )
        self.embedder: Embedder = embedder or build_embedder(self.config.retrieval.embedder)
        self.reranker: Reranker = reranker or build_reranker(self.config.retrieval.reranker)
        if providers is not None:
            self.providers = providers
        else:
            explicit = [p for p in build_providers(self.config.generation.providers) if p.is_configured()]
            if explicit:
                if self.config.generation.auto_detect_env:
                    existing_names = {p.name for p in explicit}
                    for discovered in auto_discover_providers():
                        if discovered.name not in existing_names:
                            explicit.append(discovered)
                self.providers = explicit
            elif self.config.generation.auto_detect_env:
                self.providers = auto_discover_providers()
            else:
                self.providers = []
        self.cascade = ProviderCascade(providers=self.providers, config=self.config.generation)
        self.cache = SemanticCache(
            backend=self._cache_backend,
            enabled=self.config.cache.semantic.enabled,
            threshold=self.config.cache.semantic.threshold,
            max_entries=self.config.cache.semantic.max_entries,
            ttl_s=self.config.cache.semantic.ttl_s,
            scope=list(self.config.cache.semantic.scope),
        )
        self.router = AdaptiveQueryRouter(self.config.retrieval.router)
        self.retriever = HybridRetriever(
            store=self.store,
            embedder=self.embedder,
            reranker=self.reranker,
            rrf_k=self.config.retrieval.fusion.k,
            dense_weight=self.config.retrieval.fusion.dense_weight,
            sparse_weight=self.config.retrieval.fusion.sparse_weight,
        )
        self.ingestion = IngestionPipeline(
            store=self.store,
            embedder=self.embedder,
            config=self.config,
            ocr_fn=ocr_fn,
        )
        self.controller = CRAGController(
            store=self.store,
            retriever=self.retriever,
            router=self.router,
            cache=self.cache,
            cascade=self.cascade,
            config=self.config,
            audit_logger=self.audit_logger,
            traces=self.traces,
        )
        self.sources_registry: dict[str, dict[str, Any]] = {}
        self.eval_runs: dict[str, dict[str, Any]] = {}
        self._initialized = False
        self._warmed_up = False

    @property
    def is_ready(self) -> bool:
        return self._initialized and self._warmed_up

    async def __aenter__(self) -> AnchorEngine:
        await self.initialize(warmup=True)
        return self

    async def __aexit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        await self.close()

    async def initialize(self, *, warmup: bool = True) -> None:
        """Initialize backing SQLite/store handles and optionally warm embedding/reranker models."""
        if not self._initialized:
            await self.store.initialize()
            if hasattr(self._cache_backend, "initialize"):
                await self._cache_backend.initialize()  # type: ignore[attr-defined]
            if hasattr(self.audit_logger, "initialize"):
                await self.audit_logger.initialize()  # type: ignore[attr-defined]
            await self.jobs.initialize()
            await self.store.ensure_collection("default", self.config.collection)
            self._initialized = True
        if warmup and not self._warmed_up:
            await self.warmup()

    async def warmup(self) -> None:
        """Warm embedder and reranker at startup to remove cold-start query latency."""
        await self.embedder.embed_query("anchor warmup check")
        self._warmed_up = True

    async def close(self) -> None:
        await self.jobs.close()
        if hasattr(self.audit_logger, "close"):
            await self.audit_logger.close()  # type: ignore[attr-defined]
        if hasattr(self._cache_backend, "close"):
            await self._cache_backend.close()  # type: ignore[attr-defined]
        await self.store.close()
        self._initialized = False
        self._warmed_up = False

    async def ingest(self, document: DocumentInput) -> IngestResult:
        if not self._initialized:
            await self.initialize()
        res = await self.ingestion.ingest_document(document)
        if res.chunks_written > 0:
            await self.cache.invalidate_collection(document.tenant_id, document.collection_id)
        return res

    async def ingest_text(
        self,
        text: str,
        *,
        display_name: str = "document.txt",
        collection_id: str | None = None,
        tenant_id: str = "default",
        source_uri: str | None = None,
        visibility: Visibility = "restricted",
        owner_id: str | None = None,
        allowed_users: list[str] | None = None,
        allowed_roles: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        """Convenience wrapper for ingesting plain text or Markdown into a collection."""
        doc = DocumentInput(
            tenant_id=tenant_id,
            collection_id=collection_id or self.config.collection,
            source_uri=source_uri or f"sdk://{display_name}",
            display_name=display_name,
            content=text,
            mime_type="text/markdown" if display_name.endswith(".md") else "text/plain",
            metadata=metadata or {},
            acl=ACL(
                visibility=visibility,
                owner_id=owner_id,
                allowed_users=allowed_users or [],
                allowed_roles=allowed_roles or [],
            ),
        )
        return await self.ingest(doc)

    async def sync_source(
        self,
        *,
        source_type: str,
        connector_config: dict[str, Any],
    ) -> list[IngestResult]:
        if not self._initialized:
            await self.initialize()
        connector = get_connector(source_type)
        docs = await connector.fetch_documents(connector_config)
        results = []
        for doc in docs:
            results.append(await self.ingestion.ingest_document(doc))
        return results

    async def search(
        self,
        query: str,
        *,
        principal: Principal | None = None,
        collection_id: str | None = None,
        top_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> SearchResponse:
        if not self._initialized:
            await self.initialize()
        caller = principal or Principal(tenant_id="default", user_id="local-user")
        return await self.controller.search(
            query=query,
            principal=caller,
            collection_id=collection_id or self.config.collection,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

    async def answer(
        self,
        query: str,
        *,
        principal: Principal | None = None,
        collection_id: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AnswerResponse:
        if not self._initialized:
            await self.initialize()
        caller = principal or Principal(tenant_id="default", user_id="local-user")
        return await self.controller.run(
            query=query,
            principal=caller,
            collection_id=collection_id or self.config.collection,
            metadata_filter=metadata_filter,
            conversation_history=conversation_history,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def stream_answer(
        self,
        query: str,
        *,
        principal: Principal | None = None,
        collection_id: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        if not self._initialized:
            await self.initialize()
        caller = principal or Principal(tenant_id="default", user_id="local-user")
        async for ev, data in self.controller.stream(
            query=query,
            principal=caller,
            collection_id=collection_id or self.config.collection,
            metadata_filter=metadata_filter,
            conversation_history=conversation_history,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            yield ev, data

    async def delete_document(
        self,
        document_id: str,
        *,
        tenant_id: str = "default",
        collection_id: str | None = None,
    ) -> int:
        """Delete a single document and invalidate affected collection cache."""
        if not self._initialized:
            await self.initialize(warmup=False)
        target_col = collection_id or self.config.collection
        deleted = await self.store.delete_document(tenant_id, target_col, document_id)
        if deleted:
            await self.cache.invalidate_collection(tenant_id, target_col)
            await self.audit_logger.record(
                AuditEvent(
                    tenant_id=tenant_id,
                    user_id="system",
                    action="delete_document",
                    collection_id=target_col,
                    trace_id=new_id("er"),
                    outcome=f"deleted_chunks={deleted}",
                )
            )
        return deleted

    async def delete_by_source(
        self,
        source_uri: str,
        *,
        tenant_id: str = "default",
        collection_id: str | None = None,
    ) -> int:
        """Delete all documents matching source_uri and clear semantic cache."""
        if not self._initialized:
            await self.initialize(warmup=False)
        target_col = collection_id or self.config.collection
        deleted = await self.store.delete_by_source(tenant_id, target_col, source_uri)
        if deleted:
            await self.cache.invalidate_collection(tenant_id, target_col)
        return deleted

    async def erase_owner_data(
        self,
        owner_id: str,
        *,
        tenant_id: str = "default",
        collection_id: str | None = None,
    ) -> int:
        """GDPR/CCPA right-to-erasure: delete all data owned by owner_id and flush cache."""
        if not self._initialized:
            await self.initialize(warmup=False)
        collections = (
            [collection_id]
            if collection_id is not None
            else [c.collection_id for c in await self.store.list_collections(tenant_id)]
        )
        total_deleted = 0
        for col_id in collections:
            deleted = await self.store.delete_by_owner(tenant_id, col_id, owner_id)
            if deleted:
                total_deleted += deleted
                await self.cache.invalidate_collection(tenant_id, col_id)
        await self.audit_logger.record(
            AuditEvent(
                tenant_id=tenant_id,
                user_id=owner_id,
                action="erase_owner_data",
                collection_id=collection_id,
                trace_id=new_id("er"),
                outcome=f"deleted_chunks={total_deleted}",
            )
        )
        return total_deleted

    def compliance_report(
        self,
        *,
        host: str = "127.0.0.1",
        allow_anonymous: bool = True,
    ) -> ComplianceReport:
        """Run legal, privacy, security, and responsible-AI compliance checks on this engine."""
        return evaluate_compliance(
            self.config,
            host=host,
            allow_anonymous=allow_anonymous,
            auth_manager=self.auth,
            providers=self.providers,
        )

    async def rollback(
        self, tenant_id: str, collection_id: str, target_generation_id: str | None = None
    ) -> CollectionInfo:
        col = await self.store.rollback_generation(tenant_id, collection_id, target_generation_id)
        await self.cache.invalidate_collection(tenant_id, collection_id)
        return col
