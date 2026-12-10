"""In-process AnchorEngine assembling storage, ingestion, retrieval, CRAG control, cache, and audit."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from anchor.cache.semantic import EmbeddedCacheBackend, InMemoryCacheBackend, SemanticCache
from anchor.control.state_machine import CRAGController
from anchor.core.config import PipelineConfig, load_anchor_env, load_pipeline_config
from anchor.core.errors import AuthorizationError, ValidationError
from anchor.core.interfaces import AuditLogger, CacheBackend, Embedder, LLMProvider, Reranker, Store
from anchor.core.models import (
    ACL,
    AnswerResponse,
    AuditEvent,
    CollectionInfo,
    DocumentInput,
    DocumentRevision,
    JobRecord,
    Principal,
    SearchResponse,
    Visibility,
    new_id,
)
from anchor.core.telemetry import MetricsRegistry, TraceRecorder
from anchor.generate.cascade import ProviderCascade
from anchor.generate.providers import auto_discover_providers, build_providers
from anchor.ingest.connectors import get_connector
from anchor.ingest.contextualizer import ChunkContextualizer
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

_MAX_EVAL_RUNS = 200


def build_store(config: PipelineConfig, *, embedding_dim: int) -> Store:
    """Instantiate the configured Store backend (never silently substitutes another one)."""
    backend = config.store.backend
    data_dir = Path(config.store.data_dir)
    if backend == "memory":
        return InMemoryStore()
    if backend == "embedded":
        return EmbeddedStore(data_dir / "anchor.db")
    if backend == "postgres":
        from anchor.store.postgres import PostgresPgvectorStore

        assert config.store.dsn is not None
        return PostgresPgvectorStore(config.store.dsn, embedding_dim=embedding_dim)
    if backend == "qdrant":
        from anchor.store.qdrant import QdrantStore

        assert config.store.url is not None
        return QdrantStore(
            data_dir / "anchor.db",
            url=config.store.url,
            api_key=config.store.qdrant_api_key,
            embedding_dim=embedding_dim,
        )
    raise ValidationError(f"Unsupported store backend: {backend!r}")  # pragma: no cover


def build_cache_backend(config: PipelineConfig) -> CacheBackend:
    """Instantiate the configured semantic-cache backend."""
    backend = config.cache.backend
    if backend == "auto":
        backend = "memory" if config.store.backend == "memory" else "embedded"
    if backend == "memory":
        return InMemoryCacheBackend()
    if backend == "redis":
        from anchor.cache.redis_backend import RedisCacheBackend

        assert config.cache.redis_url is not None
        return RedisCacheBackend(config.cache.redis_url)
    return EmbeddedCacheBackend(Path(config.store.data_dir) / "cache.db")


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

        self.embedder: Embedder = embedder or build_embedder(self.config.retrieval.embedder)
        self.reranker: Reranker = reranker or build_reranker(self.config.retrieval.reranker)
        self.store: Store = store or build_store(self.config, embedding_dim=self.embedder.dimension)
        self._cache_backend: CacheBackend = cache_backend or build_cache_backend(self.config)

        if audit_logger is not None:
            self.audit_logger: AuditLogger = audit_logger
        elif self.config.store.backend == "memory":
            self.audit_logger = InMemoryAuditLogger()
        else:
            self.audit_logger = SQLiteAuditLogger(self.data_dir / "audit.db")

        self.jobs = SQLitePersistentJobQueue(
            ":memory:" if self.config.store.backend == "memory" else (self.data_dir / "jobs.db")
        )
        self.providers: list[LLMProvider] = (
            list(providers) if providers is not None else self._resolve_providers()
        )
        self.cascade = ProviderCascade(providers=self.providers, config=self.config.generation)
        semantic = self.config.cache.semantic
        self.cache = SemanticCache(
            backend=self._cache_backend,
            enabled=semantic.enabled,
            threshold=semantic.threshold,
            max_entries=semantic.max_entries,
            ttl_s=semantic.ttl_s,
            scope=list(semantic.scope),
            max_entries_per_tenant=semantic.max_entries_per_tenant,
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
            contextualizer=ChunkContextualizer(
                llm=self._contextualizer_llm(),
                max_chunks_per_doc=self.config.ingestion.contextualize.max_chunks_per_doc,
            ),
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
        self._eval_runs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lifecycle_lock = asyncio.Lock()
        self._source_lock = asyncio.Lock()
        self._retention = asyncio.Condition()
        self._readers: dict[tuple[str, str], int] = {}
        self._purging: set[tuple[str, str]] = set()
        self._initialized = False
        self._warmed_up = False

    # ------------------------------------------------------------------ wiring helpers

    def _resolve_providers(self) -> list[LLMProvider]:
        explicit: list[LLMProvider] = [
            p for p in build_providers(self.config.generation.providers) if p.is_configured()
        ]
        if not self.config.generation.auto_detect_env:
            return explicit
        excluded = {value for spec in self.config.generation.providers for value in (spec.name, spec.type)}
        explicit.extend(auto_discover_providers(exclude=excluded))
        return explicit

    def _contextualizer_llm(self) -> LLMProvider | None:
        if not self.config.ingestion.contextualize.enabled:
            return None
        allowed = set(self.config.security.allowed_provider_policies)
        return next((p for p in self.providers if p.policy in allowed and p.is_configured()), None)

    @property
    def is_ready(self) -> bool:
        return self._initialized and self._warmed_up

    async def __aenter__(self) -> AnchorEngine:
        await self.initialize(warmup=True)
        return self

    async def __aexit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        await self.close()

    async def initialize(self, *, warmup: bool = True) -> None:
        """Initialize backing stores and optionally warm embedding/reranker models."""
        async with self._lifecycle_lock:
            try:
                await self._initialize(warmup)
            except BaseException:
                await self._close()
                raise

    async def _initialize(self, warmup: bool) -> None:
        if not self._initialized:
            await self.store.initialize()
            if hasattr(self._cache_backend, "initialize"):
                await self._cache_backend.initialize()
            if hasattr(self.audit_logger, "initialize"):
                await self.audit_logger.initialize()
            await self.jobs.initialize()
            await self.store.ensure_collection("default", self.config.collection)
            self._initialized = True
        if warmup and not self._warmed_up:
            await self.warmup()

    async def warmup(self) -> None:
        """Warm embedder and reranker at startup to remove cold-start query latency."""
        if self.config.retrieval.embedder.provider in {"local", "sentence_transformers"} or "trusted-cloud" in self.config.security.allowed_provider_policies:
            vector = await self.embedder.embed_query("anchor warmup check")
            if len(vector) != self.embedder.dimension:
                raise ValidationError("Embedder warmup returned an unexpected dimension")
        self._warmed_up = True

    async def close(self) -> None:
        async with self._lifecycle_lock:
            await self._close()

    async def _close(self) -> None:
        await self.jobs.close()
        if hasattr(self.audit_logger, "close"):
            await self.audit_logger.close()
        if hasattr(self._cache_backend, "close"):
            await self._cache_backend.close()
        await self.store.close()
        self._initialized = False
        self._warmed_up = False

    async def _ensure_ready(self, *, warmup: bool = True) -> None:
        if not self._initialized or (warmup and not self._warmed_up):
            await self.initialize(warmup=warmup)

    # ------------------------------------------------------------------ ingestion

    async def ingest(
        self, document: DocumentInput, *, expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> IngestResult:
        await self._ensure_ready()
        res = await self.ingestion.ingest_document(
            document, expected_owner=expected_owner, expected_revision=expected_revision,
        )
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

    def enforce_source_policy(self, source_type: str, connector_config: dict[str, Any]) -> dict[str, Any]:
        """Validate an untrusted (network-supplied) connector config against operator policy.

        Returns a sanitized copy. Raises AuthorizationError when the operator has not allowed it.
        """
        policy = self.config.security.sources
        if source_type not in policy.allowed_types:
            raise AuthorizationError(
                f"Source type {source_type!r} is not enabled (security.sources.allowed_types)"
            )
        cfg = {k: v for k, v in connector_config.items() if k != "transport"}
        if source_type in {"filesystem", "git"}:
            key = "root_dir" if source_type == "filesystem" else "repo_dir"
            if key not in cfg:
                raise ValidationError(f"{source_type} source requires '{key}'")
            target = Path(str(cfg[key])).resolve()
            roots = [Path(r).resolve() for r in policy.filesystem_roots]
            if not any(target == r or target.is_relative_to(r) for r in roots):
                raise AuthorizationError(
                    f"{key} is outside security.sources.filesystem_roots"
                )
            cfg[key] = str(target)
        elif source_type == "sql_table":
            if str(cfg.get("dsn", "")) not in set(policy.sql_dsns):
                raise AuthorizationError("SQL DSN is not listed in security.sources.sql_dsns")
        elif source_type == "web":
            cfg["respect_robots"] = True
            cfg["resolve_dns"] = True
            cfg["allow_http"] = bool(policy.allow_http)
            if policy.web_allowed_domains:
                requested = cfg.get("allowed_domains") or []
                allowed = {d.lower().lstrip(".") for d in policy.web_allowed_domains}
                narrowed = [d for d in requested if str(d).lower().lstrip(".") in allowed]
                cfg["allowed_domains"] = narrowed or sorted(allowed)
        return cfg

    async def sync_source(
        self,
        *,
        source_type: str,
        connector_config: dict[str, Any],
        tenant_id: str | None = None,
        collection_id: str | None = None,
        enforce_policy: bool = False,
        source_id: str | None = None,
    ) -> list[IngestResult]:
        """Fetch documents from a connector and ingest them.

        ``tenant_id``/``collection_id`` (when given) override anything in the connector config and
        are stamped onto every fetched document. Set ``enforce_policy`` for configs that come from
        untrusted callers (the HTTP API does).
        """
        await self._ensure_ready()
        cfg = (
            self.enforce_source_policy(source_type, connector_config)
            if enforce_policy
            else dict(connector_config)
        )
        if tenant_id is not None:
            cfg["tenant_id"] = tenant_id
        if collection_id is not None:
            cfg["collection_id"] = collection_id
        target_tenant = str(cfg.get("tenant_id", "default"))
        target_collection = str(cfg.get("collection_id", self.config.collection))
        connector = get_connector(source_type)
        results: list[IngestResult] = []
        total_bytes = 0
        removed = 0
        try:
            async for doc in connector.iter_documents(cfg):
                total_bytes += len(doc.content.encode() if isinstance(doc.content, str) else doc.content)
                if len(results) >= self.config.security.sources.max_sync_documents or total_bytes > self.config.security.sources.max_sync_bytes:
                    raise ValidationError("Source exceeds configured synchronization budget")
                if source_id is not None:
                    key = json.dumps([target_tenant, target_collection, source_id, doc.document_id or doc.source_uri])
                    doc.document_id = "srcdoc_" + hashlib.sha256(key.encode()).hexdigest()
                    doc.metadata["registered_source_id"] = source_id
                doc.tenant_id = target_tenant
                doc.collection_id = target_collection
                results.append(await self.ingestion.ingest_document(doc))
            if source_id is not None and connector.reconciliation_complete:
                present = {r.document_id for r in results}
                cursor = 0
                stale: list[str] = []
                while batch := await self.store.list_documents(target_tenant, target_collection, limit=200, offset=cursor):
                    for record in batch:
                        stored_source = record.metadata.get("registered_source_id")
                        if stored_source == source_id and record.document_id.startswith("srcdoc_") and record.document_id not in present:
                            stale.append(record.document_id)
                    cursor += len(batch)
                for document_id in stale:
                    removed += await self.store.delete_document(target_tenant, target_collection, document_id)
        finally:
            if removed or any(r.chunks_written for r in results):
                await self.cache.invalidate_collection(target_tenant, target_collection)
        return results

    async def run_source_sync_job(
        self,
        *,
        tenant_id: str,
        source: dict[str, Any],
        enforce_policy: bool = True,
        retry: JobRecord | None = None,
        registered_only: bool = False,
    ) -> tuple[JobRecord, dict[str, Any]]:
        """Enqueue, claim, and execute a tracked source sync job."""
        await self._ensure_ready()
        registered_only = registered_only or "created_at" in source
        job = retry or await self.jobs.enqueue(
            tenant_id=tenant_id,
            collection_id=source["collection_id"],
            job_type="source_sync",
            idempotency_key=new_id("sync"),
            payload={"source_id": source["source_id"], "source_created_at": source.get("created_at"),
                     "registration_id": source.get("registration_id")},
        )
        claimed = await self.jobs.claim(job.job_id)
        if claimed is None:
            raise ValidationError(f"Job {job.job_id} could not be claimed")

        async def heartbeat() -> None:
            while True:
                await asyncio.sleep(self.jobs.stale_after_s / 3)
                if not await self.jobs.renew_lease(job.job_id, claimed.attempts):
                    raise ValidationError(f"Job {job.job_id} lost its lease")

        async def synchronize() -> list[IngestResult]:
            async with self._source_lock:
                current = source
                if registered_only:
                    registered = await self.jobs.get_source(tenant_id, str(claimed.payload["source_id"]))
                    if registered is None or registered["collection_id"] != claimed.collection_id:
                        raise ValidationError("Source registration no longer matches this job")
                    created_at = claimed.payload.get("source_created_at")
                    registration_id = claimed.payload.get("registration_id")
                    if registration_id is not None:
                        same_registration = registered["registration_id"] == registration_id
                    elif created_at is not None:
                        same_registration = registered["created_at"] == created_at
                    else:
                        same_registration = datetime.fromisoformat(registered["created_at"]) <= claimed.created_at
                    if not same_registration:
                        raise ValidationError("Source registration no longer matches this job")
                    current = registered
                return await self.sync_source(
                    source_type=current["source_type"],
                    connector_config=current["config"],
                    tenant_id=tenant_id,
                    collection_id=current["collection_id"],
                    enforce_policy=enforce_policy,
                    source_id=current["source_id"],
                )

        lease = asyncio.create_task(heartbeat())
        work = asyncio.create_task(synchronize())
        try:
            await asyncio.wait((lease, work), return_when=asyncio.FIRST_COMPLETED)
            if lease.done():
                await lease
            results = await work
        except Exception as exc:
            failed = await self.jobs.mark_failed(job.job_id, "Source synchronization failed", attempt=claimed.attempts)
            if failed is None:
                raise ValidationError(f"Job {job.job_id} lost its lease") from exc
            raise _JobFailed(failed, exc) from exc
        finally:
            lease.cancel()
            if not work.done():
                work.cancel()
            await asyncio.gather(lease, work, return_exceptions=True)
        summary = {
            "documents_synced": len(results),
            "chunks_written": sum(r.chunks_written for r in results),
        }
        done = await self.jobs.mark_completed(job.job_id, summary, attempt=claimed.attempts)
        if done is None:
            raise ValidationError(f"Job {job.job_id} lost its lease")
        return done, summary

    async def register_source(
        self, *, tenant_id: str, source_id: str, source_type: str, collection_id: str,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """Update a registered source between sync and erasure operations."""
        await self._ensure_ready(warmup=False)
        async with self._source_lock:
            return await self.jobs.upsert_source(
                tenant_id=tenant_id, source_id=source_id, source_type=source_type,
                collection_id=collection_id, config=config,
            )

    async def delete_source(self, tenant_id: str, source_id: str) -> bool:
        """Remove a registration after any in-progress sync has left the source lock."""
        await self._ensure_ready(warmup=False)
        async with self._source_lock:
            return await self.jobs.delete_source(tenant_id, source_id)

    # ------------------------------------------------------------------ query plane

    @asynccontextmanager
    async def _query_retention(self, tenant_id: str, collection_id: str) -> AsyncIterator[None]:
        key = (tenant_id, collection_id)
        async with self._retention:
            await self._retention.wait_for(lambda: key not in self._purging)
            self._readers[key] = self._readers.get(key, 0) + 1
        try:
            yield
        finally:
            async with self._retention:
                self._readers[key] -= 1
                if not self._readers[key]:
                    del self._readers[key]
                    self._retention.notify_all()

    async def search(
        self,
        query: str,
        *,
        principal: Principal | None = None,
        collection_id: str | None = None,
        top_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> SearchResponse:
        await self._ensure_ready()
        caller = principal or Principal(tenant_id="default", user_id="local-user")
        target = collection_id or self.config.collection
        async with self._query_retention(caller.tenant_id, target):
            return await self.controller.search(
                query=query, principal=caller, collection_id=target, top_k=top_k,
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
        await self._ensure_ready()
        caller = principal or Principal(tenant_id="default", user_id="local-user")
        target = collection_id or self.config.collection
        async with self._query_retention(caller.tenant_id, target):
            return await self.controller.run(
                query=query, principal=caller, collection_id=target, metadata_filter=metadata_filter,
                conversation_history=conversation_history, temperature=temperature, max_tokens=max_tokens,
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
    ) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
        await self._ensure_ready()
        caller = principal or Principal(tenant_id="default", user_id="local-user")
        target = collection_id or self.config.collection
        async with self._query_retention(caller.tenant_id, target), aclosing(self.controller.stream(
            query=query, principal=caller, collection_id=target, metadata_filter=metadata_filter,
            conversation_history=conversation_history, temperature=temperature, max_tokens=max_tokens,
        )) as events:
            async for ev, data in events:
                yield ev, data

    # ------------------------------------------------------------------ lifecycle & privacy

    async def delete_document(
        self,
        document_id: str,
        *,
        tenant_id: str = "default",
        collection_id: str | None = None,
        actor: str = "system",
        expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> int:
        """Delete a document from every index generation and invalidate the collection cache."""
        await self._ensure_ready(warmup=False)
        target_col = collection_id or self.config.collection
        deleted = await self.store.delete_document(
            tenant_id, target_col, document_id, expected_owner=expected_owner, expected_revision=expected_revision,
        )
        if deleted:
            await self.cache.invalidate_collection(tenant_id, target_col)
            await self.audit_logger.record(
                AuditEvent(
                    tenant_id=tenant_id,
                    user_id=actor,
                    action="delete_document",
                    collection_id=target_col,
                    trace_id=new_id("er"),
                    outcome=f"deleted_documents={deleted}",
                    metadata={"document_id": document_id},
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
        """Delete all documents matching source_uri (all generations) and clear semantic cache."""
        await self._ensure_ready(warmup=False)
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
        pseudonymize_audit: bool = True,
    ) -> int:
        """GDPR/CCPA right-to-erasure for one data subject.

        Deletes every document owned by ``owner_id`` from every index generation (so a rollback
        cannot resurrect it), invalidates the affected semantic caches, and replaces the subject's
        user id in the audit log with a stable pseudonym. Returns the number of documents deleted.
        """
        await self._ensure_ready(warmup=False)
        async with self._source_lock:
            collections = (
                [collection_id]
                if collection_id is not None
                else sorted({c.collection_id for c in await self.store.list_collections(tenant_id)}
                            | {s["collection_id"] for s in await self.jobs.list_sources(tenant_id)})
            )
            total_deleted = 0
            for col_id in collections:
                await self.jobs.erase_push_documents(tenant_id, col_id, owner_id)
                deleted = await self.store.delete_by_owner(tenant_id, col_id, owner_id)
                if deleted:
                    total_deleted += deleted
                await self.cache.invalidate_collection(tenant_id, col_id)
        pseudonymized = 0
        if pseudonymize_audit and hasattr(self.audit_logger, "pseudonymize_user"):
            pseudonymized = await self.audit_logger.pseudonymize_user(tenant_id, owner_id)
        await self.audit_logger.record(
            AuditEvent(
                tenant_id=tenant_id,
                user_id="system",
                action="erase_owner_data",
                collection_id=collection_id,
                trace_id=new_id("er"),
                outcome=f"deleted_documents={total_deleted}",
                metadata={"audit_events_pseudonymized": pseudonymized},
            )
        )
        return total_deleted

    def compliance_report(
        self,
        *,
        host: str = "127.0.0.1",
        allow_anonymous: bool | None = None,
    ) -> ComplianceReport:
        """Run legal, privacy, security, and responsible-AI compliance checks on this engine."""
        return evaluate_compliance(
            self.config,
            host=host,
            allow_anonymous=self.auth.allow_anonymous if allow_anonymous is None else allow_anonymous,
            auth_manager=self.auth,
            providers=self.providers,
        )

    async def reindex_collection(
        self, tenant_id: str, collection_id: str, documents: list[DocumentInput]
    ) -> str:
        """Rebuild a collection into a fresh generation, swap atomically, then prune old ones."""
        await self._ensure_ready()
        gen_id = await self.ingestion.reindex_collection(tenant_id, collection_id, documents)
        await self.cache.invalidate_collection(tenant_id, collection_id)
        await self.purge_generations(
            tenant_id, collection_id, keep_retired=self.config.store.keep_retired_generations
        )
        return gen_id

    async def purge_generations(
        self, tenant_id: str, collection_id: str, *, keep_retired: int = 1,
    ) -> int:
        """Prune history once this engine's queries for the collection have finished."""
        await self._ensure_ready(warmup=False)
        key = (tenant_id, collection_id)
        async with self._retention:
            await self._retention.wait_for(lambda: key not in self._purging)
            self._purging.add(key)
        try:
            async with self._retention:
                await self._retention.wait_for(lambda: key not in self._readers)
            return await self.store.purge_generations(tenant_id, collection_id, keep_retired=keep_retired)
        finally:
            async with self._retention:
                self._purging.remove(key)
                self._retention.notify_all()

    async def rollback(
        self, tenant_id: str, collection_id: str, target_generation_id: str | None = None
    ) -> CollectionInfo:
        await self._ensure_ready(warmup=False)
        col = await self.store.rollback_generation(tenant_id, collection_id, target_generation_id)
        await self.cache.invalidate_collection(tenant_id, collection_id)
        return col

    # ------------------------------------------------------------------ eval run registry

    def save_eval_run(self, tenant_id: str, run_id: str, report: dict[str, Any]) -> None:
        self._eval_runs[run_id] = {"tenant_id": tenant_id, "report": report}
        while len(self._eval_runs) > _MAX_EVAL_RUNS:
            self._eval_runs.popitem(last=False)

    def get_eval_run(self, tenant_id: str, run_id: str) -> dict[str, Any] | None:
        entry = self._eval_runs.get(run_id)
        if entry is None or entry["tenant_id"] != tenant_id:
            return None
        return entry["report"]  # type: ignore[no-any-return]


class _JobFailed(Exception):
    """Raised by run_source_sync_job carrying the failed job record."""

    def __init__(self, job: JobRecord, cause: Exception) -> None:
        super().__init__(str(cause))
        self.job = job
        self.cause = cause
