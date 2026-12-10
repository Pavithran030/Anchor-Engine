"""Core domain models for Anchor."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Lane = Literal["cache", "no_retrieval", "simple", "complex", "agentic"]
DataPolicy = Literal["local", "trusted-cloud", "public-free-tier"]
GraderFailurePolicy = Literal["fail_open", "fail_closed"]
VerifyMode = Literal["strict", "warn", "off"]
OnUnsupportedPolicy = Literal["abstain", "regenerate", "warn"]
Visibility = Literal["public", "private", "restricted"]
JobStatus = Literal["pending", "running", "completed", "failed", "dead_letter"]
GenerationStatus = Literal["building", "active", "retired", "failed"]
DocumentRevision = str


def default_data_policies() -> list[DataPolicy]:
    """Default provider data policies: local models and contractually trusted cloud APIs."""
    return ["local", "trusted-cloud"]


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    """Generate a URL-safe prefixed unique identifier."""
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class ACL(BaseModel):
    """Access control specification attached to documents and chunks."""

    visibility: Visibility = "restricted"
    owner_id: str | None = None
    allowed_users: list[str] = Field(default_factory=list)
    allowed_roles: list[str] = Field(default_factory=list)


class Principal(BaseModel):
    """Authenticated caller identity with mandatory tenant context."""

    tenant_id: str = "default"
    user_id: str = "anonymous"
    roles: list[str] = Field(default_factory=list)
    is_admin: bool = False
    auth_method: str = "anonymous"

    def acl_scope_hash(self) -> str:
        """Compute deterministic cache-isolation hash for this principal's ACL scope."""
        payload = json.dumps(
            {
                "tenant_id": self.tenant_id,
                "user_id": self.user_id,
                "roles": sorted(set(self.roles)),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class DocumentInput(BaseModel):
    """Inbound document payload accepted by ingestion pipelines and APIs."""

    document_id: str | None = None
    tenant_id: str = "default"
    collection_id: str = "default"
    source_uri: str = "inline://document"
    parser_filename: str | None = None
    display_name: str = "Untitled Document"
    public_url: str | None = None
    content: str | bytes = ""
    mime_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    acl: ACL = Field(default_factory=ACL)


class DocumentRecord(BaseModel):
    """Persisted document metadata record."""

    document_id: str
    tenant_id: str
    collection_id: str
    generation_id: str
    source_uri: str
    display_name: str
    public_url: str | None = None
    content_hash: str
    mime_type: str = "text/plain"
    language: str = "en"
    chunk_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    acl: ACL = Field(default_factory=ACL)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    deleted: bool = False

    @property
    def revision(self) -> DocumentRevision:
        data = self.model_dump(mode="json", exclude={"created_at", "updated_at"})
        data["updated_at"] = self.updated_at.astimezone(UTC).isoformat()
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class ChunkRecord(BaseModel):
    """Canonical chunk stored in the single source of truth and derived indexes."""

    chunk_id: str
    tenant_id: str
    collection_id: str
    generation_id: str
    document_id: str
    parent_id: str | None = None
    position: int = 0
    page: int | None = None
    section_path: str = ""
    text: str
    contextualized_text: str | None = None
    display_name: str = "Document"
    public_url: str | None = None
    source_hash: str = ""
    language: str = "en"
    is_parent: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    acl: ACL = Field(default_factory=ACL)
    embedding: list[float] | None = None

    @property
    def searchable_text(self) -> str:
        """Return text used for sparse/dense indexing (contextualized when present)."""
        return self.contextualized_text or self.text


class CollectionInfo(BaseModel):
    """Metadata and lifecycle state for a tenant collection."""

    tenant_id: str
    collection_id: str
    active_generation_id: str
    version_fingerprint: str
    chunk_count: int = 0
    calibrated_confidence_threshold: float | None = None
    grader_failure_policy: GraderFailurePolicy | None = None
    allowed_provider_policies: list[DataPolicy] = Field(
        default_factory=default_data_policies
    )
    config_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class IndexGeneration(BaseModel):
    """Immutable index generation metadata for zero-downtime reindex and rollback."""

    generation_id: str
    tenant_id: str
    collection_id: str
    status: GenerationStatus = "building"
    chunk_count: int = 0
    version_fingerprint: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    activated_at: datetime | None = None


class ScoredChunk(BaseModel):
    """Retrieved chunk enriched with per-arm ranks, scores, and explanation."""

    chunk: ChunkRecord
    dense_score: float | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    sparse_rank: int | None = None
    rrf_score: float = 0.0
    rerank_raw_score: float | None = None
    calibrated_score: float | None = None
    why: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """Shielded source reference returned in grounded answers."""

    ref_id: str
    chunk_id: str
    document_id: str
    display_name: str
    public_url: str | None = None
    page: int | None = None
    section_path: str = ""
    excerpt: str = ""
    calibrated_score: float | None = None


class TraceStep(BaseModel):
    """Single node execution trace event in the query pipeline."""

    node: str
    status: str = "ok"
    duration_ms: float = 0.0
    detail: dict[str, Any] = Field(default_factory=dict)


class QueryTrace(BaseModel):
    """Complete execution trace for a query or search request."""

    trace_id: str
    tenant_id: str = "default"
    collection_id: str = "default"
    query: str = ""
    lane: Lane = "simple"
    index_generation: str = ""
    steps: list[TraceStep] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class QueryOutcomeFlags(BaseModel):
    """Flags governing semantic cache eligibility and observability."""

    multi_turn: bool = False
    error: bool = False
    provider_fallback: bool = False
    extractive_fallback: bool = False
    truncated: bool = False
    fail_open_low_confidence: bool = False
    degraded: bool = False

    def is_cacheable(self) -> bool:
        """Return True only when caching this response is strictly safe."""
        return not (
            self.multi_turn
            or self.error
            or self.extractive_fallback
            or self.truncated
            or self.fail_open_low_confidence
            or self.degraded
        )


class SearchResponse(BaseModel):
    """Contract-compliant search response."""

    trace_id: str
    lane: Lane
    index_generation: str
    collection_version: str
    query: str
    results: list[ScoredChunk]
    timings_ms: dict[str, float] = Field(default_factory=dict)


class AnswerResponse(BaseModel):
    """Contract-compliant grounded answer response."""

    trace_id: str
    lane: Lane
    index_generation: str
    collection_version: str
    answer: str
    citations: list[Citation]
    degraded: bool = False
    degradation_reason: str | None = None
    extractive_fallback: bool = False
    cache_hit: bool = False
    provider_used: str | None = None
    llm_calls: int = 0
    verified: bool = True
    verification_warnings: list[str] = Field(default_factory=list)
    rewrite_history: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    steps: list[TraceStep] = Field(default_factory=list)
    flags: QueryOutcomeFlags = Field(default_factory=QueryOutcomeFlags)


class JobRecord(BaseModel):
    """Persistent asynchronous ingestion or maintenance job record."""

    job_id: str
    tenant_id: str
    collection_id: str
    job_type: str
    idempotency_key: str
    status: JobStatus = "pending"
    attempts: int = 0
    max_attempts: int = 3
    payload: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AuditEvent(BaseModel):
    """Immutable audit log entry for queries, ingestion, and admin actions."""

    event_id: str = Field(default_factory=lambda: new_id("aud"))
    timestamp: datetime = Field(default_factory=utc_now)
    tenant_id: str
    user_id: str
    action: str
    collection_id: str | None = None
    trace_id: str | None = None
    lane: str | None = None
    provider_used: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    outcome: str = "ok"
    metadata: dict[str, Any] = Field(default_factory=dict)
