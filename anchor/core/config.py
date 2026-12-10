"""Declarative versioned YAML pipeline configuration and validation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator
from pydantic import ValidationError as PydanticValidationError

from anchor.core.errors import ConfigError
from anchor.core.models import (
    DataPolicy,
    GraderFailurePolicy,
    OnUnsupportedPolicy,
    VerifyMode,
    default_data_policies,
)

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def load_anchor_env(env_path: str | Path | None = None, *, force: bool = False) -> bool:
    """Load variables from .env without overriding already-set environment variables."""
    if not force and os.environ.get("ANCHOR_DISABLE_DOTENV") == "1":
        return False
    if env_path is not None:
        target = Path(env_path)
        if not target.exists():
            return False
        return bool(load_dotenv(dotenv_path=target, override=False))
    # Only the working directory's .env is honoured: never walk up into parent directories.
    candidate = Path.cwd() / ".env"
    if candidate.exists():
        return bool(load_dotenv(dotenv_path=candidate, override=False))
    return False


def interpolate_env_vars(value: Any) -> Any:
    """Recursively resolve ${VAR} and ${VAR:-default} expressions in YAML structures."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2)
            env_val = os.environ.get(var_name)
            if env_val is not None and env_val != "":
                return env_val
            return default_val if default_val is not None else ""

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [interpolate_env_vars(item) for item in value]
    if isinstance(value, dict):
        return {k: interpolate_env_vars(v) for k, v in value.items()}
    return value


def _default_cors_origins() -> list[str]:
    raw = os.environ.get("ANCHOR_CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return ["http://localhost:8000", "http://127.0.0.1:8000"]


PdfTier = Literal["native", "low_level", "ocr"]
CacheScope = Literal["tenant", "acl"]
SourceType = Literal["push", "web", "filesystem", "git", "sql_table"]


def _default_pdf_cascade() -> list[PdfTier]:
    return ["native", "low_level", "ocr"]


def _default_cache_scope() -> list[CacheScope]:
    return ["tenant", "acl"]


def _default_source_types() -> list[SourceType]:
    return ["push", "web"]


class ConfigModel(BaseModel, extra="forbid"):
    """Reject misspelled operator settings at every nesting level."""


class PDFConfig(ConfigModel):
    engine: Literal["pypdf", "pymupdf", "auto"] = "pypdf"
    cascade: list[PdfTier] = Field(
        default_factory=_default_pdf_cascade
    )
    ocr_dpi: int = Field(default=150, ge=72, le=600)


class ChunkerConfig(ConfigModel):
    markdown: Literal["header_aware"] = "header_aware"
    size: int = Field(default=800, ge=64, le=16000)
    overlap: int = Field(default=100, ge=0, le=4000)
    parent_child: bool = False
    parent_size: int = Field(default=2000, ge=256, le=32000)

    @model_validator(mode="after")
    def _validate_overlap(self) -> ChunkerConfig:
        if self.overlap >= self.size:
            raise ValueError("chunker.overlap must be strictly smaller than chunker.size")
        return self


class ContextualizeConfig(ConfigModel):
    enabled: bool = False
    max_chunks_per_doc: int = Field(default=50, ge=1, le=5000)


class IngestionConfig(ConfigModel):
    pdf: PDFConfig = Field(default_factory=PDFConfig)
    chunker: ChunkerConfig = Field(default_factory=ChunkerConfig)
    contextualize: ContextualizeConfig = Field(default_factory=ContextualizeConfig)
    max_file_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)
    pii_mode: Literal["off", "detect", "redact", "block"] = "detect"
    injection_mode: Literal["off", "sanitize", "quarantine"] = "sanitize"


class RouterConfig(ConfigModel):
    mode: Literal["rules", "rules_then_classifier"] = "rules_then_classifier"
    classifier_confidence_min: float = Field(default=0.65, ge=0.0, le=1.0)
    allow_agentic: bool = False


class LaneConfig(ConfigModel):
    candidates: int = Field(default=20, ge=1, le=500)
    top_k: int = Field(default=3, ge=1, le=100)
    grading: Literal["none", "confidence_gated", "confidence_gated_batched", "always"] = (
        "confidence_gated"
    )
    max_rewrites: int = Field(default=0, ge=0, le=10)


class LanesConfig(ConfigModel):
    simple: LaneConfig = Field(
        default_factory=lambda: LaneConfig(
            candidates=20, top_k=3, grading="confidence_gated", max_rewrites=0
        )
    )
    complex: LaneConfig = Field(
        default_factory=lambda: LaneConfig(
            candidates=30, top_k=5, grading="confidence_gated_batched", max_rewrites=3
        )
    )


class FusionConfig(ConfigModel):
    type: Literal["rrf"] = "rrf"
    k: int = Field(default=60, ge=1, le=500)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    sparse_weight: float = Field(default=1.0, ge=0.0, le=10.0)


class RerankerConfig(ConfigModel):
    model: str = "lexical-calibrated-v1"
    provider: Literal["local", "hosted", "cross_encoder"] = "local"
    calibrate: bool = True


    @model_validator(mode="before")
    @classmethod
    def provider_model(cls, data: Any) -> Any:
        defaults = {"cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2", "hosted": "rerank-english-v3.0"}
        if isinstance(data, dict) and data.get("provider") in defaults:
            return {"model": defaults[data["provider"]], **data}
        return data


class EmbedderConfig(ConfigModel):
    model: str = "anchor-hash-384"
    provider: Literal["local", "openai_compatible", "ollama", "gemini", "sentence_transformers"] = (
        "local"
    )
    dimension: int = Field(default=384, ge=32, le=4096)
    base_url: str | None = None
    api_key: str | None = None


    @model_validator(mode="before")
    @classmethod
    def provider_defaults(cls, data: Any) -> Any:
        defaults = {
            "openai_compatible": ("text-embedding-3-small", 1536),
            "ollama": ("nomic-embed-text", 768),
            "gemini": ("text-embedding-004", 768),
            "sentence_transformers": ("BAAI/bge-small-en-v1.5", 384),
        }
        if isinstance(data, dict) and data.get("provider") in defaults:
            model, dimension = defaults[data["provider"]]
            return {"model": model, "dimension": dimension, **data}
        return data


class RetrievalConfig(ConfigModel):
    router: RouterConfig = Field(default_factory=RouterConfig)
    lanes: LanesConfig = Field(default_factory=LanesConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    confidence_threshold: float | Literal["auto"] = "auto"
    default_confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    grader_failure: GraderFailurePolicy = "fail_open"
    context_token_budget: int = Field(default=3500, ge=256, le=64000)


class SemanticCacheConfig(ConfigModel):
    enabled: bool = True
    threshold: float = Field(default=0.95, ge=0.5, le=1.0)
    max_entries: int = Field(default=500, ge=1, le=100000)
    max_entries_per_tenant: int = Field(default=200, ge=1, le=100000)
    ttl_s: int = Field(default=86400, ge=1)
    scope: list[CacheScope] = Field(default_factory=_default_cache_scope)

    @model_validator(mode="after")
    def _validate_scope(self) -> SemanticCacheConfig:
        if "tenant" not in self.scope or "acl" not in self.scope:
            raise ValueError(
                "cache.semantic.scope must include both 'tenant' and 'acl'; a narrower scope "
                "would share cached answers across tenants or permission levels"
            )
        return self


class CacheConfig(ConfigModel):
    backend: Literal["auto", "memory", "embedded", "redis"] = "auto"
    redis_url: str | None = Field(default=None, description="Required when cache.backend is 'redis'")
    semantic: SemanticCacheConfig = Field(default_factory=SemanticCacheConfig)

    @model_validator(mode="after")
    def _validate_backend(self) -> CacheConfig:
        if self.backend == "redis" and not self.redis_url:
            raise ValueError("cache.redis_url is required when cache.backend is 'redis'")
        return self


class ProviderSpec(ConfigModel):
    name: str
    type: Literal["gemini", "groq", "openai_compatible", "anthropic", "ollama"] = (
        "openai_compatible"
    )
    policy: DataPolicy = "trusted-cloud"
    model: str | None = Field(
        default=None, description="Model id; defaults to a sensible per-provider model when omitted"
    )
    base_url: str | None = None
    api_key: str | None = None
    enabled: bool = True


class VerifyConfig(ConfigModel):
    mode: VerifyMode = "strict"
    on_unsupported: OnUnsupportedPolicy = "abstain"


class GenerationConfig(ConfigModel):
    providers: list[ProviderSpec] = Field(default_factory=list)
    auto_detect_env: bool = True
    timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)
    total_budget_s: float = Field(default=90.0, gt=0.0, le=600.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    extractive_fallback: bool = True
    strip_reasoning_tags: bool = True
    verify: VerifyConfig = Field(default_factory=VerifyConfig)


class SourcePolicyConfig(ConfigModel):
    """Operator allow-lists for connectors that can be triggered over the network API."""

    allowed_types: list[SourceType] = Field(
        default_factory=_default_source_types
    )
    filesystem_roots: list[str] = Field(
        default_factory=list,
        description="Directories under which filesystem/git sources may be registered via the API",
    )
    sql_dsns: list[str] = Field(
        default_factory=list, description="Exact SQL DSNs that sql_table sources may use via the API"
    )
    max_sync_bytes: int = Field(default=256 * 1024 * 1024, gt=0)
    max_sync_documents: int = Field(default=10_000, gt=0)
    web_allowed_domains: list[str] = Field(
        default_factory=list,
        description="If non-empty, web sources may only fetch these domains (and subdomains)",
    )
    allow_http: bool = False


class RateLimitConfig(ConfigModel):
    enabled: bool = True
    requests_per_minute: int = Field(default=600, ge=1, le=1_000_000)
    burst: int = Field(default=120, ge=1, le=100_000)


class SecurityConfig(ConfigModel):
    acl: Literal["required", "optional"] = "required"
    shield_sources: bool = True
    sources: SourcePolicyConfig = Field(default_factory=SourcePolicyConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    public_metrics: bool = False
    allowed_provider_policies: list[DataPolicy] = Field(
        default_factory=default_data_policies
    )
    cors_origins: list[str] = Field(default_factory=lambda: _default_cors_origins())


class StoreConfig(ConfigModel):
    backend: Literal["embedded", "memory", "postgres", "qdrant"] = "embedded"
    data_dir: str = Field(default_factory=lambda: os.environ.get("ANCHOR_DATA_DIR") or ".anchor_data")
    dsn: str | None = Field(default=None, description="PostgreSQL DSN for backend=postgres")
    url: str | None = Field(default=None, description="Qdrant URL (or ':memory:') for backend=qdrant")
    qdrant_api_key: str | None = None
    keep_retired_generations: int = Field(default=1, ge=0, le=100)

    @model_validator(mode="after")
    def _validate_backend(self) -> StoreConfig:
        if self.backend == "postgres" and not self.dsn:
            raise ValueError("store.dsn is required when store.backend is 'postgres'")
        if self.backend == "qdrant" and not self.url:
            raise ValueError("store.url is required when store.backend is 'qdrant'")
        return self


class PipelineConfig(ConfigModel):
    """Top-level declarative Anchor pipeline configuration."""

    version: Literal[1] = 1
    collection: str = "default"
    store: StoreConfig = Field(default_factory=StoreConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

    def check_retrieval_egress(self, policies: list[DataPolicy], *, rerank: bool) -> None:
        from anchor.core.errors import ValidationError

        remote = self.retrieval.embedder.provider in {"openai_compatible", "gemini", "ollama"}
        network_adapter = remote or (rerank and self.retrieval.reranker.provider == "hosted")
        if network_adapter and ("trusted-cloud" not in self.security.allowed_provider_policies or "trusted-cloud" not in policies):
            raise ValidationError("Collection policy disallows network retrieval adapters")

    def resolved_confidence_threshold(self, calibrated: float | None = None) -> float:
        """Return explicit threshold or calibrated collection threshold."""
        if isinstance(self.retrieval.confidence_threshold, (int, float)):
            return float(self.retrieval.confidence_threshold)
        if calibrated is not None:
            return calibrated
        return self.retrieval.default_confidence_threshold


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    """Load, interpolate environment variables (from .env + env), and validate a YAML pipeline config."""
    load_anchor_env()
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Pipeline config file does not exist: {config_path}")
    try:
        raw_text = config_path.read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw_text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {config_path}: {exc}") from exc

    if not isinstance(loaded, dict):
        raise ConfigError(f"Pipeline config root must be a YAML mapping in {config_path}")

    resolved = interpolate_env_vars(loaded)
    try:
        return PipelineConfig.model_validate(resolved)
    except PydanticValidationError as exc:
        raise ConfigError(f"Invalid pipeline config in {config_path}: {exc}") from exc


def dump_pipeline_config_yaml(config: PipelineConfig) -> str:
    """Serialize a PipelineConfig cleanly to YAML while redacting provider api_key values."""
    data = config.model_dump(mode="json")
    for prov in data.get("generation", {}).get("providers", []):
        if prov.get("api_key"):
            prov["api_key"] = "${REDACTED_API_KEY}"
    embedder = data.get("retrieval", {}).get("embedder", {})
    if embedder.get("api_key"):
        embedder["api_key"] = "${REDACTED_API_KEY}"
    for section, field, variable in (
        ("store", "qdrant_api_key", "ANCHOR_QDRANT_API_KEY"),
        ("store", "dsn", "ANCHOR_STORE_DSN"),
        ("store", "url", "ANCHOR_STORE_URL"),
        ("cache", "redis_url", "ANCHOR_REDIS_URL"),
    ):
        if data[section].get(field):
            data[section][field] = "${" + variable + "}"
    sources = data["security"]["sources"]
    sources["sql_dsns"] = [f"${{ANCHOR_SQL_DSN_{i}}}" for i in range(len(sources["sql_dsns"]))]
    return yaml.safe_dump(data, sort_keys=False)
