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
from anchor.core.models import DataPolicy, GraderFailurePolicy, OnUnsupportedPolicy, VerifyMode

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
    candidate = Path.cwd() / ".env"
    if candidate.exists():
        return bool(load_dotenv(dotenv_path=candidate, override=False))
    return bool(load_dotenv(override=False))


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


class PDFConfig(BaseModel):
    engine: Literal["pypdf", "pymupdf", "auto"] = "pypdf"
    cascade: list[Literal["native", "low_level", "ocr"]] = Field(
        default_factory=lambda: ["native", "low_level", "ocr"]
    )
    ocr_dpi: int = Field(default=150, ge=72, le=600)


class ChunkerConfig(BaseModel):
    markdown: Literal["header_aware", "recursive", "prose"] = "header_aware"
    size: int = Field(default=800, ge=64, le=16000)
    overlap: int = Field(default=100, ge=0, le=4000)
    parent_child: bool = False
    parent_size: int = Field(default=2000, ge=256, le=32000)

    @model_validator(mode="after")
    def _validate_overlap(self) -> ChunkerConfig:
        if self.overlap >= self.size:
            raise ValueError("chunker.overlap must be strictly smaller than chunker.size")
        return self


class ContextualizeConfig(BaseModel):
    enabled: bool = False
    max_chunks_per_doc: int = Field(default=50, ge=1, le=5000)


class IngestionConfig(BaseModel):
    pdf: PDFConfig = Field(default_factory=PDFConfig)
    chunker: ChunkerConfig = Field(default_factory=ChunkerConfig)
    contextualize: ContextualizeConfig = Field(default_factory=ContextualizeConfig)
    max_file_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)
    pii_mode: Literal["off", "detect", "redact", "block"] = "detect"
    injection_mode: Literal["off", "sanitize", "quarantine"] = "sanitize"


class RouterConfig(BaseModel):
    mode: Literal["rules", "rules_then_classifier"] = "rules_then_classifier"
    classifier_confidence_min: float = Field(default=0.65, ge=0.0, le=1.0)
    allow_agentic: bool = False


class LaneConfig(BaseModel):
    candidates: int = Field(default=20, ge=1, le=500)
    top_k: int = Field(default=3, ge=1, le=100)
    grading: Literal["none", "confidence_gated", "confidence_gated_batched", "always"] = (
        "confidence_gated"
    )
    max_rewrites: int = Field(default=0, ge=0, le=10)


class LanesConfig(BaseModel):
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


class FusionConfig(BaseModel):
    type: Literal["rrf", "linear"] = "rrf"
    k: int = Field(default=60, ge=1, le=500)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    sparse_weight: float = Field(default=1.0, ge=0.0, le=10.0)


class RerankerConfig(BaseModel):
    model: str = "lexical-calibrated-v1"
    provider: Literal["local", "hosted", "cross_encoder"] = "local"
    calibrate: bool = True


class EmbedderConfig(BaseModel):
    model: str = "anchor-hash-384"
    provider: Literal["local", "openai_compatible", "ollama", "gemini", "sentence_transformers"] = (
        "local"
    )
    dimension: int = Field(default=384, ge=32, le=4096)
    base_url: str | None = None
    api_key: str | None = None


class RetrievalConfig(BaseModel):
    router: RouterConfig = Field(default_factory=RouterConfig)
    lanes: LanesConfig = Field(default_factory=LanesConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    confidence_threshold: float | Literal["auto"] = "auto"
    default_confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    grader_failure: GraderFailurePolicy = "fail_open"
    context_token_budget: int = Field(default=3500, ge=256, le=64000)


class SemanticCacheConfig(BaseModel):
    enabled: bool = True
    threshold: float = Field(default=0.95, ge=0.5, le=1.0)
    max_entries: int = Field(default=500, ge=1, le=100000)
    ttl_s: int = Field(default=86400, ge=1)
    scope: list[Literal["tenant", "acl"]] = Field(default_factory=lambda: ["tenant", "acl"])


class CacheConfig(BaseModel):
    semantic: SemanticCacheConfig = Field(default_factory=SemanticCacheConfig)


class ProviderSpec(BaseModel):
    name: str
    type: Literal["gemini", "groq", "openai_compatible", "anthropic", "ollama", "local_extractive", "mock"] = (
        "openai_compatible"
    )
    policy: DataPolicy = "trusted-cloud"
    model: str = "gpt-4o-mini"
    base_url: str | None = None
    api_key: str | None = None
    enabled: bool = True


class VerifyConfig(BaseModel):
    mode: VerifyMode = "strict"
    on_unsupported: OnUnsupportedPolicy = "abstain"


class GenerationConfig(BaseModel):
    providers: list[ProviderSpec] = Field(default_factory=list)
    auto_detect_env: bool = True
    timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)
    total_budget_s: float = Field(default=90.0, gt=0.0, le=600.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    extractive_fallback: bool = True
    strip_reasoning_tags: bool = True
    verify: VerifyConfig = Field(default_factory=VerifyConfig)


class SecurityConfig(BaseModel):
    acl: Literal["required", "optional"] = "required"
    shield_sources: bool = True
    allowed_provider_policies: list[DataPolicy] = Field(
        default_factory=lambda: ["local", "trusted-cloud"]
    )
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8000", "http://127.0.0.1:8000"]
    )


class StoreConfig(BaseModel):
    backend: Literal["embedded", "memory", "postgres", "qdrant"] = "embedded"
    data_dir: str = ".anchor_data"
    dsn: str | None = None


class PipelineConfig(BaseModel):
    """Top-level declarative Anchor pipeline configuration."""

    version: Literal[1] = 1
    collection: str = "default"
    store: StoreConfig = Field(default_factory=StoreConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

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
    return yaml.safe_dump(data, sort_keys=False)
