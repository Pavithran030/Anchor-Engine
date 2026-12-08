"""Anchor standalone RAG engine package.

Zero-infra local-first hybrid RAG (SQLite FTS5 + dense cosine + RRF + CRAG),
ACL-in-query security, PII/injection gates, and automatic .env LLM routing.
"""

from __future__ import annotations

__version__ = "0.1.0"

from anchor.core.config import PipelineConfig, load_anchor_env, load_pipeline_config
from anchor.core.models import (
    ACL,
    AnswerResponse,
    AuditEvent,
    Citation,
    CollectionInfo,
    DocumentInput,
    Principal,
    SearchResponse,
)
from anchor.sdk.client import AnchorClient, AsyncAnchorClient
from anchor.sdk.engine import AnchorEngine
from anchor.security.compliance import ComplianceFinding, ComplianceReport, evaluate_compliance

__all__ = [
    "ACL",
    "AnchorClient",
    "AnchorEngine",
    "AnswerResponse",
    "AsyncAnchorClient",
    "AuditEvent",
    "Citation",
    "CollectionInfo",
    "ComplianceFinding",
    "ComplianceReport",
    "DocumentInput",
    "PipelineConfig",
    "Principal",
    "SearchResponse",
    "__version__",
    "create_app",
    "evaluate_compliance",
    "load_anchor_env",
    "load_pipeline_config",
]


def __getattr__(name: str) -> object:
    if name == "create_app":
        from anchor.api.app import create_app

        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
