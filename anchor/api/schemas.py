"""API request/response Pydantic v2 schemas (no ellipsis or RootModel)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from anchor.core.models import ACL, DataPolicy, GraderFailurePolicy


class CreateCollectionRequest(BaseModel):
    collection_id: str = Field(min_length=1, max_length=128)
    calibrated_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    grader_failure_policy: GraderFailurePolicy | None = None
    allowed_provider_policies: list[DataPolicy] | None = None


class UpdateCollectionRequest(BaseModel):
    calibrated_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    grader_failure_policy: GraderFailurePolicy | None = None
    allowed_provider_policies: list[DataPolicy] | None = None


class RollbackRequest(BaseModel):
    target_generation_id: str | None = None


class IngestDocumentRequest(BaseModel):
    collection_id: str = "default"
    document_id: str | None = None
    source_uri: str = "api://inline"
    display_name: str = "Untitled"
    public_url: str | None = None
    content: str = Field(min_length=1)
    mime_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    acl: ACL = Field(default_factory=ACL)


class UpdateACLRequest(BaseModel):
    acl: ACL


class RegisterSourceRequest(BaseModel):
    source_id: str = Field(min_length=1, max_length=128)
    source_type: str = Field(min_length=1)
    collection_id: str = "default"
    config: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    collection_id: str = "default"
    top_k: int | None = Field(default=None, ge=1, le=100)
    metadata_filter: dict[str, Any] | None = None


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    collection_id: str = "default"
    metadata_filter: dict[str, Any] | None = None
    conversation_history: list[dict[str, str]] | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=16, le=16384)
    stream: bool = False


class ChatMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "anchor-engine"
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=16, le=16384)
    collection_id: str = "default"
    metadata_filter: dict[str, Any] | None = None


class EvalRunRequest(BaseModel):
    collection_id: str = "default"
    items: list[dict[str, Any]] = Field(default_factory=list)


class AutoTuneRequest(BaseModel):
    collection_id: str = "default"
    items: list[dict[str, Any]] = Field(default_factory=list)
    max_trials: int = Field(default=4, ge=1, le=12)
