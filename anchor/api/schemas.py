"""API request/response Pydantic v2 schemas with strict input bounds."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from anchor.core.models import ACL, DataPolicy, GraderFailurePolicy

MetaScalar = str | int | float | bool | None
MetadataFilter = dict[str, MetaScalar | list[str | int | float | bool]]
CollectionId = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")]
SourceType = Literal["push", "web", "filesystem", "git", "sql_table"]


class CreateCollectionRequest(BaseModel):
    collection_id: CollectionId
    calibrated_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    grader_failure_policy: GraderFailurePolicy | None = None
    allowed_provider_policies: list[DataPolicy] | None = None


class UpdateCollectionRequest(BaseModel):
    calibrated_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    grader_failure_policy: GraderFailurePolicy | None = None
    allowed_provider_policies: list[DataPolicy] | None = None


class RollbackRequest(BaseModel):
    target_generation_id: str | None = Field(default=None, max_length=128)


class IngestDocumentRequest(BaseModel):
    collection_id: CollectionId = "default"
    document_id: str | None = Field(default=None, min_length=1, max_length=256)
    source_uri: str | None = Field(
        default=None,
        min_length=1,
        max_length=2048,
        description="Stable source identifier; re-ingesting the same source replaces the document. "
        "When omitted (and no document_id is given) every request creates a new document.",
    )
    display_name: str = Field(default="Untitled", min_length=1, max_length=512)
    public_url: str | None = Field(default=None, max_length=2048)
    content: str = Field(min_length=1, pattern=r"\S")
    mime_type: str | None = Field(default=None, max_length=255)
    metadata: dict[str, Any] = Field(default_factory=dict)
    acl: ACL = Field(default_factory=ACL)


class UpdateACLRequest(BaseModel):
    acl: ACL


class RegisterSourceRequest(BaseModel):
    source_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    source_type: SourceType
    collection_id: CollectionId = "default"
    config: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    collection_id: CollectionId = "default"
    top_k: int | None = Field(default=None, ge=1, le=100)
    metadata_filter: MetadataFilter | None = Field(default=None, max_length=32)


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=16000)


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    collection_id: CollectionId = "default"
    metadata_filter: MetadataFilter | None = Field(default=None, max_length=32)
    conversation_history: list[ConversationTurn] | None = Field(default=None, max_length=50)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=16, le=16384)
    stream: bool = False

    def history_dicts(self) -> list[dict[str, str]] | None:
        if not self.conversation_history:
            return None
        return [t.model_dump() for t in self.conversation_history]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str = Field(max_length=32000)


class OpenAIChatRequest(BaseModel):
    model: str = Field(default="anchor-rag", max_length=128)
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    stream: bool = False
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=16, le=16384)
    collection_id: CollectionId = "default"
    metadata_filter: MetadataFilter | None = Field(default=None, max_length=32)


class EvalRunRequest(BaseModel):
    collection_id: CollectionId = "default"
    items: list[dict[str, Any]] = Field(default_factory=list, max_length=1000)


class AutoTuneRequest(BaseModel):
    collection_id: CollectionId = "default"
    items: list[dict[str, Any]] = Field(default_factory=list, max_length=500)
    max_trials: int = Field(default=4, ge=1, le=12)
    max_documents: int = Field(default=200, ge=1, le=2000)
