"""Model Context Protocol (MCP) server for Anchor RAG using mcp 2.x MCPServer.

Identity model
--------------
Tool inputs never carry identity. The caller's tenant, user, and roles come from:

* **stdio** (default): the principal bound when the server is launched (``anchor mcp --tenant ...
  --user ... --roles ...``). Only the local process that spawned the server can talk to it.
* **streamable-http**: a bearer token on every request (an Anchor API key or JWT), verified by
  :class:`AnchorTokenVerifier`. Unauthenticated HTTP requests are rejected by the MCP SDK.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from anchor.core.errors import (
    AuthenticationError,
    AuthorizationError,
    DocumentConflictError,
    GenerationNotFoundError,
    IngestionError,
)
from anchor.core.models import ACL, DocumentInput, Principal
from anchor.sdk.engine import AnchorEngine
from anchor.security.acl import can_manage_document, is_principal_authorized
from anchor.security.auth import AuthManager

_COLLECTION_FIELD = Field(
    default="default",
    min_length=1,
    max_length=128,
    pattern=r"^[A-Za-z0-9_.:-]+$",
    description="Target collection identifier",
)


class SearchToolInput(BaseModel):
    """Input schema for hybrid search tool."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=4000, description="Search query text")
    collection_id: str = _COLLECTION_FIELD
    top_k: int = Field(default=5, ge=1, le=50, description="Number of chunks to return")


class AnswerToolInput(BaseModel):
    """Input schema for grounded CRAG answer tool."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=4000, description="User question")
    collection_id: str = _COLLECTION_FIELD


class ListCollectionsInput(BaseModel):
    """Input schema for listing collections (scoped to the caller's tenant)."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class GetDocumentInput(BaseModel):
    """Input schema for inspecting document metadata."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    document_id: str = Field(min_length=1, max_length=256, description="Document identifier")
    collection_id: str = _COLLECTION_FIELD


class IngestTextInput(BaseModel):
    """Input schema for ingesting text into an Anchor collection."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    text: str = Field(min_length=1, max_length=2_000_000, description="Document text or Markdown")
    display_name: str = Field(min_length=1, max_length=512, description="Display title")
    collection_id: str = _COLLECTION_FIELD
    visibility: Literal["public", "private", "restricted"] = Field(
        default="restricted", description="ACL visibility"
    )
    allowed_roles: list[str] = Field(default_factory=list, max_length=64, description="Permitted roles")


class AnchorTokenVerifier:
    """Verifies MCP bearer tokens as Anchor API keys or HS256 JWTs."""

    def __init__(self, auth: AuthManager) -> None:
        self.auth = auth

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            try:
                principal = self.auth.authenticate_api_key(token)
            except AuthenticationError:
                principal = self.auth.authenticate_bearer(token)
        except AuthenticationError:
            return None
        return AccessToken(
            token=token,
            client_id=principal.user_id,
            scopes=[],
            subject=principal.user_id,
            claims={
                "tenant_id": principal.tenant_id,
                "roles": list(principal.roles),
                "is_admin": principal.is_admin,
                "auth_method": principal.auth_method,
            },
        )


def _principal_from_token(token: AccessToken) -> Principal:
    claims: dict[str, Any] = dict(token.claims or {})
    return Principal(
        tenant_id=str(claims.get("tenant_id") or "default"),
        user_id=str(token.subject or token.client_id),
        roles=[str(r) for r in claims.get("roles") or []],
        is_admin=bool(claims.get("is_admin", False)),
        auth_method=f"mcp_{claims.get('auth_method', 'token')}",
    )


def create_mcp_server(
    *,
    engine: AnchorEngine | None = None,
    principal: Principal | None = None,
    http_auth: bool = False,
    host: str = "127.0.0.1",
    port: int = 8001,
) -> MCPServer:
    """Create an Anchor MCPServer exposing search, answer, collection, and ingest tools.

    ``principal`` is the identity used for stdio sessions (default: tenant ``default``, user
    ``mcp-agent``, no roles). With ``http_auth=True`` every request must carry a bearer token,
    and that token's identity is used instead.
    """
    active_engine = engine or AnchorEngine()
    bound = principal or Principal(tenant_id="default", user_id="mcp-agent", auth_method="mcp_stdio")

    server_kwargs: dict[str, Any] = {}
    if http_auth:
        base = f"http://{host}:{port}"
        server_kwargs["token_verifier"] = AnchorTokenVerifier(active_engine.auth)
        server_kwargs["auth"] = AuthSettings.model_validate(
            {"issuer_url": base, "resource_server_url": f"{base}/mcp"}
        )
    mcp = MCPServer("anchor_mcp", **server_kwargs)

    async def _ensure_init() -> None:
        if not active_engine.is_ready:
            await active_engine.initialize()

    def _caller() -> Principal:
        token = get_access_token()
        if token is not None:
            return _principal_from_token(token)
        if http_auth:
            raise PermissionError("Authentication required")
        return bound

    read_only = ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    )

    @mcp.tool(
        name="anchor_search",
        title="Anchor Hybrid Search",
        description="Run ACL-filtered hybrid (BM25 + dense + RRF + rerank) search over an Anchor collection.",
        annotations=read_only,
    )
    async def anchor_search(params: SearchToolInput) -> str:
        await _ensure_init()
        res = await active_engine.search(
            params.query,
            principal=_caller(),
            collection_id=params.collection_id,
            top_k=params.top_k,
        )
        payload: dict[str, Any] = {
            "trace_id": res.trace_id,
            "lane": res.lane,
            "index_generation": res.index_generation,
            "results": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "document_id": item.chunk.document_id,
                    "display_name": item.chunk.display_name,
                    "section_path": item.chunk.section_path,
                    "calibrated_score": item.calibrated_score,
                    "text": item.chunk.text,
                    "why": item.why,
                }
                for item in res.results
            ],
        }
        return json.dumps(payload, indent=2)

    @mcp.tool(
        name="anchor_answer",
        title="Anchor Grounded Answer",
        description="Run Anchor's adaptive CRAG pipeline to produce a cited, verified answer or honest degradation.",
        annotations=read_only,
    )
    async def anchor_answer(params: AnswerToolInput) -> str:
        await _ensure_init()
        res = await active_engine.answer(
            params.query, principal=_caller(), collection_id=params.collection_id
        )
        return json.dumps(
            {
                "trace_id": res.trace_id,
                "lane": res.lane,
                "index_generation": res.index_generation,
                "answer": res.answer,
                "degraded": res.degraded,
                "verified": res.verified,
                "extractive_fallback": res.extractive_fallback,
                "citations": [c.model_dump(mode="json") for c in res.citations],
            },
            indent=2,
        )

    @mcp.tool(
        name="anchor_list_collections",
        title="List Anchor Collections",
        description="List indexed collections, active generation IDs, and chunk counts for your tenant.",
        annotations=read_only,
    )
    async def anchor_list_collections(params: ListCollectionsInput) -> str:
        await _ensure_init()
        cols = await active_engine.store.list_collections(_caller().tenant_id)
        return json.dumps([c.model_dump(mode="json") for c in cols], indent=2)

    @mcp.tool(
        name="anchor_get_document",
        title="Get Document Metadata",
        description="Retrieve metadata and ACL state for a document you are allowed to read.",
        annotations=read_only,
    )
    async def anchor_get_document(params: GetDocumentInput) -> str:
        await _ensure_init()
        caller = _caller()
        doc = await active_engine.store.get_document(
            caller.tenant_id, params.collection_id, params.document_id
        )
        if doc is None or not (
            caller.is_admin or is_principal_authorized(caller, doc.acl, tenant_id=caller.tenant_id)
        ):
            return json.dumps({"error": f"Document {params.document_id!r} not found"})
        return doc.model_dump_json(indent=2)

    @mcp.tool(
        name="anchor_ingest_text",
        title="Ingest Text Document",
        description="Idempotently ingest text or Markdown content into an Anchor collection with ACLs.",
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
        ),
    )
    async def anchor_ingest_text(params: IngestTextInput) -> str:
        await _ensure_init()
        caller = _caller()
        doc_input = DocumentInput(
            tenant_id=caller.tenant_id,
            collection_id=params.collection_id,
            source_uri=f"mcp://{caller.user_id}/{params.display_name}",
            display_name=params.display_name,
            content=params.text,
            acl=ACL(
                visibility=params.visibility,
                owner_id=caller.user_id,
                allowed_roles=params.allowed_roles,
            ),
        )
        doc_id = active_engine.ingestion.derive_document_id(doc_input)
        existing = await active_engine.store.get_document(caller.tenant_id, params.collection_id, doc_id)
        if existing is not None and not can_manage_document(
            caller, existing.acl, tenant_id=caller.tenant_id
        ):
            return json.dumps({"error": "A document with this name exists and belongs to someone else"})
        try:
            res = await active_engine.ingest(
                doc_input, expected_owner=None if caller.is_admin else caller.user_id,
                expected_revision=existing.revision if existing is not None else "absent",
            )
        except (AuthorizationError, DocumentConflictError, GenerationNotFoundError, IngestionError) as exc:
            return json.dumps({"error": str(exc)})
        return json.dumps(
            {
                "document_id": res.document_id,
                "generation_id": res.generation_id,
                "chunks_written": res.chunks_written,
                "chunks_skipped": res.chunks_skipped,
            },
            indent=2,
        )

    return mcp
