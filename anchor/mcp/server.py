"""Model Context Protocol (MCP) server for Anchor RAG using mcp 2.x MCPServer."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from anchor.core.models import ACL, DocumentInput, Principal
from anchor.sdk.engine import AnchorEngine


class SearchToolInput(BaseModel):
    """Input schema for hybrid search tool."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=4000, description="Search query text")
    collection_id: str = Field(default="default", description="Target collection identifier")
    tenant_id: str = Field(default="default", description="Tenant partition identifier")
    user_id: str = Field(default="mcp-agent", description="Caller user ID for ACL filtering")
    roles: list[str] = Field(default_factory=list, description="Caller roles for ACL filtering")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of chunks to return")


class AnswerToolInput(BaseModel):
    """Input schema for grounded CRAG answer tool."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=4000, description="User question")
    collection_id: str = Field(default="default", description="Target collection identifier")
    tenant_id: str = Field(default="default", description="Tenant partition identifier")
    user_id: str = Field(default="mcp-agent", description="Caller user ID for ACL filtering")
    roles: list[str] = Field(default_factory=list, description="Caller roles for ACL filtering")


class ListCollectionsInput(BaseModel):
    """Input schema for listing collections."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    tenant_id: str = Field(default="default", description="Tenant partition identifier")


class GetDocumentInput(BaseModel):
    """Input schema for inspecting document metadata."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    document_id: str = Field(min_length=1, description="Document identifier")
    collection_id: str = Field(default="default", description="Collection identifier")
    tenant_id: str = Field(default="default", description="Tenant identifier")


class IngestTextInput(BaseModel):
    """Input schema for ingesting text into an Anchor collection."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    text: str = Field(min_length=1, description="Document text or Markdown content")
    display_name: str = Field(min_length=1, description="Display title")
    collection_id: str = Field(default="default", description="Collection identifier")
    tenant_id: str = Field(default="default", description="Tenant identifier")
    visibility: str = Field(default="restricted", description="ACL visibility: public|private|restricted")
    allowed_roles: list[str] = Field(default_factory=list, description="Permitted roles")


def create_mcp_server(*, engine: AnchorEngine | None = None) -> MCPServer:
    """Create configured Anchor MCPServer exposing search, answer, collection, and ingest tools."""
    active_engine = engine or AnchorEngine()
    mcp = MCPServer("anchor_mcp")

    async def _ensure_init() -> None:
        if not active_engine._initialized:
            await active_engine.initialize()

    @mcp.tool(
        name="anchor_search",
        title="Anchor Hybrid Search",
        description="Run ACL-filtered hybrid (BM25 + dense + RRF + cross-encoder) search over an Anchor collection.",
        annotations=ToolAnnotations(
            title="Anchor Hybrid Search",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def anchor_search(params: SearchToolInput) -> str:
        await _ensure_init()
        principal = Principal(
            tenant_id=params.tenant_id, user_id=params.user_id, roles=params.roles
        )
        res = await active_engine.search(
            params.query,
            principal=principal,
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
        annotations=ToolAnnotations(
            title="Anchor Grounded Answer",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def anchor_answer(params: AnswerToolInput) -> str:
        await _ensure_init()
        principal = Principal(
            tenant_id=params.tenant_id, user_id=params.user_id, roles=params.roles
        )
        res = await active_engine.answer(
            params.query,
            principal=principal,
            collection_id=params.collection_id,
        )
        return json.dumps(
            {
                "trace_id": res.trace_id,
                "lane": res.lane,
                "index_generation": res.index_generation,
                "answer": res.answer,
                "degraded": res.degraded,
                "extractive_fallback": res.extractive_fallback,
                "citations": [c.model_dump(mode="json") for c in res.citations],
            },
            indent=2,
        )

    @mcp.tool(
        name="anchor_list_collections",
        title="List Anchor Collections",
        description="List indexed collections, active generation IDs, and chunk counts for a tenant.",
        annotations=ToolAnnotations(
            title="List Anchor Collections",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def anchor_list_collections(params: ListCollectionsInput) -> str:
        await _ensure_init()
        cols = await active_engine.store.list_collections(params.tenant_id)
        return json.dumps([c.model_dump(mode="json") for c in cols], indent=2)

    @mcp.tool(
        name="anchor_get_document",
        title="Get Document Metadata",
        description="Retrieve metadata and ACL state for a document in an Anchor collection.",
        annotations=ToolAnnotations(
            title="Get Document Metadata",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def anchor_get_document(params: GetDocumentInput) -> str:
        await _ensure_init()
        doc = await active_engine.store.get_document(
            params.tenant_id, params.collection_id, params.document_id
        )
        if doc is None:
            return json.dumps({"error": f"Document {params.document_id!r} not found"})
        return doc.model_dump_json(indent=2)

    @mcp.tool(
        name="anchor_ingest_text",
        title="Ingest Text Document",
        description="Idempotently ingest text or Markdown content into an Anchor collection with ACLs.",
        annotations=ToolAnnotations(
            title="Ingest Text Document",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def anchor_ingest_text(params: IngestTextInput) -> str:
        await _ensure_init()
        res = await active_engine.ingest(
            DocumentInput(
                tenant_id=params.tenant_id,
                collection_id=params.collection_id,
                source_uri=f"mcp://{params.display_name}",
                display_name=params.display_name,
                content=params.text,
                acl=ACL(visibility=params.visibility, allowed_roles=params.allowed_roles),  # type: ignore[arg-type]
            )
        )
        await active_engine.cache.invalidate_collection(params.tenant_id, params.collection_id)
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
