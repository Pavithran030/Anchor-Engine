"""FastAPI routers for collections, documents, sources, search, answer/SSE, OpenAI-compat, eval, jobs, admin.

Authorization model
-------------------
* Every ``/v1`` route requires an authenticated principal (API key, JWT, admin key, or the
  explicitly enabled local-dev anonymous mode) and is scoped to that principal's tenant.
* Reads are filtered by document ACLs. Writes to an existing document require ownership or tenant
  admin rights. Collection settings, rollbacks, sources, retries, and autotune are admin-only.
* ``/v1/admin`` routes are cross-tenant operator tools guarded by ``X-Admin-Key``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterable
from contextlib import aclosing
from typing import Annotated, Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

from anchor.api.deps import AdminDep, AdminPrincipalDep, EngineDep, PrincipalDep, require_admin
from anchor.api.schemas import (
    AnswerRequest,
    AutoTuneRequest,
    CollectionId,
    CreateCollectionRequest,
    EvalRunRequest,
    IngestDocumentRequest,
    OpenAIChatRequest,
    RegisterSourceRequest,
    RollbackRequest,
    SearchRequest,
    UpdateACLRequest,
    UpdateCollectionRequest,
)
from anchor.core.errors import (
    AnchorError,
    AuthorizationError,
    CollectionNotFoundError,
    GenerationNotFoundError,
    IngestionError,
    ValidationError,
)
from anchor.core.models import (
    ACL,
    AnswerResponse,
    AuditEvent,
    ChunkRecord,
    DocumentInput,
    DocumentRecord,
    JobRecord,
    Principal,
    SearchResponse,
    new_id,
)
from anchor.eval.autotune import run_autotune
from anchor.eval.runner import EvalItem, evaluate_engine
from anchor.eval.synthetic import estimate_synthetic_cost, generate_synthetic_eval_items
from anchor.ingest.parsers import ParsedDocument, ParsedSegment
from anchor.ingest.pipeline import IngestResult
from anchor.sdk.engine import AnchorEngine, _JobFailed
from anchor.security.acl import can_manage_document, is_principal_authorized

logger = logging.getLogger("anchor.api")

health_router = APIRouter(tags=["health"])
v1_router = APIRouter(prefix="/v1", tags=["v1"])
admin_router = APIRouter(
    prefix="/v1/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)

_UPLOAD_CHUNK = 1024 * 1024


def _fallback_answer(exc: BaseException) -> AnswerResponse:
    logger.exception("answer pipeline failed", exc_info=exc)
    return AnswerResponse(
        trace_id=new_id("tr"),
        lane="simple",
        index_generation="none",
        collection_version="none",
        answer="An internal fallback occurred while answering; please retry or narrow your query.",
        citations=[],
        degraded=True,
        degradation_reason=f"graceful_degradation:{type(exc).__name__}",
        extractive_fallback=True,
    )


def _ingest_summary(res: IngestResult) -> dict[str, Any]:
    return {
        "document_id": res.document_id,
        "collection_id": res.collection_id,
        "generation_id": res.generation_id,
        "chunks_written": res.chunks_written,
        "chunks_skipped": res.chunks_skipped,
        "embeddings_computed": res.embeddings_computed,
        "warnings": res.warnings,
        "parser_tier_used": res.parser_tier_used,
    }


async def _load_document_for_write(
    engine: AnchorEngine, principal: Principal, collection_id: str, document_id: str
) -> DocumentRecord:
    doc = await engine.store.get_document(principal.tenant_id, collection_id, document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    if can_manage_document(principal, doc.acl, tenant_id=principal.tenant_id):
        return doc
    if is_principal_authorized(principal, doc.acl, tenant_id=principal.tenant_id):
        raise HTTPException(
            status_code=403, detail="Only the document owner or a tenant admin may modify it"
        )
    # Do not reveal the existence of documents the caller cannot read.
    raise HTTPException(status_code=404, detail="Document not found")


def _effective_acl(principal: Principal, requested: ACL) -> ACL:
    """Non-admins always own what they ingest; admins may assign any owner."""
    if principal.is_admin and requested.owner_id:
        return requested
    return requested.model_copy(update={"owner_id": principal.user_id})


async def _guarded_ingest(
    engine: AnchorEngine, principal: Principal, doc_input: DocumentInput
) -> IngestResult:
    """Ingest after verifying the caller may overwrite an existing document with the same id."""
    document_id = doc_input.document_id or engine.ingestion.derive_document_id(doc_input)
    existing = await engine.store.get_document(principal.tenant_id, doc_input.collection_id, document_id)
    if existing is not None and not can_manage_document(
        principal, existing.acl, tenant_id=principal.tenant_id
    ):
        raise HTTPException(
            status_code=403,
            detail="A document with this id/source already exists and is owned by someone else",
        )
    doc_input.document_id = document_id
    try:
        res = await engine.ingest(
            doc_input, expected_owner=None if principal.is_admin else principal.user_id,
            expected_revision=existing.revision if existing is not None else "absent",
        )
    except IngestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await engine.audit_logger.record(
        AuditEvent(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            action="ingest_document",
            collection_id=doc_input.collection_id,
            outcome=f"chunks_written={res.chunks_written}",
            metadata={"document_id": res.document_id},
        )
    )
    return res


# ---------- Health & Metrics ----------


@health_router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@health_router.get("/readyz")
async def readyz(engine: EngineDep) -> dict[str, Any]:
    if not engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Engine is still warming up",
        )
    return {"ready": True}


@health_router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics(request: Request, engine: EngineDep) -> str:
    if not engine.config.security.public_metrics and not engine.auth.verify_admin(
        request.headers.get("X-Admin-Key")
    ):
        raise HTTPException(status_code=403, detail="Metrics require the admin key")
    return engine.metrics.render_prometheus()


@v1_router.get("/metrics")
async def json_metrics(engine: EngineDep, _admin: AdminDep) -> dict[str, Any]:
    return {
        "metrics": engine.metrics.summary(),
        "cache": await engine.cache.stats(),
        "jobs": await engine.jobs.queue_depth(),
    }


@v1_router.get("/whoami")
async def whoami(principal: PrincipalDep) -> dict[str, Any]:
    return {"principal": principal.model_dump(mode="json")}


# ---------- Collections & Generations ----------


@v1_router.post("/collections")
async def create_collection(
    req: CreateCollectionRequest, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    updates = req.model_dump(exclude_none=True, exclude={"collection_id"})
    if updates and not principal.is_admin:
        raise HTTPException(status_code=403, detail="Collection settings require tenant admin")
    col = await engine.store.ensure_collection(principal.tenant_id, req.collection_id)
    if updates:
        col = await engine.store.update_collection_settings(
            principal.tenant_id, req.collection_id, updates
        )
    return {"collection": col.model_dump(mode="json")}


@v1_router.get("/collections")
async def list_collections(engine: EngineDep, principal: PrincipalDep) -> dict[str, Any]:
    cols = await engine.store.list_collections(principal.tenant_id)
    return {"collections": [c.model_dump(mode="json") for c in cols]}


@v1_router.get("/collections/{collection_id}")
async def get_collection(
    collection_id: CollectionId, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    col = await engine.store.get_collection(principal.tenant_id, collection_id)
    if col is None:
        raise HTTPException(status_code=404, detail="Collection not found")
    return {"collection": col.model_dump(mode="json")}


@v1_router.patch("/collections/{collection_id}")
async def update_collection(
    collection_id: CollectionId,
    req: UpdateCollectionRequest,
    engine: EngineDep,
    principal: AdminPrincipalDep,
) -> dict[str, Any]:
    updates = req.model_dump(exclude_none=True)
    try:
        col = await engine.store.update_collection_settings(
            principal.tenant_id, collection_id, updates
        )
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await engine.cache.invalidate_collection(principal.tenant_id, collection_id)
    return {"collection": col.model_dump(mode="json")}


@v1_router.get("/collections/{collection_id}/generations")
async def list_generations(
    collection_id: CollectionId, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    gens = await engine.store.list_generations(principal.tenant_id, collection_id)
    return {"generations": [g.model_dump(mode="json") for g in gens]}


@v1_router.post("/collections/{collection_id}/rollback")
async def rollback_collection(
    collection_id: CollectionId,
    req: RollbackRequest,
    engine: EngineDep,
    principal: AdminPrincipalDep,
) -> dict[str, Any]:
    try:
        col = await engine.rollback(principal.tenant_id, collection_id, req.target_generation_id)
    except (CollectionNotFoundError, GenerationNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await engine.audit_logger.record(
        AuditEvent(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            action="rollback_generation",
            collection_id=collection_id,
            metadata={"active_generation_id": col.active_generation_id},
        )
    )
    return {"collection": col.model_dump(mode="json")}


# ---------- Documents ----------


@v1_router.post("/documents")
async def ingest_document(
    req: IngestDocumentRequest, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    doc_input = DocumentInput(
        document_id=req.document_id,
        tenant_id=principal.tenant_id,
        collection_id=req.collection_id,
        # Without an explicit source/document id each request is a new document; a shared
        # default would make unrelated inline ingests overwrite each other.
        source_uri=req.source_uri or f"api://inline/{principal.user_id}/{new_id('src')}",
        display_name=req.display_name,
        public_url=req.public_url,
        content=req.content,
        mime_type=req.mime_type,
        metadata=req.metadata,
        acl=_effective_acl(principal, req.acl),
    )
    res = await _guarded_ingest(engine, principal, doc_input)
    return _ingest_summary(res)


@v1_router.post("/documents/upload")
async def upload_document(
    engine: EngineDep,
    principal: PrincipalDep,
    file: Annotated[UploadFile, File()],
    collection_id: Annotated[CollectionId, Form()] = "default",
    visibility: Annotated[Literal["public", "private", "restricted"], Form()] = "restricted",
    allowed_roles: Annotated[str, Form(max_length=2048)] = "",
    allowed_users: Annotated[str, Form(max_length=8192)] = "",
) -> dict[str, Any]:
    limit = engine.config.ingestion.max_file_bytes
    buf = bytearray()
    while True:
        part = await file.read(_UPLOAD_CHUNK)
        if not part:
            break
        buf.extend(part)
        if len(buf) > limit:
            raise HTTPException(status_code=413, detail=f"Upload exceeds {limit} bytes")
    filename = (file.filename or "upload.bin").replace("\\", "/").split("/")[-1][:255] or "upload.bin"
    doc_input = DocumentInput(
        tenant_id=principal.tenant_id,
        collection_id=collection_id,
        source_uri=f"upload://{principal.user_id}/{filename}",
        display_name=filename,
        content=bytes(buf),
        mime_type=file.content_type,
        acl=_effective_acl(
            principal,
            ACL(
                visibility=visibility,
                allowed_roles=[r.strip() for r in allowed_roles.split(",") if r.strip()],
                allowed_users=[u.strip() for u in allowed_users.split(",") if u.strip()],
            ),
        ),
    )
    res = await _guarded_ingest(engine, principal, doc_input)
    return _ingest_summary(res)


@v1_router.get("/documents")
async def list_documents(
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[CollectionId, Query()] = "default",
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    visible: list[DocumentRecord] = []
    cursor = 0
    page = 500
    skipped = 0
    while len(visible) < limit:
        batch = await engine.store.list_documents(
            principal.tenant_id, collection_id, limit=page, offset=cursor
        )
        if not batch:
            break
        cursor += len(batch)
        for d in batch:
            if not (
                principal.is_admin
                or is_principal_authorized(principal, d.acl, tenant_id=principal.tenant_id)
            ):
                continue
            if skipped < offset:
                skipped += 1
                continue
            visible.append(d)
            if len(visible) >= limit:
                break
    return {"documents": [d.model_dump(mode="json") for d in visible]}


@v1_router.get("/documents/{document_id}")
async def get_document(
    document_id: str,
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[CollectionId, Query()] = "default",
) -> dict[str, Any]:
    doc = await engine.store.get_document(principal.tenant_id, collection_id, document_id)
    if doc is None or not (
        principal.is_admin
        or is_principal_authorized(principal, doc.acl, tenant_id=principal.tenant_id)
    ):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"document": doc.model_dump(mode="json")}


@v1_router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[CollectionId, Query()] = "default",
) -> dict[str, Any]:
    doc = await _load_document_for_write(engine, principal, collection_id, document_id)
    deleted = await engine.delete_document(
        document_id,
        tenant_id=principal.tenant_id,
        collection_id=collection_id,
        actor=principal.user_id,
        expected_owner=None if principal.is_admin else principal.user_id,
        expected_revision=doc.revision,
    )
    return {"deleted": deleted}


@v1_router.delete("/documents")
async def delete_documents_filtered(
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[CollectionId, Query()] = "default",
    source_uri: Annotated[str | None, Query(max_length=2048)] = None,
    owner_id: Annotated[str | None, Query(max_length=256)] = None,
) -> dict[str, Any]:
    if not source_uri and not owner_id:
        raise HTTPException(status_code=422, detail="Provide source_uri and/or owner_id")
    if source_uri and owner_id:
        raise HTTPException(status_code=422, detail="Choose one deletion selector")
    if source_uri and not principal.is_admin:
        raise HTTPException(status_code=403, detail="Deleting by source requires tenant admin")
    if owner_id and owner_id != principal.user_id and not principal.is_admin:
        raise HTTPException(status_code=403, detail="You may only delete your own documents")
    deleted = 0
    if source_uri:
        deleted += await engine.delete_by_source(
            source_uri, tenant_id=principal.tenant_id, collection_id=collection_id
        )
    if owner_id:
        deleted += await engine.store.delete_by_owner(principal.tenant_id, collection_id, owner_id)
        await engine.cache.invalidate_collection(principal.tenant_id, collection_id)
    await engine.audit_logger.record(
        AuditEvent(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            action="delete_documents",
            collection_id=collection_id,
            outcome=f"deleted_documents={deleted}",
            metadata={"source_uri": source_uri, "owner_id": owner_id},
        )
    )
    return {"deleted": deleted}


@v1_router.patch("/documents/{document_id}/acl")
async def update_document_acl(
    document_id: str,
    req: UpdateACLRequest,
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[CollectionId, Query()] = "default",
) -> dict[str, Any]:
    doc = await _load_document_for_write(engine, principal, collection_id, document_id)
    new_acl = req.acl
    if not principal.is_admin:
        # Ownership transfer is an admin action; owners can only change who else has access.
        new_acl = new_acl.model_copy(update={"owner_id": doc.acl.owner_id})
    ok = await engine.store.update_document_acl(
        principal.tenant_id, collection_id, document_id, new_acl.model_dump(),
        expected_owner=None if principal.is_admin else principal.user_id,
        expected_revision=doc.revision,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Document not found")
    await engine.cache.invalidate_collection(principal.tenant_id, collection_id)
    await engine.audit_logger.record(
        AuditEvent(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            action="update_document_acl",
            collection_id=collection_id,
            metadata={"document_id": document_id, "acl": new_acl.model_dump(mode="json")},
        )
    )
    return {"updated": True}


# ---------- Sources & Jobs ----------


@v1_router.post("/sources")
async def register_source(
    req: RegisterSourceRequest, engine: EngineDep, principal: AdminPrincipalDep
) -> dict[str, Any]:
    try:
        cfg = engine.enforce_source_policy(req.source_type, req.config)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    record = await engine.register_source(
        tenant_id=principal.tenant_id,
        source_id=req.source_id,
        source_type=req.source_type,
        collection_id=req.collection_id,
        config=cfg,
    )
    return {"source": record}


@v1_router.get("/sources")
async def list_sources(engine: EngineDep, principal: AdminPrincipalDep) -> dict[str, Any]:
    return {"sources": await engine.jobs.list_sources(principal.tenant_id)}


@v1_router.delete("/sources/{source_id}")
async def delete_source(
    source_id: str, engine: EngineDep, principal: AdminPrincipalDep
) -> dict[str, Any]:
    return {"deleted": await engine.delete_source(principal.tenant_id, source_id)}


async def _run_sync(engine: AnchorEngine, principal: Principal, source: dict[str, Any], retry: JobRecord | None = None) -> dict[str, Any]:
    try:
        job, summary = await engine.run_source_sync_job(
            tenant_id=principal.tenant_id, source=source, retry=retry, registered_only=True,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except _JobFailed as exc:
        cause = exc.cause
        code = 403 if isinstance(cause, AuthorizationError) else 422
        detail = str(cause) if isinstance(cause, AnchorError) else f"Source sync failed ({type(cause).__name__})"
        raise HTTPException(status_code=code, detail={"job_id": exc.job.job_id, "error": detail}) from cause
    return {"job_id": job.job_id, "status": job.status, **summary}


@v1_router.post("/sources/{source_id}/sync")
async def sync_source(
    source_id: str, engine: EngineDep, principal: AdminPrincipalDep
) -> dict[str, Any]:
    src = await engine.jobs.get_source(principal.tenant_id, source_id)
    if src is None:
        raise HTTPException(status_code=404, detail="Source not found")
    return await _run_sync(engine, principal, src)


def _public_job(job: JobRecord) -> dict[str, Any]:
    result = job.model_dump(mode="json")
    if result.get("error_message"):
        result["error_message"] = "Source synchronization failed"
    return result


@v1_router.get("/jobs")
async def list_jobs(
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[str | None, Query(max_length=128)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    jobs = await engine.jobs.list_jobs(principal.tenant_id, collection_id=collection_id, limit=limit)
    return {"jobs": [_public_job(j) for j in jobs]}


@v1_router.get("/jobs/{job_id}")
async def get_job(job_id: str, engine: EngineDep, principal: PrincipalDep) -> dict[str, Any]:
    job = await engine.jobs.get(job_id)
    if job is None or job.tenant_id != principal.tenant_id:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job": _public_job(job)}


@v1_router.post("/jobs/{job_id}/retry")
async def retry_job(job_id: str, engine: EngineDep, principal: AdminPrincipalDep) -> dict[str, Any]:
    existing = await engine.jobs.get(job_id)
    if existing is None or existing.tenant_id != principal.tenant_id:
        raise HTTPException(status_code=404, detail="Job not found")
    if existing.status not in {"failed", "pending", "dead_letter"}:
        raise HTTPException(status_code=409, detail=f"Job is {existing.status}; nothing to retry")
    if existing.job_type != "source_sync":
        raise HTTPException(status_code=422, detail=f"Unsupported job type {existing.job_type!r}")
    src = await engine.jobs.get_source(principal.tenant_id, str(existing.payload.get("source_id")))
    if src is None:
        raise HTTPException(status_code=404, detail="Source for this job no longer exists")
    if existing.status in {"failed", "dead_letter"}:
        await engine.jobs.retry_job(existing.job_id)
    result = await _run_sync(engine, principal, src, retry=existing)
    return {"retried_from": job_id, **result}


# ---------- Search, Answer (JSON & SSE), OpenAI-Compatible ----------


@v1_router.post("/search")
async def search(req: SearchRequest, engine: EngineDep, principal: PrincipalDep) -> SearchResponse:
    try:
        return await engine.search(
            req.query,
            principal=principal,
            collection_id=req.collection_id,
            top_k=req.top_k,
            metadata_filter=req.metadata_filter,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@v1_router.post("/answer")
async def answer(req: AnswerRequest, engine: EngineDep, principal: PrincipalDep) -> AnswerResponse:
    try:
        return await engine.answer(
            req.query,
            principal=principal,
            collection_id=req.collection_id,
            metadata_filter=req.metadata_filter,
            conversation_history=req.history_dicts(),
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # never-500 guarantee
        return _fallback_answer(exc)


@v1_router.post("/answer/stream", response_class=EventSourceResponse)
async def answer_stream(
    req: AnswerRequest, engine: EngineDep, principal: PrincipalDep
) -> AsyncIterable[ServerSentEvent]:
    try:
        stream = engine.stream_answer(
            req.query,
            principal=principal,
            collection_id=req.collection_id,
            metadata_filter=req.metadata_filter,
            conversation_history=req.history_dicts(),
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
        async with aclosing(stream):
            async for ev_name, payload in stream:
                yield ServerSentEvent(data=payload, event=ev_name)
    except Exception as exc:
        fallback = _fallback_answer(exc)
        yield ServerSentEvent(data={"message": fallback.degradation_reason}, event="error")
        yield ServerSentEvent(data=fallback.model_dump(mode="json"), event="done")


def _chat_query_and_history(req: OpenAIChatRequest) -> tuple[str, list[dict[str, str]] | None]:
    turns = [m for m in req.messages if m.role in {"user", "assistant"}]
    user_idx = max((i for i, m in enumerate(turns) if m.role == "user"), default=None)
    if user_idx is None:
        raise HTTPException(status_code=422, detail="messages must contain at least one user message")
    query = turns[user_idx].content.strip()
    if not query:
        raise HTTPException(status_code=422, detail="The last user message is empty")
    history = [{"role": m.role, "content": m.content} for m in turns[:user_idx]]
    return query[:8000], (history or None)


@v1_router.post("/chat/completions", response_model=None)
async def openai_chat_completions(
    req: OpenAIChatRequest, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any] | StreamingResponse:
    query, history = _chat_query_and_history(req)

    if req.stream:

        async def _oai_sse() -> AsyncIterable[str]:
            comp_id = new_id("chatcmpl")
            created = int(time.time())

            def _chunk(delta: dict[str, Any], finish: str | None, extra: dict[str, Any] | None = None) -> str:
                body: dict[str, Any] = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if extra:
                    body["anchor"] = extra
                return f"data: {json.dumps(body)}\n\n"

            yield _chunk({"role": "assistant"}, None)
            try:
                stream = engine.stream_answer(
                    query,
                    principal=principal,
                    collection_id=req.collection_id,
                    metadata_filter=req.metadata_filter,
                    conversation_history=history,
                    temperature=req.temperature,
                    max_tokens=req.max_tokens,
                )
                async with aclosing(stream):
                    async for ev_name, payload in stream:
                        if ev_name == "token":
                            yield _chunk({"content": payload.get("text", "")}, None)
                        elif ev_name == "done":
                            yield _chunk(
                                {},
                                "stop",
                                {
                                    "trace_id": payload.get("trace_id"),
                                    "lane": payload.get("lane"),
                                    "index_generation": payload.get("index_generation"),
                                    "citations": payload.get("citations", []),
                                    "degraded": payload.get("degraded", False),
                                    "verified": payload.get("verified", True),
                                },
                            )
            except Exception as exc:
                fallback = _fallback_answer(exc)
                yield _chunk({"content": fallback.answer}, "stop", {"degraded": True})
            yield "data: [DONE]\n\n"

        return StreamingResponse(_oai_sse(), media_type="text/event-stream")

    try:
        ans = await engine.answer(
            query,
            principal=principal,
            collection_id=req.collection_id,
            metadata_filter=req.metadata_filter,
            conversation_history=history,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        ans = _fallback_answer(exc)
    return {
        "id": new_id("chatcmpl"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": ans.answer},
                "finish_reason": "stop",
            }
        ],
        "usage": None,
        "anchor": {
            "trace_id": ans.trace_id,
            "lane": ans.lane,
            "index_generation": ans.index_generation,
            "collection_version": ans.collection_version,
            "citations": [c.model_dump(mode="json") for c in ans.citations],
            "degraded": ans.degraded,
            "verified": ans.verified,
            "cache_hit": ans.cache_hit,
        },
    }


# ---------- Evaluation & AutoTune ----------


async def _readable_chunks(
    engine: AnchorEngine, principal: Principal, collection_id: str, *, max_documents: int
) -> tuple[list[DocumentRecord], list[ChunkRecord]]:
    docs = await engine.store.list_documents(principal.tenant_id, collection_id, limit=max_documents)
    readable = [
        d
        for d in docs
        if principal.is_admin or is_principal_authorized(principal, d.acl, tenant_id=principal.tenant_id)
    ]
    chunks: list[ChunkRecord] = []
    for d in readable:
        chunks.extend(
            await engine.store.get_document_chunks(principal.tenant_id, collection_id, d.document_id)
        )
    return readable, chunks


@v1_router.post("/eval/runs")
async def run_evaluation(
    req: EvalRunRequest, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    try:
        items = [EvalItem.model_validate(x) for x in req.items]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid eval item: {exc}") from exc
    report = await evaluate_engine(
        engine=engine,
        items=items,
        collection_id=req.collection_id,
        tenant_id=principal.tenant_id,
        principal_override=None if principal.is_admin else principal,
    )
    dumped = report.model_dump(mode="json")
    engine.save_eval_run(principal.tenant_id, report.eval_run_id, dumped)
    return dumped


@v1_router.get("/eval/runs/{run_id}")
async def get_eval_run(run_id: str, engine: EngineDep, principal: PrincipalDep) -> dict[str, Any]:
    run = engine.get_eval_run(principal.tenant_id, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Eval run not found")
    return run


@v1_router.post("/eval/synthetic")
async def generate_synthetic_eval(
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[CollectionId, Query()] = "default",
    max_questions: Annotated[int, Query(ge=1, le=100)] = 10,
) -> dict[str, Any]:
    col = await engine.store.get_collection(principal.tenant_id, collection_id)
    if col is None:
        raise HTTPException(status_code=404, detail="Collection not found")
    docs, chunks = await _readable_chunks(engine, principal, collection_id, max_documents=100)
    sample = [c for c in chunks if not c.is_parent][:400]
    items = generate_synthetic_eval_items(sample, max_questions=max_questions)
    return {
        "document_count": len(docs),
        "cost_estimate": estimate_synthetic_cost(num_chunks=len(sample), use_llm=False),
        "items": [i.model_dump(mode="json") for i in items],
    }


@v1_router.post("/autotune")
async def trigger_autotune(
    req: AutoTuneRequest, engine: EngineDep, principal: AdminPrincipalDep
) -> dict[str, Any]:
    try:
        items = [EvalItem.model_validate(x) for x in req.items]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid eval item: {exc}") from exc
    doc_inputs: list[DocumentInput] = []
    parsed_documents: dict[str, ParsedDocument] = {}
    collection = await engine.store.get_collection(principal.tenant_id, req.collection_id)
    if collection is not None:
        collection = collection.model_copy(deep=True)
    for d in await engine.store.list_documents(
        principal.tenant_id, req.collection_id, limit=req.max_documents
    ):
        chunks = await engine.store.get_document_chunks(
            principal.tenant_id, req.collection_id, d.document_id, generation_id=d.generation_id
        )
        parents = [c for c in chunks if c.is_parent]
        body = parents or [c for c in chunks if not c.is_parent]
        segments: list[ParsedSegment] = []
        previous: ChunkRecord | None = None
        chunker = engine.config.ingestion.chunker
        max_overlap = min(chunker.overlap * 2, chunker.parent_size // 4) if parents else chunker.overlap
        for chunk in sorted(body, key=lambda c: c.position):
            is_table = bool(chunk.metadata.get("is_table"))
            overlap = 0
            same_segment = False
            if previous is not None:
                same_segment = (chunk.page, chunk.section_path, chunk.metadata) == (
                    previous.page, previous.section_path, previous.metadata,
                )
            if previous is not None and same_segment:
                cap = min(len(previous.text), len(chunk.text), max_overlap)
                overlap = next((n for n in range(cap, 0, -1) if previous.text.endswith(chunk.text[:n])), 0)
            if same_segment and (overlap or not is_table):
                segments[-1].text += chunk.text[overlap:] if overlap else "\n\n" + chunk.text
            else:
                segments.append(ParsedSegment(
                    text=chunk.text, page=chunk.page, section_path=chunk.section_path,
                    is_table=is_table, metadata=chunk.metadata,
                ))
            previous = chunk
        if segments:
            parsed_documents[d.document_id] = ParsedDocument(
                segments=segments, mime_type=d.mime_type, parser_tier_used="indexed",
            )
            doc_inputs.append(
                DocumentInput(
                    document_id=d.document_id,
                    tenant_id=d.tenant_id,
                    collection_id=d.collection_id,
                    source_uri=d.source_uri,
                    display_name=d.display_name,
                    public_url=d.public_url,
                    mime_type=d.mime_type,
                    metadata=d.metadata,
                    acl=d.acl,
                )
            )
    trial_config = engine.config.model_copy(deep=True)
    if collection != await engine.store.get_collection(principal.tenant_id, req.collection_id):
        raise HTTPException(status_code=409, detail="Collection changed while preparing AutoTune")
    if collection is not None:
        trial_config.security.allowed_provider_policies = [
            p for p in trial_config.security.allowed_provider_policies if p in collection.allowed_provider_policies
        ]
    tune = await run_autotune(
        base_config=trial_config,
        documents=doc_inputs,
        eval_items=items,
        collection_id=req.collection_id,
        tenant_id=principal.tenant_id,
        max_trials=req.max_trials,
        parsed_documents=parsed_documents,
    )
    return tune.model_dump(mode="json")


# ---------- Privileged Admin Endpoints (cross-tenant, X-Admin-Key) ----------


@admin_router.get("/traces")
async def admin_list_traces(
    engine: EngineDep,
    tenant_id: Annotated[str | None, Query(max_length=128)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    traces = engine.traces.list_traces(tenant_id=tenant_id, limit=limit)
    return {"traces": [t.model_dump(mode="json") for t in traces]}


@admin_router.get("/traces/{trace_id}")
async def admin_get_trace(trace_id: str, engine: EngineDep) -> dict[str, Any]:
    tr = engine.traces.get_trace(trace_id)
    if tr is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return {"trace": tr.model_dump(mode="json")}


@admin_router.get("/audit")
async def admin_query_audit(
    engine: EngineDep,
    tenant_id: Annotated[str | None, Query(max_length=128)] = None,
    collection_id: Annotated[str | None, Query(max_length=128)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> dict[str, Any]:
    events = await engine.audit_logger.query_events(
        tenant_id=tenant_id, collection_id=collection_id, limit=limit
    )
    return {"events": [e.model_dump(mode="json") for e in events]}


@admin_router.post("/cache/flush")
async def admin_flush_cache(engine: EngineDep) -> dict[str, Any]:
    flushed = await engine.cache.backend.flush_all()
    return {"flushed": flushed}


@admin_router.post("/index/reset")
async def admin_reset_index(
    engine: EngineDep,
    tenant_id: Annotated[str, Query(max_length=128)] = "default",
    collection_id: Annotated[CollectionId, Query()] = "default",
) -> dict[str, Any]:
    await engine.store.reset_collection(tenant_id, collection_id)
    await engine.cache.invalidate_collection(tenant_id, collection_id)
    return {"reset": True, "tenant_id": tenant_id, "collection_id": collection_id}


@admin_router.post("/generations/purge")
async def admin_purge_generations(
    engine: EngineDep,
    tenant_id: Annotated[str, Query(max_length=128)] = "default",
    collection_id: Annotated[CollectionId, Query()] = "default",
    keep_retired: Annotated[int, Query(ge=0, le=100)] = 1,
) -> dict[str, Any]:
    purged = await engine.purge_generations(tenant_id, collection_id, keep_retired=keep_retired)
    return {"purged": purged}


@admin_router.post("/erase")
async def admin_erase_subject(
    engine: EngineDep,
    owner_id: Annotated[str, Query(min_length=1, max_length=256)],
    tenant_id: Annotated[str, Query(max_length=128)] = "default",
    collection_id: Annotated[str | None, Query(max_length=128)] = None,
) -> dict[str, Any]:
    deleted = await engine.erase_owner_data(
        owner_id, tenant_id=tenant_id, collection_id=collection_id
    )
    return {"deleted_documents": deleted, "tenant_id": tenant_id, "owner_id": owner_id}
