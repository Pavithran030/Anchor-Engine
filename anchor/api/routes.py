"""FastAPI routers for collections, documents, sources, search, answer/SSE, OpenAI-compat, eval, jobs, admin."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

from anchor.api.deps import EngineDep, PrincipalDep, require_admin
from anchor.api.schemas import (
    AnswerRequest,
    AutoTuneRequest,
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
from anchor.core.errors import CollectionNotFoundError, GenerationNotFoundError, IngestionError
from anchor.core.models import (
    ACL,
    AnswerResponse,
    AuditEvent,
    DocumentInput,
    SearchResponse,
    new_id,
)
from anchor.eval.autotune import run_autotune
from anchor.eval.runner import EvalItem, evaluate_engine
from anchor.eval.synthetic import estimate_synthetic_cost, generate_synthetic_eval_items

health_router = APIRouter(tags=["health"])
v1_router = APIRouter(prefix="/v1", tags=["v1"])
admin_router = APIRouter(
    prefix="/v1/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)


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
    return {"ready": True, "embedder": engine.embedder.model_name, "reranker": engine.reranker.model_name}


@health_router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics(engine: EngineDep) -> str:
    return engine.metrics.render_prometheus()


@v1_router.get("/metrics")
async def json_metrics(engine: EngineDep, principal: PrincipalDep) -> dict[str, Any]:
    return {
        "metrics": engine.metrics.summary(),
        "cache": await engine.cache.stats(),
        "jobs": await engine.jobs.queue_depth(),
    }


# ---------- Collections & Generations ----------


@v1_router.post("/collections")
async def create_collection(
    req: CreateCollectionRequest, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    col = await engine.store.ensure_collection(principal.tenant_id, req.collection_id)
    updates: dict[str, Any] = {}
    if req.calibrated_confidence_threshold is not None:
        updates["calibrated_confidence_threshold"] = req.calibrated_confidence_threshold
    if req.grader_failure_policy is not None:
        updates["grader_failure_policy"] = req.grader_failure_policy
    if req.allowed_provider_policies is not None:
        updates["allowed_provider_policies"] = req.allowed_provider_policies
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
    collection_id: str, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    col = await engine.store.get_collection(principal.tenant_id, collection_id)
    if col is None:
        raise HTTPException(status_code=404, detail="Collection not found")
    return {"collection": col.model_dump(mode="json")}


@v1_router.patch("/collections/{collection_id}")
async def update_collection(
    collection_id: str,
    req: UpdateCollectionRequest,
    engine: EngineDep,
    principal: PrincipalDep,
) -> dict[str, Any]:
    updates = req.model_dump(exclude_none=True)
    try:
        col = await engine.store.update_collection_settings(
            principal.tenant_id, collection_id, updates
        )
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"collection": col.model_dump(mode="json")}


@v1_router.get("/collections/{collection_id}/generations")
async def list_generations(
    collection_id: str, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    gens = await engine.store.list_generations(principal.tenant_id, collection_id)
    return {"generations": [g.model_dump(mode="json") for g in gens]}


@v1_router.post("/collections/{collection_id}/rollback")
async def rollback_collection(
    collection_id: str,
    req: RollbackRequest,
    engine: EngineDep,
    principal: PrincipalDep,
) -> dict[str, Any]:
    try:
        col = await engine.rollback(
            principal.tenant_id, collection_id, req.target_generation_id
        )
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
        source_uri=req.source_uri,
        display_name=req.display_name,
        public_url=req.public_url,
        content=req.content,
        mime_type=req.mime_type,
        metadata=req.metadata,
        acl=req.acl,
    )
    try:
        res = await engine.ingest(doc_input)
    except IngestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await engine.cache.invalidate_collection(principal.tenant_id, req.collection_id)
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


@v1_router.post("/documents/upload")
async def upload_document(
    engine: EngineDep,
    principal: PrincipalDep,
    file: Annotated[UploadFile, File()],
    collection_id: Annotated[str, Form()] = "default",
    visibility: Annotated[str, Form()] = "restricted",
    allowed_roles: Annotated[str, Form()] = "",
) -> dict[str, Any]:
    raw_bytes = await file.read()
    roles = [r.strip() for r in allowed_roles.split(",") if r.strip()]
    doc_input = DocumentInput(
        tenant_id=principal.tenant_id,
        collection_id=collection_id,
        source_uri=f"upload://{file.filename or 'file.bin'}",
        display_name=file.filename or "Uploaded Document",
        content=raw_bytes,
        mime_type=file.content_type,
        acl=ACL(visibility=visibility, owner_id=principal.user_id, allowed_roles=roles),  # type: ignore[arg-type]
    )
    try:
        res = await engine.ingest(doc_input)
    except IngestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await engine.cache.invalidate_collection(principal.tenant_id, collection_id)
    return {
        "document_id": res.document_id,
        "collection_id": res.collection_id,
        "generation_id": res.generation_id,
        "chunks_written": res.chunks_written,
        "parser_tier_used": res.parser_tier_used,
    }


@v1_router.get("/documents")
async def list_documents(
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[str, Query()] = "default",
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    docs = await engine.store.list_documents(
        principal.tenant_id, collection_id, limit=limit, offset=offset
    )
    return {"documents": [d.model_dump(mode="json") for d in docs]}


@v1_router.get("/documents/{document_id}")
async def get_document(
    document_id: str,
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[str, Query()] = "default",
) -> dict[str, Any]:
    doc = await engine.store.get_document(principal.tenant_id, collection_id, document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"document": doc.model_dump(mode="json")}


@v1_router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[str, Query()] = "default",
) -> dict[str, Any]:
    deleted = await engine.store.delete_document(principal.tenant_id, collection_id, document_id)
    if deleted:
        await engine.cache.invalidate_collection(principal.tenant_id, collection_id)
    return {"deleted": deleted}


@v1_router.delete("/documents")
async def delete_documents_filtered(
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[str, Query()] = "default",
    source_uri: Annotated[str | None, Query()] = None,
    owner_id: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    deleted = 0
    if source_uri:
        deleted += await engine.store.delete_by_source(principal.tenant_id, collection_id, source_uri)
    if owner_id:
        deleted += await engine.store.delete_by_owner(principal.tenant_id, collection_id, owner_id)
    if deleted:
        await engine.cache.invalidate_collection(principal.tenant_id, collection_id)
    return {"deleted": deleted}


@v1_router.patch("/documents/{document_id}/acl")
async def update_document_acl(
    document_id: str,
    req: UpdateACLRequest,
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[str, Query()] = "default",
) -> dict[str, Any]:
    ok = await engine.store.update_document_acl(
        principal.tenant_id, collection_id, document_id, req.acl.model_dump()
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Document not found")
    await engine.cache.invalidate_collection(principal.tenant_id, collection_id)
    return {"updated": True}


# ---------- Sources & Jobs ----------


@v1_router.post("/sources")
async def register_source(
    req: RegisterSourceRequest, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    key = f"{principal.tenant_id}:{req.source_id}"
    record = {
        "source_id": req.source_id,
        "tenant_id": principal.tenant_id,
        "source_type": req.source_type,
        "collection_id": req.collection_id,
        "config": req.config,
    }
    engine.sources_registry[key] = record
    return {"source": record}


@v1_router.get("/sources")
async def list_sources(engine: EngineDep, principal: PrincipalDep) -> dict[str, Any]:
    items = [s for s in engine.sources_registry.values() if s["tenant_id"] == principal.tenant_id]
    return {"sources": items}


@v1_router.post("/sources/{source_id}/sync")
async def sync_source(
    source_id: str, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    key = f"{principal.tenant_id}:{source_id}"
    src = engine.sources_registry.get(key)
    if src is None:
        raise HTTPException(status_code=404, detail="Source not found")
    cfg = {
        **src["config"],
        "tenant_id": principal.tenant_id,
        "collection_id": src["collection_id"],
    }
    job = await engine.jobs.enqueue(
        tenant_id=principal.tenant_id,
        collection_id=src["collection_id"],
        job_type="source_sync",
        idempotency_key=f"sync:{source_id}:{int(time.time())}",
        payload={"source_id": source_id},
    )
    await engine.jobs.claim_next()
    try:
        results = await engine.sync_source(source_type=src["source_type"], connector_config=cfg)
        summary = {
            "documents_synced": len(results),
            "chunks_written": sum(r.chunks_written for r in results),
        }
        await engine.jobs.mark_completed(job.job_id, summary)
        await engine.cache.invalidate_collection(principal.tenant_id, src["collection_id"])
        return {"job_id": job.job_id, **summary}
    except Exception as exc:
        await engine.jobs.mark_failed(job.job_id, str(exc))
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@v1_router.get("/jobs")
async def list_jobs(
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    jobs = await engine.jobs.list_jobs(principal.tenant_id, collection_id=collection_id, limit=limit)
    return {"jobs": [j.model_dump(mode="json") for j in jobs]}


@v1_router.get("/jobs/{job_id}")
async def get_job(job_id: str, engine: EngineDep, principal: PrincipalDep) -> dict[str, Any]:
    job = await engine.jobs.get(job_id)
    if job is None or job.tenant_id != principal.tenant_id:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job": job.model_dump(mode="json")}


@v1_router.post("/jobs/{job_id}/retry")
async def retry_job(job_id: str, engine: EngineDep, principal: PrincipalDep) -> dict[str, Any]:
    existing = await engine.jobs.get(job_id)
    if existing is None or existing.tenant_id != principal.tenant_id:
        raise HTTPException(status_code=404, detail="Job not found")
    retried = await engine.jobs.retry_job(job_id)
    return {"job": retried.model_dump(mode="json") if retried else None}


# ---------- Search, Answer (JSON & SSE), OpenAI-Compatible ----------


@v1_router.post("/search")
async def search(
    req: SearchRequest, engine: EngineDep, principal: PrincipalDep
) -> SearchResponse:
    return await engine.search(
        req.query,
        principal=principal,
        collection_id=req.collection_id,
        top_k=req.top_k,
        metadata_filter=req.metadata_filter,
    )


@v1_router.post("/answer")
async def answer(
    req: AnswerRequest, engine: EngineDep, principal: PrincipalDep
) -> AnswerResponse:
    # Never-500 guarantee on answer endpoint: catch unexpected internal faults gracefully
    try:
        return await engine.answer(
            req.query,
            principal=principal,
            collection_id=req.collection_id,
            metadata_filter=req.metadata_filter,
            conversation_history=req.conversation_history,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
    except Exception as exc:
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


@v1_router.post("/answer/stream", response_class=EventSourceResponse)
async def answer_stream(
    req: AnswerRequest, engine: EngineDep, principal: PrincipalDep
) -> AsyncIterable[ServerSentEvent]:
    async for ev_name, payload in engine.stream_answer(
        req.query,
        principal=principal,
        collection_id=req.collection_id,
        metadata_filter=req.metadata_filter,
        conversation_history=req.conversation_history,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    ):
        yield ServerSentEvent(data=payload, event=ev_name)


@v1_router.post("/chat/completions", response_model=None)
async def openai_chat_completions(
    req: OpenAIChatRequest, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any] | StreamingResponse:
    user_msgs = [m for m in req.messages if m.role == "user"]
    query = user_msgs[-1].content if user_msgs else req.messages[-1].content
    history = (
        [{"role": m.role, "content": m.content} for m in req.messages[:-1]]
        if len(req.messages) > 1
        else None
    )

    if req.stream:
        async def _oai_sse() -> AsyncIterable[str]:
            comp_id = new_id("chatcmpl")
            created = int(time.time())
            async for ev_name, payload in engine.stream_answer(
                query,
                principal=principal,
                collection_id=req.collection_id,
                metadata_filter=req.metadata_filter,
                conversation_history=history,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            ):
                if ev_name == "token":
                    chunk = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [
                            {"index": 0, "delta": {"content": payload.get("text", "")}, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                elif ev_name == "done":
                    end_chunk = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "anchor": {
                            "trace_id": payload.get("trace_id"),
                            "lane": payload.get("lane"),
                            "index_generation": payload.get("index_generation"),
                            "citations": payload.get("citations", []),
                        },
                    }
                    yield f"data: {json.dumps(end_chunk)}\n\n"
                    yield "data: [DONE]\n\n"

        return StreamingResponse(_oai_sse(), media_type="text/event-stream")

    ans = await engine.answer(
        query,
        principal=principal,
        collection_id=req.collection_id,
        metadata_filter=req.metadata_filter,
        conversation_history=history,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    )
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
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "anchor": {
            "trace_id": ans.trace_id,
            "lane": ans.lane,
            "index_generation": ans.index_generation,
            "collection_version": ans.collection_version,
            "citations": [c.model_dump(mode="json") for c in ans.citations],
            "degraded": ans.degraded,
            "cache_hit": ans.cache_hit,
        },
    }


# ---------- Evaluation & AutoTune ----------


@v1_router.post("/eval/runs")
async def run_evaluation(
    req: EvalRunRequest, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    items = [EvalItem.model_validate(x) for x in req.items]
    report = await evaluate_engine(
        engine=engine,
        items=items,
        collection_id=req.collection_id,
        tenant_id=principal.tenant_id,
    )
    dumped = report.model_dump(mode="json")
    engine.eval_runs[report.eval_run_id] = dumped
    return dumped


@v1_router.get("/eval/runs/{run_id}")
async def get_eval_run(run_id: str, engine: EngineDep, principal: PrincipalDep) -> dict[str, Any]:
    run = engine.eval_runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Eval run not found")
    return run


@v1_router.post("/eval/synthetic")
async def generate_synthetic_eval(
    engine: EngineDep,
    principal: PrincipalDep,
    collection_id: Annotated[str, Query()] = "default",
    max_questions: Annotated[int, Query(ge=1, le=100)] = 10,
) -> dict[str, Any]:
    col = await engine.store.get_collection(principal.tenant_id, collection_id)
    if col is None:
        raise HTTPException(status_code=404, detail="Collection not found")
    docs = await engine.store.list_documents(principal.tenant_id, collection_id, limit=50)
    # Search across existing chunks to build sample set respecting principal ACL
    sample_hits = await engine.search(
        "architecture policy guide", principal=principal, collection_id=collection_id, top_k=20
    )
    chunks = [h.chunk for h in sample_hits.results]
    cost_est = estimate_synthetic_cost(num_chunks=len(chunks), use_llm=False)
    items = generate_synthetic_eval_items(chunks, max_questions=max_questions)
    return {
        "document_count": len(docs),
        "cost_estimate": cost_est,
        "items": [i.model_dump(mode="json") for i in items],
    }


@v1_router.post("/autotune")
async def trigger_autotune(
    req: AutoTuneRequest, engine: EngineDep, principal: PrincipalDep
) -> dict[str, Any]:
    items = [EvalItem.model_validate(x) for x in req.items]
    docs_records = await engine.store.list_documents(principal.tenant_id, req.collection_id, limit=100)
    doc_inputs: list[DocumentInput] = []
    for d in docs_records:
        hits = await engine.store.search_sparse(
            tenant_id=principal.tenant_id,
            collection_id=req.collection_id,
            query=d.display_name,
            principal=principal,
            top_k=20,
        )
        text = "\n\n".join(h.chunk.text for h in hits if h.chunk.document_id == d.document_id)
        if text:
            doc_inputs.append(
                DocumentInput(
                    document_id=d.document_id,
                    tenant_id=d.tenant_id,
                    collection_id=d.collection_id,
                    source_uri=d.source_uri,
                    display_name=d.display_name,
                    content=text,
                    acl=d.acl,
                )
            )
    tune = await run_autotune(
        base_config=engine.config,
        documents=doc_inputs,
        eval_items=items,
        collection_id=req.collection_id,
        tenant_id=principal.tenant_id,
        max_trials=req.max_trials,
    )
    return tune.model_dump(mode="json")


# ---------- Privileged Admin Endpoints ----------


@admin_router.get("/traces")
async def admin_list_traces(
    engine: EngineDep,
    tenant_id: Annotated[str | None, Query()] = None,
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
    tenant_id: Annotated[str | None, Query()] = None,
    collection_id: Annotated[str | None, Query()] = None,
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
    tenant_id: Annotated[str, Query()] = "default",
    collection_id: Annotated[str, Query()] = "default",
) -> dict[str, Any]:
    await engine.store.reset_collection(tenant_id, collection_id)
    await engine.cache.invalidate_collection(tenant_id, collection_id)
    return {"reset": True, "tenant_id": tenant_id, "collection_id": collection_id}
