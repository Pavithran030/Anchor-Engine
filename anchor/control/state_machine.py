"""Explicit CRAG control-loop state machine with confidence gate, batched grading, and SSE streaming."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

from anchor.cache.semantic import SemanticCache
from anchor.control.agentic import AgenticRunner
from anchor.control.grader import BatchedGrader
from anchor.control.rewriter import QueryRewriter
from anchor.core.config import PipelineConfig
from anchor.core.interfaces import AuditLogger, Store
from anchor.core.models import (
    AnswerResponse,
    AuditEvent,
    Citation,
    DataPolicy,
    Lane,
    Principal,
    QueryOutcomeFlags,
    ScoredChunk,
    SearchResponse,
    TraceStep,
    new_id,
)
from anchor.core.telemetry import TraceRecorder
from anchor.generate.cascade import CascadeResult, ProviderCascade, build_extractive_fallback
from anchor.generate.prompts import build_grounded_messages, build_no_retrieval_messages
from anchor.generate.verifier import ClaimCitationVerifier
from anchor.retrieve.context import ContextBuilder
from anchor.retrieve.hybrid import HybridRetriever
from anchor.retrieve.router import AdaptiveQueryRouter


def _trace_steps(traces: TraceRecorder, trace_id: str) -> list[TraceStep]:
    trace = traces.get_trace(trace_id)
    return list(trace.steps) if trace is not None else []


_FOLLOWUP_MARKERS = frozenset(
    {"it", "its", "that", "this", "these", "those", "they", "them", "their", "he", "she",
     "his", "her", "there", "same", "above", "previous", "more", "else", "also"}
)


def condense_followup_query(query: str, history: list[dict[str, str]] | None) -> str:
    """Make a follow-up question self-contained for retrieval (no LLM call).

    Short or anaphoric follow-ups ("what about its limits?") are expanded with the previous user
    turn so sparse and dense retrieval see the topic being discussed. The answer prompt still uses
    the user's original wording.
    """
    if not history:
        return query
    words = query.lower().replace("?", " ").split()
    if len(words) > 12 and not (_FOLLOWUP_MARKERS & set(words)):
        return query
    previous = next(
        (t.get("content", "") for t in reversed(history) if t.get("role") == "user"),
        "",
    ).strip()
    if not previous or previous.lower() == query.lower():
        return query
    return f"{previous[:400]} {query}"


@dataclass
class QueryState:
    """Mutable state carried explicitly through CRAG state machine transitions."""

    trace_id: str
    tenant_id: str
    collection_id: str
    query: str
    active_query: str
    principal: Principal
    lane: Lane = "simple"
    index_generation: str = ""
    collection_version: str = ""
    allowed_policies: list[DataPolicy] = field(default_factory=lambda: ["local", "trusted-cloud"])
    confidence_threshold: float = 0.60
    grader_failure_policy: str = "fail_open"
    candidates: list[ScoredChunk] = field(default_factory=list)
    relevant_chunks: list[ScoredChunk] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)
    rewrite_history: list[str] = field(default_factory=list)
    llm_calls: int = 0
    flags: QueryOutcomeFlags = field(default_factory=QueryOutcomeFlags)
    timings_ms: dict[str, float] = field(default_factory=dict)
    steps: list[TraceStep] = field(default_factory=list)


class CRAGController:
    """Deterministic, observable CRAG state machine orchestrating the full Anchor query plane."""

    def __init__(
        self,
        *,
        store: Store,
        retriever: HybridRetriever,
        router: AdaptiveQueryRouter,
        cache: SemanticCache,
        cascade: ProviderCascade,
        config: PipelineConfig,
        audit_logger: AuditLogger | None = None,
        traces: TraceRecorder | None = None,
        verifier: ClaimCitationVerifier | None = None,
        context_builder: ContextBuilder | None = None,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.router = router
        self.cache = cache
        self.cascade = cascade
        self.config = config
        self.audit_logger = audit_logger
        self.traces = traces or TraceRecorder()
        self.verifier = verifier or ClaimCitationVerifier(config.generation.verify)
        self.context_builder = context_builder or ContextBuilder(
            store=store,
            token_budget=config.retrieval.context_token_budget,
            expand_parents=config.ingestion.chunker.parent_child,
            shield_sources=config.security.shield_sources,
        )
        self.grader = BatchedGrader(cascade=cascade)
        self.rewriter = QueryRewriter(cascade=cascade)
        self.agentic = AgenticRunner(retriever=retriever)

    async def _record_audit(
        self,
        *,
        principal: Principal,
        collection_id: str,
        trace_id: str,
        action: str,
        lane: str,
        provider_used: str | None = None,
        chunk_ids: list[str] | None = None,
        outcome: str = "ok",
    ) -> None:
        if self.audit_logger is None:
            return
        await self.audit_logger.record(
            AuditEvent(
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                action=action,
                collection_id=collection_id,
                trace_id=trace_id,
                lane=lane,
                provider_used=provider_used,
                chunk_ids=chunk_ids or [],
                outcome=outcome,
            )
        )

    async def search(
        self,
        *,
        query: str,
        principal: Principal,
        collection_id: str = "default",
        top_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> SearchResponse:
        trace_id = new_id("tr")
        start = time.perf_counter()
        col = await self.store.get_collection(principal.tenant_id, collection_id)
        self.config.check_retrieval_egress(
            col.allowed_provider_policies if col else self.config.security.allowed_provider_policies, rerank=True
        )
        gen_id = col.active_generation_id if col else "none"
        ver = col.version_fingerprint if col else "empty"

        decision = self.router.route(query)
        self.traces.start_trace(
            trace_id,
            tenant_id=principal.tenant_id,
            collection_id=collection_id,
            query=query,
            lane=decision.lane,
            index_generation=gen_id,
        )
        lane_cfg = (
            self.config.retrieval.lanes.complex
            if decision.lane in ("complex", "agentic")
            else self.config.retrieval.lanes.simple
        )
        final_top_k = top_k or lane_cfg.top_k

        with self.traces.span(trace_id, "retrieve", {"lane": decision.lane}) as detail:
            results = await self.retriever.retrieve_and_rerank(
                tenant_id=principal.tenant_id,
                collection_id=collection_id,
                query=query,
                principal=principal,
                candidates_per_arm=lane_cfg.candidates,
                top_k=final_top_k,
                metadata_filter=metadata_filter,
                generation_id=gen_id,
                require_acl=(self.config.security.acl == "required"),
            )
            detail["hits"] = len(results)

        total_ms = round((time.perf_counter() - start) * 1000.0, 3)
        await self._record_audit(
            principal=principal,
            collection_id=collection_id,
            trace_id=trace_id,
            action="search",
            lane=decision.lane,
            chunk_ids=[r.chunk.chunk_id for r in results],
        )
        return SearchResponse(
            trace_id=trace_id,
            lane=decision.lane,
            index_generation=gen_id,
            collection_version=ver,
            query=query,
            results=results,
            timings_ms={"total_ms": total_ms},
        )

    async def _prepare_context(
        self,
        *,
        query: str,
        principal: Principal,
        collection_id: str,
        metadata_filter: dict[str, Any] | None,
        conversation_history: list[dict[str, str]] | None,
        use_cache: bool,
    ) -> tuple[QueryState, AnswerResponse | None, list[Citation], str]:
        trace_id = new_id("tr")
        is_multi_turn = bool(conversation_history and len(conversation_history) > 0)
        col = await self.store.get_collection(principal.tenant_id, collection_id)
        self.config.check_retrieval_egress(
            col.allowed_provider_policies if col else self.config.security.allowed_provider_policies, rerank=True
        )
        gen_id = col.active_generation_id if col else "none"
        ver = col.version_fingerprint if col else "empty"
        allowed_policies = [
            policy for policy in self.config.security.allowed_provider_policies
            if col is None or policy in col.allowed_provider_policies
        ]
        tau = self.config.resolved_confidence_threshold(
            col.calibrated_confidence_threshold if col else None
        )
        grader_policy = (
            col.grader_failure_policy
            if (col is not None and col.grader_failure_policy is not None)
            else self.config.retrieval.grader_failure
        )

        state = QueryState(
            trace_id=trace_id,
            tenant_id=principal.tenant_id,
            collection_id=collection_id,
            query=query,
            active_query=condense_followup_query(query, conversation_history),
            principal=principal,
            index_generation=gen_id,
            collection_version=ver,
            allowed_policies=allowed_policies,
            confidence_threshold=tau,
            grader_failure_policy=grader_policy,
            flags=QueryOutcomeFlags(multi_turn=is_multi_turn),
        )
        self.traces.start_trace(
            trace_id,
            tenant_id=principal.tenant_id,
            collection_id=collection_id,
            query=query,
            index_generation=gen_id,
        )

        # 1. Semantic cache gate (bypassed on multi-turn)
        q_embedding: list[float] | None = None
        if self.config.cache.semantic.enabled and use_cache and not is_multi_turn and col is not None:
            with self.traces.span(trace_id, "cache_gate") as detail:
                q_embedding = await self.retriever.embedder.embed_query(query)
                cached = await self.cache.get(
                    principal=principal,
                    collection_id=collection_id,
                    collection_version=ver,
                    index_generation=gen_id,
                    query=query,
                    query_embedding=q_embedding,
                )
                detail["hit"] = cached is not None
            if cached is not None:
                cached.trace_id = trace_id
                cached.llm_calls = 0
                cached.rewrite_history = []
                cached.timings_ms = {}
                trace = self.traces.get_trace(trace_id)
                cached.steps = trace.steps if trace else []
                await self._record_audit(
                    principal=principal,
                    collection_id=collection_id,
                    trace_id=trace_id,
                    action="answer",
                    lane="cache",
                    provider_used="cache",
                    chunk_ids=[c.chunk_id for c in cached.citations],
                )
                return state, cached, cached.citations, ""

        # 2. Adaptive query router
        with self.traces.span(trace_id, "route") as detail:
            decision = self.router.route(query)
            state.lane = decision.lane
            self.traces.update_trace_meta(trace_id, lane=decision.lane)
            detail.update({"lane": decision.lane, "reason": decision.reason})

        if decision.lane == "no_retrieval":
            return state, None, [], ""

        if col is None:
            state.flags.degraded = True
            degraded_resp = AnswerResponse(
                trace_id=trace_id,
                lane=state.lane,
                index_generation=gen_id,
                collection_version=ver,
                answer="Insufficient context: the requested collection has no indexed documents.",
                citations=[],
                degraded=True,
                degradation_reason="insufficient_context",
                flags=state.flags,
            )
            return state, degraded_resp, [], ""

        lane_cfg = (
            self.config.retrieval.lanes.complex
            if decision.lane in ("complex", "agentic")
            else self.config.retrieval.lanes.simple
        )
        max_rewrites = lane_cfg.max_rewrites
        require_acl = self.config.security.acl == "required"
        has_llm = bool(self.cascade._eligible_providers(allowed_policies))

        # 3-6. Retrieve -> Rerank -> Confidence Gate -> Batched Grade <-> Bounded Rewrite
        retries = 0
        while True:
            with self.traces.span(trace_id, "retrieve", {"attempt": retries, "query": state.active_query}) as detail:
                if decision.lane == "agentic" and retries == 0:
                    hits, ag_trace = await self.agentic.run(
                        tenant_id=principal.tenant_id,
                        collection_id=collection_id,
                        query=state.active_query,
                        principal=principal,
                        candidates_per_arm=lane_cfg.candidates,
                        top_k=lane_cfg.top_k,
                        metadata_filter=metadata_filter,
                        generation_id=gen_id,
                        require_acl=require_acl,
                    )
                    detail["agentic_subqueries"] = ag_trace.subqueries
                else:
                    hits = await self.retriever.retrieve_and_rerank(
                        tenant_id=principal.tenant_id,
                        collection_id=collection_id,
                        query=state.active_query,
                        principal=principal,
                        candidates_per_arm=lane_cfg.candidates,
                        top_k=lane_cfg.top_k,
                        metadata_filter=metadata_filter,
                        generation_id=gen_id,
                        require_acl=require_acl,
                        query_embedding=(q_embedding if retries == 0 else None),
                    )
                state.candidates = hits
                detail["hits"] = len(hits)

            top_score = max((h.calibrated_score or 0.0 for h in hits), default=0.0)

            with self.traces.span(trace_id, "confidence_gate", {"top_score": round(top_score, 4), "tau": tau}) as detail:
                bypass_grader = bool(hits) and (
                    lane_cfg.grading == "none"
                    or (not has_llm and state.grader_failure_policy == "fail_open")
                    or (lane_cfg.grading != "always" and top_score >= tau)
                )
                detail["bypassed"] = bypass_grader

            if bypass_grader:
                state.relevant_chunks = hits
                break

            if hits:
                with self.traces.span(trace_id, "batched_grade", {"candidates": len(hits)}) as detail:
                    grade_res = await self.grader.grade(
                        query=state.active_query,
                        candidates=hits,
                        failure_policy=state.grader_failure_policy,  # type: ignore[arg-type]
                        allowed_policies=allowed_policies,
                    )
                    state.llm_calls += grade_res.llm_calls
                    detail["kept"] = len(grade_res.relevant_chunks)
                    detail["fail_open"] = grade_res.fail_open_triggered
                if grade_res.fail_open_triggered:
                    state.flags.fail_open_low_confidence = True
                if grade_res.relevant_chunks:
                    state.relevant_chunks = grade_res.relevant_chunks
                    break

            if retries >= max_rewrites:
                state.flags.degraded = True
                degraded = AnswerResponse(
                    trace_id=trace_id,
                    lane=state.lane,
                    index_generation=gen_id,
                    collection_version=ver,
                    answer="Insufficient context found in the knowledge base to answer this reliably.",
                    citations=[],
                    degraded=True,
                    degradation_reason="insufficient_context",
                    llm_calls=state.llm_calls,
                    rewrite_history=state.rewrite_history,
                    steps=_trace_steps(self.traces, trace_id),
                    flags=state.flags,
                )
                await self._record_audit(
                    principal=principal,
                    collection_id=collection_id,
                    trace_id=trace_id,
                    action="answer",
                    lane=state.lane,
                    outcome="insufficient_context",
                )
                return state, degraded, [], ""

            with self.traces.span(trace_id, "rewrite_query", {"attempt": retries + 1}) as detail:
                rewritten, r_calls = await self.rewriter.rewrite(
                    original_query=query,
                    previous_queries=[state.active_query, *state.rewrite_history],
                    attempt=retries,
                    allowed_policies=allowed_policies,
                )
                state.llm_calls += r_calls
                state.rewrite_history.append(rewritten)
                state.active_query = rewritten
                detail["rewritten_query"] = rewritten
            retries += 1

        built = await self.context_builder.build(
            tenant_id=principal.tenant_id,
            collection_id=collection_id,
            principal=principal,
            scored_chunks=state.relevant_chunks,
            require_acl=require_acl,
        )
        state.evidence = built.evidence
        return state, None, built.citations, built.formatted_context

    def _finish_answer(self, response: AnswerResponse, started: float) -> AnswerResponse:
        latency = round((time.perf_counter() - started) * 1000, 3)
        response.timings_ms["total_ms"] = latency
        labels: dict[str, str] = {"lane": response.lane}
        self.traces.metrics.inc_counter("anchor_queries_total", labels)
        self.traces.metrics.observe_histogram("anchor_query_latency_ms", latency, labels)
        return response

    async def run(
        self,
        *,
        query: str,
        principal: Principal,
        collection_id: str = "default",
        metadata_filter: dict[str, Any] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AnswerResponse:
        t0 = time.perf_counter()
        state, short_circuit, citations, formatted_context = await self._prepare_context(
            query=query,
            principal=principal,
            collection_id=collection_id,
            metadata_filter=metadata_filter,
            conversation_history=conversation_history,
            use_cache=not metadata_filter and temperature == 0.0 and max_tokens == 1024,
        )
        if short_circuit is not None:
            return self._finish_answer(short_circuit, t0)

        if state.lane == "no_retrieval":
            messages = build_no_retrieval_messages(query)
            if self.cascade._eligible_providers(state.allowed_policies):
                gen_res = await self.cascade.generate_with_fallback(
                    messages=messages,
                    allowed_policies=state.allowed_policies,
                    citations=[],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                answer_text = gen_res.text
                provider_used = gen_res.provider_used
                state.llm_calls += gen_res.llm_calls
            else:
                answer_text = (
                    "Hello! I am Anchor, your grounded RAG assistant. "
                    "Ask me any question about your indexed collections."
                )
                provider_used = "local_rule"
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            trace_obj = self.traces.get_trace(state.trace_id)
            response = AnswerResponse(
                trace_id=state.trace_id,
                lane="no_retrieval",
                index_generation=state.index_generation,
                collection_version=state.collection_version,
                answer=answer_text,
                citations=[],
                provider_used=provider_used,
                llm_calls=state.llm_calls,
                timings_ms={"total_ms": total_ms},
                steps=trace_obj.steps if trace_obj else [],
                flags=state.flags,
            )

            return self._finish_answer(response, t0)

        messages = build_grounded_messages(
            query=query,
            formatted_context=formatted_context,
            conversation_history=conversation_history,
        )
        with self.traces.span(state.trace_id, "generate") as detail:
            gen_res = await self.cascade.generate_with_fallback(
                messages=messages,
                allowed_policies=state.allowed_policies,
                citations=citations,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            state.llm_calls += gen_res.llm_calls
            state.flags.provider_fallback = gen_res.provider_fallback
            state.flags.extractive_fallback = gen_res.extractive_fallback
            detail.update(
                {
                    "provider": gen_res.provider_used,
                    "extractive_fallback": gen_res.extractive_fallback,
                }
            )

        # Claim verification (verbatim extractive fallback is grounded by construction)
        with self.traces.span(state.trace_id, "verify") as detail:
            if gen_res.extractive_fallback or gen_res.provider_used == "none":
                ver_res = self.verifier.verify(
                    gen_res.text,
                    [], citations, evidence=state.evidence,
                )
                ver_res.abstained = False
                ver_res.final_answer = gen_res.text
            else:
                ver_res = self.verifier.verify(
                    gen_res.text,
                    [], citations, evidence=state.evidence,
                )
            if (
                not gen_res.extractive_fallback
                and gen_res.provider_used != "none"
                and not ver_res.verified
                and self.config.generation.verify.on_unsupported == "regenerate"
            ):
                strict_msgs = build_grounded_messages(
                    query=query,
                    formatted_context=formatted_context,
                    conversation_history=conversation_history,
                    strict_mode=True,
                )
                regen = await self.cascade.generate_with_fallback(
                    messages=strict_msgs,
                    allowed_policies=state.allowed_policies,
                    citations=citations,
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                state.llm_calls += regen.llm_calls
                gen_res = regen  # report the provider/fallback of the answer actually returned
                state.flags.extractive_fallback = regen.extractive_fallback
                ver_res = self.verifier.verify(
                    regen.text, [], citations, evidence=state.evidence
                )
                if regen.extractive_fallback or regen.provider_used == "none":
                    ver_res.abstained = False
                    ver_res.final_answer = regen.text
            detail.update({"verified": ver_res.verified, "abstained": ver_res.abstained})

        unavailable = gen_res.provider_used == "none"
        if ver_res.abstained or unavailable:
            state.flags.degraded = True

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        trace_obj = self.traces.get_trace(state.trace_id)
        response = AnswerResponse(
            trace_id=state.trace_id,
            lane=state.lane,
            index_generation=state.index_generation,
            collection_version=state.collection_version,
            answer=ver_res.final_answer,
            citations=citations,
            degraded=state.flags.degraded,
            degradation_reason="provider_unavailable" if unavailable else "verification_abstain" if ver_res.abstained else None,
            extractive_fallback=gen_res.extractive_fallback,
            cache_hit=False,
            provider_used=gen_res.provider_used,
            llm_calls=state.llm_calls,
            verified=ver_res.verified,
            verification_warnings=ver_res.warnings,
            rewrite_history=state.rewrite_history,
            timings_ms={"total_ms": total_ms},
            steps=trace_obj.steps if trace_obj else [],
            flags=state.flags,
        )

        if (
            not metadata_filter and temperature == 0.0 and max_tokens == 1024
            and state.flags.is_cacheable()
            and ver_res.verified
            and self.config.cache.semantic.enabled
        ):
            q_vec = await self.retriever.embedder.embed_query(query)
            await self.cache.put(
                principal=principal,
                collection_id=collection_id,
                collection_version=state.collection_version,
                index_generation=state.index_generation,
                query=query,
                query_embedding=q_vec,
                response=response,
            )

        await self._record_audit(
            principal=principal,
            collection_id=collection_id,
            trace_id=state.trace_id,
            action="answer",
            lane=state.lane,
            provider_used=gen_res.provider_used,
            chunk_ids=[c.chunk_id for c in citations],
            outcome="abstained" if ver_res.abstained else "ok",
        )
        return self._finish_answer(response, t0)

    async def stream(
        self,
        *,
        query: str,
        principal: Principal,
        collection_id: str = "default",
        metadata_filter: dict[str, Any] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
        """Yield SSE pipeline events: ('step', ...), ('token', ...), ('done', ...)."""
        t0 = time.perf_counter()
        state, short_circuit, citations, formatted_context = await self._prepare_context(
            query=query,
            principal=principal,
            collection_id=collection_id,
            metadata_filter=metadata_filter,
            conversation_history=conversation_history,
            use_cache=not metadata_filter and temperature == 0.0 and max_tokens == 1024,
        )
        trace_obj = self.traces.get_trace(state.trace_id)
        for step in (trace_obj.steps if trace_obj else []):
            yield "step", step.model_dump(mode="json")

        if short_circuit is not None:
            if short_circuit.answer:
                yield "token", {"text": short_circuit.answer}
            yield "done", self._finish_answer(short_circuit, t0).model_dump(mode="json")
            return

        if state.lane == "no_retrieval":
            if self.cascade._eligible_providers(state.allowed_policies):
                messages = build_no_retrieval_messages(query)
                stream = self.cascade.stream_with_fallback(
                    messages=messages,
                    allowed_policies=state.allowed_policies,
                    citations=[],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                async with aclosing(stream):
                    async for tok, final_res in stream:
                        if tok:
                            yield "token", {"text": tok}
                        if final_res is not None:
                            resp = AnswerResponse(
                                trace_id=state.trace_id,
                                lane="no_retrieval",
                                index_generation=state.index_generation,
                                collection_version=state.collection_version,
                                answer=final_res.text,
                                citations=[],
                                provider_used=final_res.provider_used,
                                llm_calls=final_res.llm_calls,
                                timings_ms={"total_ms": round((time.perf_counter() - t0) * 1000.0, 3)},
                            )
                            yield "done", self._finish_answer(resp, t0).model_dump(mode="json")
                return
            greeting = "Hello! I am Anchor, your grounded RAG assistant. Ask me any question about your indexed collections."
            yield "token", {"text": greeting}
            resp = AnswerResponse(
                trace_id=state.trace_id,
                lane="no_retrieval",
                index_generation=state.index_generation,
                collection_version=state.collection_version,
                answer=greeting,
                citations=[],
                provider_used="local_rule",
                timings_ms={"total_ms": round((time.perf_counter() - t0) * 1000.0, 3)},
            )
            yield "done", self._finish_answer(resp, t0).model_dump(mode="json")
            return

        messages = build_grounded_messages(
            query=query,
            formatted_context=formatted_context,
            conversation_history=conversation_history,
        )
        verify_cfg = self.config.generation.verify
        # Strict verification must never leak unverified text: buffer, verify, then emit.
        live_stream = verify_cfg.mode != "strict" or verify_cfg.on_unsupported == "warn"
        yield "step", {"node": "generate", "status": "started", "duration_ms": 0.0, "detail": {}}
        final_cascade = None
        stream = self.cascade.stream_with_fallback(
            messages=messages,
            allowed_policies=state.allowed_policies,
            citations=citations,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        async with aclosing(stream):
            async for tok, res in stream:
                if tok and live_stream:
                    yield "token", {"text": tok}
                if res is not None:
                    final_cascade = res

        if final_cascade is None:  # pragma: no cover - cascade always yields a final result
            final_cascade = CascadeResult(
                text=build_extractive_fallback(citations),
                provider_used="extractive_fallback",
                extractive_fallback=True,
            )
        state.llm_calls += final_cascade.llm_calls
        state.flags.provider_fallback = final_cascade.provider_fallback
        state.flags.extractive_fallback = final_cascade.extractive_fallback
        state.flags.truncated = final_cascade.truncated

        ver_res = self.verifier.verify(
            final_cascade.text,
            [], citations, evidence=state.evidence,
        )
        if final_cascade.extractive_fallback or final_cascade.provider_used == "none":
            ver_res.abstained = False
            ver_res.final_answer = final_cascade.text
        elif not ver_res.verified and verify_cfg.on_unsupported == "regenerate":
            # Same policy as run(): one strict regeneration before giving the answer back.
            yield "step", {"node": "regenerate", "status": "started", "duration_ms": 0.0, "detail": {}}
            regen = await self.cascade.generate_with_fallback(
                messages=build_grounded_messages(
                    query=query,
                    formatted_context=formatted_context,
                    conversation_history=conversation_history,
                    strict_mode=True,
                ),
                allowed_policies=state.allowed_policies,
                citations=citations,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            state.llm_calls += regen.llm_calls
            final_cascade = regen
            state.flags.extractive_fallback = regen.extractive_fallback
            ver_res = self.verifier.verify(
                regen.text, [], citations, evidence=state.evidence
            )
            if regen.extractive_fallback or regen.provider_used == "none":
                ver_res.abstained = False
                ver_res.final_answer = regen.text
        unavailable = final_cascade.provider_used == "none"
        if ver_res.abstained or unavailable:
            state.flags.degraded = True
        if not live_stream and ver_res.final_answer:
            yield "token", {"text": ver_res.final_answer}

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        trace_obj = self.traces.get_trace(state.trace_id)
        resp = AnswerResponse(
            trace_id=state.trace_id,
            lane=state.lane,
            index_generation=state.index_generation,
            collection_version=state.collection_version,
            answer=ver_res.final_answer,
            citations=citations,
            degraded=state.flags.degraded,
            degradation_reason="provider_unavailable" if unavailable else "verification_abstain" if ver_res.abstained else None,
            extractive_fallback=final_cascade.extractive_fallback,
            cache_hit=False,
            provider_used=final_cascade.provider_used,
            llm_calls=state.llm_calls,
            verified=ver_res.verified,
            verification_warnings=ver_res.warnings,
            rewrite_history=state.rewrite_history,
            timings_ms={"total_ms": total_ms},
            steps=trace_obj.steps if trace_obj else [],
            flags=state.flags,
        )
        if (
            not metadata_filter and temperature == 0.0 and max_tokens == 1024
            and state.flags.is_cacheable()
            and ver_res.verified
            and self.config.cache.semantic.enabled
        ):
            q_vec = await self.retriever.embedder.embed_query(query)
            await self.cache.put(
                principal=principal,
                collection_id=collection_id,
                collection_version=state.collection_version,
                index_generation=state.index_generation,
                query=query,
                query_embedding=q_vec,
                response=resp,
            )
        await self._record_audit(
            principal=principal,
            collection_id=collection_id,
            trace_id=state.trace_id,
            action="answer_stream",
            lane=state.lane,
            provider_used=final_cascade.provider_used,
            chunk_ids=[c.chunk_id for c in citations],
            outcome="abstained" if ver_res.abstained else "ok",
        )
        yield "done", self._finish_answer(resp, t0).model_dump(mode="json")
