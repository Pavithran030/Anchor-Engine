"""AutoTune v1: staged parameter search, confidence threshold τ calibration, and Pareto frontier."""

from __future__ import annotations

from typing import Any

import yaml
from pydantic import BaseModel, Field

from anchor.core.config import PipelineConfig
from anchor.core.models import DocumentInput, Principal
from anchor.eval.runner import EvalItem, evaluate_engine
from anchor.ingest.parsers import ParsedDocument
from anchor.sdk.engine import AnchorEngine


class AutoTuneCandidate(BaseModel):
    """Single evaluated pipeline configuration trial."""

    trial_id: int
    chunk_size: int
    chunk_overlap: int
    dense_weight: float
    sparse_weight: float
    simple_top_k: int
    calibrated_tau: float
    recall_at_20: float
    ndcg_at_10: float
    faithfulness: float
    router_acc: float
    quality_score: float
    mean_llm_calls: float
    p95_latency_ms: float


class AutoTuneReport(BaseModel):
    """AutoTune v1 result containing Pareto-optimal configurations and recommended YAML."""

    best_candidate: AutoTuneCandidate
    pareto_front: list[AutoTuneCandidate] = Field(default_factory=list)
    all_trials: list[AutoTuneCandidate] = Field(default_factory=list)
    recommended_yaml: str
    failure_examples: list[dict[str, Any]] = Field(default_factory=list)


def _is_dominated(cand: AutoTuneCandidate, others: list[AutoTuneCandidate]) -> bool:
    for other in others:
        if other.trial_id == cand.trial_id:
            continue
        better_or_eq_all = (
            other.quality_score >= cand.quality_score
            and other.mean_llm_calls <= cand.mean_llm_calls
            and other.p95_latency_ms <= cand.p95_latency_ms
        )
        strictly_better_one = (
            other.quality_score > cand.quality_score
            or other.mean_llm_calls < cand.mean_llm_calls
            or other.p95_latency_ms < cand.p95_latency_ms
        )
        if better_or_eq_all and strictly_better_one:
            return True
    return False


async def _calibrate_confidence_threshold(
    engine: AnchorEngine,
    items: list[EvalItem],
    collection_id: str,
    tenant_id: str,
) -> float:
    """Find calibrated τ separating relevant top hits from non-relevant/unanswerable queries."""
    pos_scores: list[float] = []
    neg_scores: list[float] = []

    for item in items:
        principal = Principal(tenant_id=tenant_id, user_id=item.user_id, roles=item.roles)
        res = await engine.search(
            item.question, principal=principal, collection_id=collection_id, top_k=5
        )
        if not res.results:
            continue
        top = res.results[0]
        score = top.calibrated_score or 0.0
        relevant = (
            top.chunk.document_id in item.relevant_doc_ids if item.relevant_doc_ids
            else top.chunk.chunk_id in item.relevant_chunk_ids
        )
        if not item.unanswerable and not (item.relevant_doc_ids or item.relevant_chunk_ids):
            continue
        if item.unanswerable or not relevant:
            neg_scores.append(score)
        else:
            pos_scores.append(score)

    if not pos_scores and not neg_scores:
        return engine.config.resolved_confidence_threshold()
    best_tau = 0.60
    best_acc = -1.0
    for candidate_tau in [0.25, 0.35, 0.45, 0.55, 0.60, 0.70, 0.80]:
        tp = sum(1 for s in pos_scores if s >= candidate_tau)
        tn = sum(1 for s in neg_scores if s < candidate_tau)
        total = max(1, len(pos_scores) + len(neg_scores))
        acc = (tp + tn) / total
        if acc > best_acc:
            best_acc = acc
            best_tau = candidate_tau
    return best_tau


async def run_autotune(
    *,
    base_config: PipelineConfig,
    documents: list[DocumentInput],
    eval_items: list[EvalItem],
    collection_id: str = "default",
    tenant_id: str = "default",
    max_trials: int = 6,
    parsed_documents: dict[str, ParsedDocument] | None = None,
) -> AutoTuneReport:
    """Run staged AutoTune v1 search and emit Pareto-optimal YAML recommendation."""
    search_grid: list[dict[str, Any]] = [
        {"chunk_size": 500, "chunk_overlap": 80, "dense_weight": 1.0, "sparse_weight": 1.0, "simple_top_k": 3},
        {"chunk_size": 800, "chunk_overlap": 100, "dense_weight": 1.0, "sparse_weight": 1.0, "simple_top_k": 3},
        {"chunk_size": 800, "chunk_overlap": 120, "dense_weight": 1.3, "sparse_weight": 0.8, "simple_top_k": 4},
        {"chunk_size": 1000, "chunk_overlap": 150, "dense_weight": 0.8, "sparse_weight": 1.3, "simple_top_k": 3},
        {"chunk_size": 600, "chunk_overlap": 100, "dense_weight": 1.2, "sparse_weight": 1.2, "simple_top_k": 5},
        {"chunk_size": 1200, "chunk_overlap": 150, "dense_weight": 1.0, "sparse_weight": 1.0, "simple_top_k": 4},
    ][:max_trials]

    all_trials: list[AutoTuneCandidate] = []
    trial_failures: dict[int, list[dict[str, Any]]] = {}

    for idx, params in enumerate(search_grid, start=1):
        trial_cfg = base_config.model_copy(deep=True)
        trial_cfg.store.backend = "memory"
        trial_cfg.cache.backend = "memory"
        trial_cfg.cache.semantic.enabled = False
        trial_cfg.ingestion.chunker.size = params["chunk_size"]
        trial_cfg.ingestion.chunker.overlap = params["chunk_overlap"]
        trial_cfg.retrieval.fusion.dense_weight = params["dense_weight"]
        trial_cfg.retrieval.fusion.sparse_weight = params["sparse_weight"]
        trial_cfg.retrieval.lanes.simple.top_k = params["simple_top_k"]

        engine = AnchorEngine(config=trial_cfg)
        await engine.initialize(warmup=False)
        try:
            for doc in documents:
                d_copy = doc.model_copy(
                    update={"tenant_id": tenant_id, "collection_id": collection_id}
                )
                extracted = parsed_documents.get(doc.document_id) if parsed_documents and doc.document_id else None
                if extracted is None:
                    await engine.ingest(d_copy)
                else:
                    await engine.ingestion.ingest_document(d_copy, parsed_document=extracted)

            tau = await _calibrate_confidence_threshold(engine, eval_items, collection_id, tenant_id)
            trial_cfg.retrieval.confidence_threshold = tau
            report = await evaluate_engine(
                engine=engine, items=eval_items, collection_id=collection_id, tenant_id=tenant_id
            )
            quality = round(
                0.40 * report.recall_at_20 + 0.35 * report.ndcg_at_10 + 0.25 * report.faithfulness,
                4,
            )
            all_trials.append(
                AutoTuneCandidate(
                    trial_id=idx,
                    chunk_size=params["chunk_size"],
                    chunk_overlap=params["chunk_overlap"],
                    dense_weight=params["dense_weight"],
                    sparse_weight=params["sparse_weight"],
                    simple_top_k=params["simple_top_k"],
                    calibrated_tau=tau,
                    recall_at_20=report.recall_at_20,
                    ndcg_at_10=report.ndcg_at_10,
                    faithfulness=report.faithfulness,
                    router_acc=report.router_acc,
                    quality_score=quality,
                    mean_llm_calls=report.mean_llm_calls,
                    p95_latency_ms=report.p95_latency_ms,
                )
            )
            trial_failures[idx] = report.failures
        finally:
            await engine.close()

    pareto = [c for c in all_trials if not _is_dominated(c, all_trials)]
    best = max(
        pareto or all_trials,
        key=lambda c: (c.quality_score, -c.mean_llm_calls, -c.p95_latency_ms),
    )

    return AutoTuneReport(
        best_candidate=best,
        pareto_front=pareto,
        all_trials=all_trials,
        recommended_yaml=yaml.safe_dump({
            "collection": collection_id,
            "ingestion": {"chunker": {"size": best.chunk_size, "overlap": best.chunk_overlap}},
            "retrieval": {
                "fusion": {"dense_weight": best.dense_weight, "sparse_weight": best.sparse_weight},
                "lanes": {"simple": {"top_k": best.simple_top_k}},
                "confidence_threshold": best.calibrated_tau,
            },
        }, sort_keys=False),
        failure_examples=trial_failures.get(best.trial_id, []),
    )
