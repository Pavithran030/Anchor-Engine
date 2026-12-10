"""Lane-aware evaluation runner and CI threshold gate."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from anchor.core.models import Principal, new_id
from anchor.eval.metrics import (
    citation_precision_recall,
    estimate_faithfulness_and_relevancy,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

if TYPE_CHECKING:
    from anchor.sdk.engine import AnchorEngine


class EvalItem(BaseModel):
    """Single golden/synthetic/adversarial evaluation sample."""

    id: str = ""
    question: str
    expected_answer: str = ""
    relevant_doc_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    expected_lane: str | None = None
    unanswerable: bool = False
    category: str = "general"
    user_id: str = "eval-user"
    roles: list[str] = Field(default_factory=list)


class LaneEvalMetrics(BaseModel):
    count: int = 0
    recall_at_20: float = 0.0
    ndcg_at_10: float = 0.0
    mrr: float = 0.0
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    mean_llm_calls: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0


class EvalReport(BaseModel):
    """Complete evaluation report with overall metrics, per-lane breakdown, and failure samples."""

    eval_run_id: str = Field(default_factory=lambda: new_id("eval"))
    collection_id: str = "default"
    metric_samples: dict[str, int] = Field(default_factory=dict)
    total_queries: int = 0
    estimation_method: str = "lexical_grounding_estimate"
    recall_at_20: float = 0.0
    precision_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    mrr: float = 0.0
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    router_acc: float = 1.0
    abstention_acc: float = 1.0
    mean_llm_calls: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    by_lane: dict[str, LaneEvalMetrics] = Field(default_factory=dict)
    failures: list[dict[str, Any]] = Field(default_factory=list)


def load_eval_dataset(path: str | Path) -> list[EvalItem]:
    """Load evaluation items from JSONL or JSON array file."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if p.suffix.lower() == ".jsonl":
        return [EvalItem.model_validate(json.loads(line)) for line in raw.splitlines() if line.strip()]
    data = json.loads(raw)
    return [EvalItem.model_validate(obj) for obj in data]


async def evaluate_engine(
    *,
    engine: AnchorEngine,
    items: list[EvalItem],
    collection_id: str = "default",
    tenant_id: str = "default",
    principal_override: Principal | None = None,
) -> EvalReport:
    """Evaluate AnchorEngine on a dataset and produce lane-aware quality, cost, and latency metrics."""
    if not items:
        return EvalReport(collection_id=collection_id)

    recalls: list[float] = []
    precisions: list[float] = []
    ndcgs: list[float] = []
    mrrs: list[float] = []
    faiths: list[float] = []
    relevancies: list[float] = []
    cit_precs: list[float] = []
    cit_recs: list[float] = []
    llm_calls_list: list[int] = []
    latencies: list[float] = []
    router_matches: list[bool] = []
    abstention_matches: list[bool] = []
    failures: list[dict[str, Any]] = []

    lane_buckets: dict[str, list[dict[str, float]]] = defaultdict(list)

    for item in items:
        # Untrusted callers (the HTTP API) pin every item to their own identity so eval items can
        # never impersonate another user or role.
        principal = principal_override or Principal(
            tenant_id=tenant_id, user_id=item.user_id, roles=item.roles
        )
        search_res = await engine.search(
            item.question, principal=principal, collection_id=collection_id, top_k=20
        )
        ans_res = await engine.answer(
            item.question, principal=principal, collection_id=collection_id
        )

        # Several chunks can come from one document: rank documents, not chunks.
        retrieved_docs = list(dict.fromkeys(r.chunk.document_id for r in search_res.results))
        rel_docs = set(item.relevant_doc_ids)

        chunk_labels = bool(item.relevant_chunk_ids and not rel_docs)
        if chunk_labels:
            retrieved_docs = [r.chunk.chunk_id for r in search_res.results]
            rel_docs = set(item.relevant_chunk_ids)

        if not item.unanswerable and rel_docs:
            r20 = recall_at_k(rel_docs, retrieved_docs, 20)
            p5 = precision_at_k(rel_docs, retrieved_docs, 5)
            n10 = ndcg_at_k(rel_docs, retrieved_docs, 10)
            rr = reciprocal_rank(rel_docs, retrieved_docs)
            recalls.append(r20)
            precisions.append(p5)
            ndcgs.append(n10)
            mrrs.append(rr)
        else:
            r20, p5, n10, rr = 1.0, 1.0, 1.0, 1.0

        cited_docs = {c.chunk_id if chunk_labels else c.document_id for c in ans_res.citations}
        c_prec, c_rec = citation_precision_recall(rel_docs, cited_docs)
        if rel_docs:
            cit_precs.append(c_prec)
            cit_recs.append(c_rec)

        contexts = [c.excerpt for c in ans_res.citations]
        est = estimate_faithfulness_and_relevancy(
            question=item.question,
            answer=ans_res.answer,
            contexts=contexts,
            expected_answer=item.expected_answer or None,
        )
        if item.unanswerable:
            faith = 1.0 if ans_res.degraded else est["faithfulness_est"]
            rel_score = 1.0 if ans_res.degraded else est["answer_relevancy_est"]
            faiths.append(faith)
            relevancies.append(rel_score)
        elif ans_res.lane == "no_retrieval" and not rel_docs:
            faith = 1.0
            rel_score = 1.0 if ans_res.answer.strip() else 0.0
        else:
            faith = est["faithfulness_est"]
            rel_score = est["answer_relevancy_est"]
            faiths.append(faith)
            relevancies.append(rel_score)

        lat = ans_res.timings_ms.get("total_ms", 0.0)
        latencies.append(lat)
        llm_calls_list.append(ans_res.llm_calls)

        if item.expected_lane:
            router_matches.append(ans_res.lane == item.expected_lane)
        if item.unanswerable:
            abstention_matches.append(ans_res.degraded is True)

        if (not item.unanswerable and r20 < 0.5) or (item.unanswerable and not ans_res.degraded):
            failures.append(
                {
                    "id": item.id,
                    "question": item.question,
                    "expected_docs": item.relevant_doc_ids,
                    "retrieved_docs": retrieved_docs[:5],
                    "lane": ans_res.lane,
                    "degraded": ans_res.degraded,
                }
            )

        lane_buckets[ans_res.lane].append(
            {
                "has_labels": float(bool(rel_docs) and not item.unanswerable),
                "r20": r20,
                "n10": n10,
                "mrr": rr,
                "faith": faith,
                "rel": rel_score,
                "c_prec": c_prec,
                "c_rec": c_rec,
                "llm_calls": float(ans_res.llm_calls),
                "lat": lat,
            }
        )

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    by_lane: dict[str, LaneEvalMetrics] = {}
    for lane_name, rows in lane_buckets.items():
        lats = [r["lat"] for r in rows]
        by_lane[lane_name] = LaneEvalMetrics(
            count=len(rows),
            recall_at_20=_avg([r["r20"] for r in rows if r["has_labels"]]),
            ndcg_at_10=_avg([r["n10"] for r in rows if r["has_labels"]]),
            mrr=_avg([r["mrr"] for r in rows if r["has_labels"]]),
            faithfulness=_avg([r["faith"] for r in rows]),
            answer_relevancy=_avg([r["rel"] for r in rows]),
            citation_precision=_avg([r["c_prec"] for r in rows if r["has_labels"]]),
            citation_recall=_avg([r["c_rec"] for r in rows if r["has_labels"]]),
            mean_llm_calls=_avg([r["llm_calls"] for r in rows]),
            p50_latency_ms=round(percentile(lats, 50), 3),
            p95_latency_ms=round(percentile(lats, 95), 3),
        )

    return EvalReport(
        collection_id=collection_id,
        total_queries=len(items),
        metric_samples={
            "recall@20": len(recalls), "precision@5": len(precisions), "ndcg@10": len(ndcgs),
            "mrr": len(mrrs), "faithfulness": len(faiths), "answer_relevancy": len(relevancies),
            "citation_precision": len(cit_precs), "citation_recall": len(cit_recs),
            "router_acc": len(router_matches), "abstention_acc": len(abstention_matches),
        },
        recall_at_20=_avg(recalls),
        precision_at_5=_avg(precisions),
        ndcg_at_10=_avg(ndcgs),
        mrr=_avg(mrrs),
        faithfulness=_avg(faiths),
        answer_relevancy=_avg(relevancies),
        citation_precision=_avg(cit_precs),
        citation_recall=_avg(cit_recs),
        router_acc=(
            round(sum(router_matches) / len(router_matches), 4) if router_matches else 0.0
        ),
        abstention_acc=(
            round(sum(abstention_matches) / len(abstention_matches), 4)
            if abstention_matches
            else 0.0
        ),
        mean_llm_calls=round(sum(llm_calls_list) / len(llm_calls_list), 4),
        p50_latency_ms=round(percentile(latencies, 50), 3),
        p95_latency_ms=round(percentile(latencies, 95), 3),
        by_lane=by_lane,
        failures=failures[:20],
    )


def check_ci_thresholds(report: EvalReport, fail_under: dict[str, float]) -> list[str]:
    """Check an EvalReport against CI gate thresholds (e.g. recall@20=0.85,faithfulness=0.90)."""
    metric_map = {
        "recall@20": report.recall_at_20,
        "precision@5": report.precision_at_5,
        "ndcg@10": report.ndcg_at_10,
        "mrr": report.mrr,
        "faithfulness": report.faithfulness,
        "answer_relevancy": report.answer_relevancy,
        "citation_precision": report.citation_precision,
        "citation_recall": report.citation_recall,
        "router_acc": report.router_acc,
        "abstention_acc": report.abstention_acc,
    }
    failures: list[str] = []
    for metric_name, min_val in fail_under.items():
        if metric_name not in metric_map:
            failures.append(f"Unknown eval metric threshold: {metric_name}")
            continue
        if not math.isfinite(min_val) or not 0 <= min_val <= 1:
            failures.append(f"Invalid threshold for {metric_name}")
            continue
        if report.metric_samples.get(metric_name, report.total_queries) == 0:
            failures.append(f"No eligible samples for {metric_name}")
            continue
        actual = metric_map[metric_name]
        if actual < min_val:
            failures.append(f"{metric_name}={actual:.4f} is below required {min_val:.4f}")
    return failures
