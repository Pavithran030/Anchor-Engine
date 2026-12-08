"""IR, RAGAS-style grounding, router/grader, citation, and percentile latency metrics."""

from __future__ import annotations

import math
import re

_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
_CIT_RE = re.compile(r"\[Document\s+\d+\]")


def precision_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if k <= 0 or not retrieved:
        return 0.0
    top = retrieved[:k]
    return len(set(top) & relevant) / len(top)


def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if not relevant:
        return 1.0
    top = retrieved[:k]
    return len(set(top) & relevant) / len(relevant)


def reciprocal_rank(relevant: set[str], retrieved: list[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    dcg = sum(
        (1.0 / math.log2(idx + 2)) if doc_id in relevant else 0.0
        for idx, doc_id in enumerate(retrieved[:k])
    )
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(len(relevant), k)))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def reranker_lift(pre_rerank_ndcg: float, post_rerank_ndcg: float) -> float:
    return post_rerank_ndcg - pre_rerank_ndcg


def router_accuracy(expected_lanes: list[str], predicted_lanes: list[str]) -> float:
    if not expected_lanes:
        return 1.0
    matches = sum(1 for e, p in zip(expected_lanes, predicted_lanes, strict=True) if e == p)
    return matches / len(expected_lanes)


def citation_precision_recall(expected_doc_ids: set[str], cited_doc_ids: set[str]) -> tuple[float, float]:
    if not cited_doc_ids:
        prec = 1.0 if not expected_doc_ids else 0.0
    else:
        prec = len(expected_doc_ids & cited_doc_ids) / len(cited_doc_ids)
    rec = (len(expected_doc_ids & cited_doc_ids) / len(expected_doc_ids)) if expected_doc_ids else 1.0
    return prec, rec


def estimate_faithfulness_and_relevancy(
    *,
    question: str,
    answer: str,
    contexts: list[str],
    expected_answer: str | None = None,
) -> dict[str, float]:
    """Deterministic lexical-grounding estimates for faithfulness, answer relevancy, and context precision."""
    ans_clean = _CIT_RE.sub("", answer).lower()
    ans_terms = set(_WORD_RE.findall(ans_clean))
    q_terms = set(_WORD_RE.findall(question.lower()))
    ctx_terms = set(_WORD_RE.findall(" ".join(contexts).lower()))

    if not ans_terms or not ctx_terms:
        faithfulness = 0.0
    else:
        # Extractive or grounded answer term overlap with retrieved context
        faithfulness = min(1.0, len(ans_terms & ctx_terms) / max(1, len(ans_terms)) * 1.15)

    relevancy = (
        min(1.0, len(q_terms & ans_terms) / max(1, len(q_terms)) * 1.3)
        if q_terms and ans_terms
        else 0.0
    )

    expected_overlap = 1.0
    if expected_answer:
        exp_terms = set(_WORD_RE.findall(expected_answer.lower()))
        expected_overlap = (
            min(1.0, len(exp_terms & (ans_terms | ctx_terms)) / max(1, len(exp_terms)))
            if exp_terms
            else 1.0
        )

    return {
        "faithfulness_est": round(faithfulness, 4),
        "answer_relevancy_est": round(relevancy, 4),
        "answer_correctness_est": round(expected_overlap, 4),
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]
