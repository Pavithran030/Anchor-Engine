"""Anchor evaluation, synthetic eval generation, and AutoTune v1."""

from anchor.eval.autotune import AutoTuneCandidate, AutoTuneReport, run_autotune
from anchor.eval.metrics import (
    citation_precision_recall,
    estimate_faithfulness_and_relevancy,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    reranker_lift,
    router_accuracy,
)
from anchor.eval.runner import (
    EvalItem,
    EvalReport,
    LaneEvalMetrics,
    check_ci_thresholds,
    evaluate_engine,
    load_eval_dataset,
)
from anchor.eval.synthetic import estimate_synthetic_cost, generate_synthetic_eval_items

__all__ = [
    "AutoTuneCandidate",
    "AutoTuneReport",
    "EvalItem",
    "EvalReport",
    "LaneEvalMetrics",
    "check_ci_thresholds",
    "citation_precision_recall",
    "estimate_faithfulness_and_relevancy",
    "estimate_synthetic_cost",
    "evaluate_engine",
    "generate_synthetic_eval_items",
    "load_eval_dataset",
    "ndcg_at_k",
    "percentile",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "reranker_lift",
    "router_accuracy",
    "run_autotune",
]
