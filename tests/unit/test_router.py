"""Unit tests for the adaptive multi-lane query router."""

from __future__ import annotations

import pytest

from anchor.core.config import RouterConfig
from anchor.retrieve.router import AdaptiveQueryRouter


@pytest.mark.unit
@pytest.mark.parametrize(
    "query,expected_lane,expected_exact",
    [
        ("hello!", "no_retrieval", False),
        ("What can you do?", "no_retrieval", False),
        ("ERR-401", "simple", True),
        ("What is the status of CVE-2025-1234?", "simple", True),
        ("What is the cache hit latency target?", "simple", False),
        ("Compare Postgres pgvector vs Qdrant for multi-tenant latency and trade-offs.", "complex", False),
        ("Why did ingestion fail and how do we roll back generation 2?", "complex", False),
    ],
)
def test_adaptive_router_classifies_lanes_and_exact_identifiers(
    query: str, expected_lane: str, expected_exact: bool
) -> None:
    router = AdaptiveQueryRouter(RouterConfig(mode="rules_then_classifier", allow_agentic=False))
    decision = router.route(query)
    assert decision.lane == expected_lane
    assert decision.exact_identifier is expected_exact


@pytest.mark.unit
def test_adaptive_router_agentic_opt_in_and_safe_default() -> None:
    q_research = "Investigate step by step across all incidents and synthesize a root-cause report."
    router_no_agent = AdaptiveQueryRouter(RouterConfig(allow_agentic=False))
    assert router_no_agent.route(q_research).lane == "complex"

    router_agent = AdaptiveQueryRouter(RouterConfig(allow_agentic=True))
    assert router_agent.route(q_research).lane == "agentic"
