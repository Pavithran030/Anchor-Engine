"""Unit tests for core Anchor domain models and invariants."""

from __future__ import annotations

import pytest

from anchor.core.models import (
    ACL,
    AnswerResponse,
    ChunkRecord,
    Principal,
    QueryOutcomeFlags,
)


@pytest.mark.unit
def test_principal_acl_scope_hash_changes_with_roles_and_order_independent() -> None:
    p1 = Principal(tenant_id="acme", user_id="alice", roles=["eng", "ml"])
    p2 = Principal(tenant_id="acme", user_id="alice", roles=["ml", "eng", "ml"])
    p3 = Principal(tenant_id="acme", user_id="alice", roles=["hr"])
    p4 = Principal(tenant_id="other", user_id="alice", roles=["eng", "ml"])

    assert p1.acl_scope_hash() == p2.acl_scope_hash()
    assert p1.acl_scope_hash() != p3.acl_scope_hash()
    assert p1.acl_scope_hash() != p4.acl_scope_hash()


@pytest.mark.unit
@pytest.mark.parametrize(
    "flag_overrides,expected_cacheable",
    [
        ({}, True),
        ({"multi_turn": True}, False),
        ({"error": True}, False),
        ({"provider_fallback": True}, True),
        ({"extractive_fallback": True}, False),
        ({"truncated": True}, False),
        ({"fail_open_low_confidence": True}, False),
        ({"degraded": True}, False),
    ],
)
def test_query_outcome_flags_cacheability(
    flag_overrides: dict[str, bool], expected_cacheable: bool
) -> None:
    flags = QueryOutcomeFlags(**flag_overrides)
    assert flags.is_cacheable() is expected_cacheable


@pytest.mark.unit
def test_chunk_record_defaults_to_restricted_acl() -> None:
    chunk = ChunkRecord(
        chunk_id="c1",
        tenant_id="t1",
        collection_id="col1",
        generation_id="gen1",
        document_id="doc1",
        text="hello world",
        display_name="hello.md",
    )
    assert chunk.acl == ACL(visibility="restricted", owner_id=None, allowed_users=[], allowed_roles=[])


@pytest.mark.unit
def test_answer_response_requires_trace_lane_and_generation() -> None:
    resp = AnswerResponse(
        trace_id="tr-1",
        lane="simple",
        index_generation="gen-1",
        collection_version="v1",
        answer="Grounded [Document 1].",
        citations=[],
    )
    assert resp.trace_id == "tr-1"
    assert resp.lane == "simple"
    assert resp.index_generation == "gen-1"
