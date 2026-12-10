"""Unit tests for provider fallback cascade, data-policy tags, circuit breakers, extractive fallback, and verifier."""

from __future__ import annotations

import asyncio

import pytest

from anchor.core.config import GenerationConfig, VerifyConfig
from anchor.core.errors import ProviderError
from anchor.core.models import ACL, ChunkRecord, Citation
from anchor.generate.cascade import CircuitBreaker, ProviderCascade
from anchor.generate.providers import StaticTestProvider
from anchor.generate.verifier import ClaimCitationVerifier


@pytest.mark.unit
def test_circuit_breaker_opens_and_recovers_after_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("anchor.generate.cascade.time.monotonic", lambda: now[0])
    cb = CircuitBreaker(failure_threshold=2, cooldown_s=30.0)

    assert cb.allow_request() is True
    cb.record_failure()
    assert cb.allow_request() is True
    cb.record_failure()
    assert cb.allow_request() is False  # circuit open

    now[0] += 31.0
    assert cb.allow_request() is True  # half-open probe allowed
    cb.record_success()
    assert cb.allow_request() is True


@pytest.mark.unit
async def test_provider_cascade_enforces_data_policy_and_extractive_fallback() -> None:
    cloud_called = False

    def failing_local(messages: list[dict[str, str]], **kwargs: object) -> str:
        raise ProviderError("local ollama down", provider_name="local", status_code=503, retryable=True)

    def cloud_handler(messages: list[dict[str, str]], **kwargs: object) -> str:
        nonlocal cloud_called
        cloud_called = True
        return "Cloud answer"

    local_p = StaticTestProvider(name="local", policy="local", handler=failing_local)
    cloud_p = StaticTestProvider(name="cloud", policy="trusted-cloud", handler=cloud_handler)

    cfg = GenerationConfig(max_retries=0, extractive_fallback=True, timeout_s=5.0, total_budget_s=10.0)
    cascade = ProviderCascade(providers=[local_p, cloud_p], config=cfg)

    citations = [
        Citation(
            ref_id="Document 1",
            chunk_id="c1",
            document_id="d1",
            display_name="Policy.md",
            excerpt="Secrets must stay inside environment variables.",
        )
    ]

    # When collection restricts to ["local"], cloud_p MUST NEVER be called -> extractive fallback!
    res = await cascade.generate_with_fallback(
        messages=[{"role": "user", "content": "Where do secrets stay?"}],
        allowed_policies=["local"],
        citations=citations,
    )
    assert cloud_called is False
    assert res.extractive_fallback is True
    assert "Secrets must stay inside environment variables." in res.text
    assert "[Document 1]" in res.text


@pytest.mark.unit
async def test_stream_and_json_retry_before_output_and_honor_disabled_fallback() -> None:
    def unavailable(*args: object, **kwargs: object) -> str:
        raise ProviderError("Unreachable", retryable=True)

    provider = StaticTestProvider(handler=unavailable)
    config = GenerationConfig(max_retries=1, extractive_fallback=False)
    citation = Citation(ref_id="Document 1", chunk_id="c1", document_id="d1",
                        display_name="Record", excerpt="This excerpt must not be used as a fallback.")
    plain = await ProviderCascade(providers=[provider], config=config).generate_with_fallback(
        messages=[], citations=[citation],
    )
    cascade = ProviderCascade(providers=[provider], config=config)
    events = [event async for event in cascade.stream_with_fallback(messages=[], citations=[citation])]
    stream = events[-1][1]
    assert stream is not None
    assert stream.text == plain.text
    assert stream.provider_used == plain.provider_used == "none"
    assert stream.llm_calls == plain.llm_calls == 2
    assert not stream.extractive_fallback and not plain.extractive_fallback
    assert citation.excerpt not in "".join(token for token, _ in events)


@pytest.mark.unit
async def test_stream_enforces_one_deadline_across_tokens_and_closes_provider() -> None:
    closed = False

    class SlowProvider(StaticTestProvider):
        async def stream(self, *args, **kwargs):
            nonlocal closed
            try:
                for _ in range(20):
                    await asyncio.sleep(0.015)
                    yield "x"
            finally:
                closed = True

    config = GenerationConfig(timeout_s=0.05, total_budget_s=0.5, extractive_fallback=False)
    cascade = ProviderCascade(providers=[SlowProvider()], config=config)
    async with asyncio.timeout(1):
        events = [event async for event in cascade.stream_with_fallback(messages=[])]
    final = events[-1][1]
    assert final is not None and final.errors == ["static:TimeoutError"]
    assert final.llm_calls == 1
    assert closed


@pytest.mark.unit
def test_claim_citation_verifier_flags_unsupported_claims() -> None:
    verifier = ClaimCitationVerifier(VerifyConfig(mode="strict", on_unsupported="abstain"))
    chunk = ChunkRecord(
        chunk_id="c1",
        tenant_id="t1",
        collection_id="kb",
        generation_id="g1",
        document_id="d1",
        text="Anchor uses Reciprocal Rank Fusion with k equals 60 and SQLite FTS5.",
        display_name="Design",
        acl=ACL(visibility="public"),
    )
    citations = [
        Citation(
            ref_id="Document 1",
            chunk_id="c1",
            document_id="d1",
            display_name="Design",
            excerpt=chunk.text,
        )
    ]

    good = verifier.verify("Anchor uses Reciprocal Rank Fusion with k equals 60 [Document 1].", [chunk], citations)
    assert good.verified is True

    bad = verifier.verify(
        "Anchor uses Cassandra and sends payments via Stripe [Document 1].", [chunk], citations
    )
    assert bad.verified is False
    assert len(bad.warnings) >= 1
