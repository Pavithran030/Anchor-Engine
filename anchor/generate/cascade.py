"""Multi-provider fallback cascade with circuit breakers, data-policy tags, budgets, and extractive fallback."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field

from anchor.core.config import GenerationConfig
from anchor.core.errors import ProviderError
from anchor.core.interfaces import LLMProvider
from anchor.core.models import Citation, DataPolicy
from anchor.generate.sanitizer import (
    StreamingOutputGuard,
    StreamingThinkSanitizer,
    sanitize_output_text,
    strip_reasoning_tags,
)


class CircuitBreaker:
    """Per-provider circuit breaker protecting against cascading outage retries."""

    def __init__(self, *, failure_threshold: int = 3, cooldown_s: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._failures = 0
        self._opened_at: float | None = None

    def allow_request(self) -> bool:
        if self._opened_at is None:
            return True
        return (time.monotonic() - self._opened_at) >= self.cooldown_s

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = time.monotonic()


@dataclass
class CascadeResult:
    """Outcome from running the generation provider cascade."""

    text: str
    provider_used: str
    provider_fallback: bool = False
    extractive_fallback: bool = False
    llm_calls: int = 0
    errors: list[str] = field(default_factory=list)
    truncated: bool = False


def build_extractive_fallback(citations: list[Citation]) -> str:
    """Synthesize a safe, verbatim grounded fallback answer when all LLM providers fail."""
    if not citations:
        return (
            "I could not reach a language model provider and no matching context passages were available."
        )
    lines = ["Based on the retrieved documents (extractive grounded fallback):"]
    for cit in citations[:3]:
        excerpt = " ".join(cit.excerpt.split())
        lines.append(f"- {excerpt} [{cit.ref_id}]")
    return "\n".join(lines)


@asynccontextmanager
async def _close_tokens(tokens: AsyncIterator[str]) -> AsyncIterator[AsyncIterator[str]]:
    try:
        yield tokens
    finally:
        close = getattr(tokens, "aclose", None)
        if close is not None:
            with suppress(Exception):
                await close()


class ProviderCascade:
    """Ordered provider fallback cascade enforcing data-policy tags, timeouts, budgets, and never-500."""

    def __init__(
        self,
        *,
        providers: list[LLMProvider] | None = None,
        config: GenerationConfig | None = None,
    ) -> None:
        self.providers = providers or []
        self.config = config or GenerationConfig()
        self._breakers: dict[str, CircuitBreaker] = {
            p.name: CircuitBreaker() for p in self.providers
        }

    def _eligible_providers(self, allowed_policies: list[DataPolicy] | None) -> list[LLMProvider]:
        allowed_set = set(allowed_policies) if allowed_policies is not None else None
        out: list[LLMProvider] = []
        for p in self.providers:
            if not p.is_configured():
                continue
            if allowed_set is not None and p.policy not in allowed_set:
                continue
            breaker = self._breakers.setdefault(p.name, CircuitBreaker())
            if not breaker.allow_request():
                continue
            out.append(p)
        return out

    async def call_structured(
        self,
        *,
        messages: list[dict[str, str]],
        allowed_policies: list[DataPolicy] | None = None,
        max_tokens: int = 512,
        json_mode: bool = True,
    ) -> tuple[str, str]:
        """Execute a utility LLM call (grading/rewriting) across eligible providers."""
        eligible = self._eligible_providers(allowed_policies)
        if not eligible:
            raise ProviderError("No eligible configured LLM providers available")

        deadline = time.monotonic() + self.config.total_budget_s
        last_exc: Exception | None = None
        for provider in eligible:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            call_timeout = min(self.config.timeout_s, remaining)
            breaker = self._breakers.setdefault(provider.name, CircuitBreaker())
            try:
                raw = await asyncio.wait_for(
                    provider.generate(
                        messages,
                        temperature=0.0,
                        max_tokens=max_tokens,
                        json_mode=json_mode,
                        timeout_s=call_timeout,
                    ),
                    timeout=call_timeout,
                )
                breaker.record_success()
                return raw, provider.name
            except Exception as exc:
                breaker.record_failure()
                last_exc = exc

        raise ProviderError(f"All eligible providers failed: {last_exc}")

    async def generate_with_fallback(
        self,
        *,
        messages: list[dict[str, str]],
        allowed_policies: list[DataPolicy] | None = None,
        citations: list[Citation] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> CascadeResult:
        """Generate grounded answer across policy-allowed providers, degrading to extractive fallback."""
        eligible = self._eligible_providers(allowed_policies)
        deadline = time.monotonic() + self.config.total_budget_s
        errors: list[str] = []
        llm_calls = 0

        for idx, provider in enumerate(eligible):
            breaker = self._breakers.setdefault(provider.name, CircuitBreaker())
            for attempt in range(self.config.max_retries + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    errors.append("total_budget_exceeded")
                    break
                call_timeout = min(self.config.timeout_s, remaining)
                llm_calls += 1
                try:
                    raw = await asyncio.wait_for(
                        provider.generate(
                            messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            json_mode=False,
                            timeout_s=call_timeout,
                        ),
                        timeout=call_timeout,
                    )
                    breaker.record_success()
                    text = strip_reasoning_tags(raw) if self.config.strip_reasoning_tags else raw
                    if not text.strip():
                        raise ProviderError(
                            f"{provider.name} returned an empty answer",
                            provider_name=provider.name,
                            retryable=True,
                        )
                    text, _ = sanitize_output_text(text)
                    return CascadeResult(
                        text=text,
                        provider_used=provider.name,
                        provider_fallback=(idx > 0),
                        extractive_fallback=False,
                        llm_calls=llm_calls,
                        errors=errors,
                    )
                except ProviderError as exc:
                    errors.append(f"{provider.name}:{exc}")
                    if not exc.retryable or attempt >= self.config.max_retries:
                        breaker.record_failure()
                        break
                    await asyncio.sleep(min(0.2 * (2**attempt), 1.0, max(0.0, deadline - time.monotonic())))
                except Exception as exc:
                    breaker.record_failure()
                    errors.append(f"{provider.name}:{type(exc).__name__}")
                    break

        return self._fallback(citations, llm_calls, errors)

    def _fallback(
        self, citations: list[Citation] | None, llm_calls: int, errors: list[str]
    ) -> CascadeResult:
        if self.config.extractive_fallback:
            return CascadeResult(
                text=build_extractive_fallback(citations or []),
                provider_used="extractive_fallback",
                provider_fallback=bool(llm_calls),
                extractive_fallback=True,
                llm_calls=llm_calls,
                errors=errors,
            )

        return CascadeResult(
            text="I am temporarily unable to generate a grounded response because no provider succeeded.",
            provider_used="none",
            provider_fallback=True,
            llm_calls=llm_calls,
            errors=errors,
        )

    async def stream_with_fallback(
        self,
        *,
        messages: list[dict[str, str]],
        allowed_policies: list[DataPolicy] | None = None,
        citations: list[Citation] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncGenerator[tuple[str, CascadeResult | None], None]:
        """Stream sanitized tokens, falling back seamlessly to next provider or extractive output."""
        eligible = self._eligible_providers(allowed_policies)
        deadline = time.monotonic() + self.config.total_budget_s
        errors: list[str] = []
        llm_calls = 0

        for idx, provider in enumerate(eligible):
            breaker = self._breakers.setdefault(provider.name, CircuitBreaker())
            for attempt in range(self.config.max_retries + 1):
                now = time.monotonic()
                call_timeout = min(self.config.timeout_s, deadline - now)
                if call_timeout <= 0:
                    errors.append("total_budget_exceeded")
                    break
                attempt_deadline = now + call_timeout
                sanitizer = StreamingThinkSanitizer()
                guard = StreamingOutputGuard()
                collected: list[str] = []
                try:
                    llm_calls += 1
                    async with _close_tokens(provider.stream(
                        messages, temperature=temperature, max_tokens=max_tokens, timeout_s=call_timeout,
                    )) as tokens:
                        while True:
                            try:
                                remaining = attempt_deadline - time.monotonic()
                                if remaining <= 0:
                                    raise TimeoutError
                                async with asyncio.timeout(remaining):
                                    raw_token = await anext(tokens)
                            except StopAsyncIteration:
                                break
                            visible = sanitizer.feed(raw_token) if self.config.strip_reasoning_tags else raw_token
                            safe = guard.feed(visible)
                            if safe:
                                collected.append(safe)
                                yield safe, None
                    tail = sanitizer.flush() if self.config.strip_reasoning_tags else ""
                    tail = guard.feed(tail) + guard.flush()
                    if tail:
                        collected.append(tail)
                        yield tail, None
                    answer = "".join(collected).strip()
                    if not answer:
                        raise ProviderError(f"{provider.name} streamed an empty answer", retryable=True)
                    breaker.record_success()
                    yield "", CascadeResult(
                        text=answer, provider_used=provider.name, provider_fallback=(idx > 0),
                        llm_calls=llm_calls, errors=errors,
                    )
                    return
                except Exception as exc:
                    errors.append(f"{provider.name}:{type(exc).__name__}")
                    if collected:
                        breaker.record_failure()
                        tail = guard.flush()
                        if tail:
                            collected.append(tail)
                            yield tail, None
                        yield "", CascadeResult(
                            text="".join(collected).strip(), provider_used=provider.name,
                            provider_fallback=(idx > 0), llm_calls=llm_calls, errors=errors, truncated=True,
                        )
                        return
                    if not isinstance(exc, ProviderError) or not exc.retryable or attempt >= self.config.max_retries:
                        breaker.record_failure()
                        break
                    await asyncio.sleep(min(0.2 * (2**attempt), 1.0, max(0.0, deadline - time.monotonic())))

        fallback = self._fallback(citations, llm_calls, errors)
        yield fallback.text, fallback
