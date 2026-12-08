"""Anchor generation plane: prompts, sanitizers, provider cascade, extractive fallback, verifier."""

from anchor.generate.cascade import (
    CascadeResult,
    CircuitBreaker,
    ProviderCascade,
    build_extractive_fallback,
)
from anchor.generate.prompts import build_grounded_messages, build_no_retrieval_messages
from anchor.generate.providers import (
    AnthropicProvider,
    GeminiProvider,
    GroqProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    StaticTestProvider,
    auto_discover_providers,
    build_providers,
)
from anchor.generate.sanitizer import (
    StreamingThinkSanitizer,
    sanitize_output_text,
    strip_reasoning_tags,
)
from anchor.generate.verifier import ClaimCitationVerifier, VerificationResult

__all__ = [
    "AnthropicProvider",
    "CascadeResult",
    "CircuitBreaker",
    "ClaimCitationVerifier",
    "GeminiProvider",
    "GroqProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "ProviderCascade",
    "StaticTestProvider",
    "StreamingThinkSanitizer",
    "VerificationResult",
    "auto_discover_providers",
    "build_extractive_fallback",
    "build_grounded_messages",
    "build_no_retrieval_messages",
    "build_providers",
    "sanitize_output_text",
    "strip_reasoning_tags",
]
