"""LLM provider adapters: Gemini, Groq, OpenAI-compatible, Anthropic, Ollama, and Local/Mock."""

from __future__ import annotations

import inspect
import ipaddress
import json
import os
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit

import httpx

from anchor.core.config import ProviderSpec
from anchor.core.errors import ConfigError, ProviderError
from anchor.core.models import DataPolicy

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_PROVIDER_PREFERENCE: tuple[str, ...] = ("gemini", "groq", "openai", "anthropic", "ollama")


def _is_valid_api_key(key: str | None) -> bool:
    if not key:
        return False
    stripped = key.strip()
    return bool(
        stripped
        and not stripped.startswith("${")
        and stripped.lower() not in {"none", "null", "changeme"}
    )


def _retryable_status(status_code: int) -> bool:
    return status_code in {429, 500, 502, 503, 504}


class OpenAICompatibleProvider:
    """Async OpenAI-compatible /chat/completions provider (OpenAI, vLLM, Groq, OpenRouter, etc.)."""

    def __init__(
        self,
        *,
        name: str = "openai",
        policy: DataPolicy = "trusted-cloud",
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        require_api_key: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._name = name
        self._policy = policy
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.require_api_key = require_api_key
        self._transport = transport

    @property
    def name(self) -> str:
        return self._name

    @property
    def policy(self) -> str:
        return self._policy

    def is_configured(self) -> bool:
        if not self.require_api_key:
            return bool(self.base_url)
        return _is_valid_api_key(self.api_key)

    def _client(self, timeout_s: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=timeout_s, transport=self._transport)

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout_s: float = 30.0,
    ) -> str:
        if not self.is_configured():
            raise ProviderError(f"Provider {self._name} missing API key", provider_name=self._name)
        headers = {"Content-Type": "application/json"}
        if _is_valid_api_key(self.api_key):
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            async with self._client(timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions", headers=headers, json=payload
                )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Provider {self._name} timed out", provider_name=self._name, retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Provider {self._name} transport error: {exc}",
                provider_name=self._name,
                retryable=True,
            ) from exc

        if resp.status_code >= 400:
            raise ProviderError(
                f"Provider {self._name} HTTP {resp.status_code}",
                provider_name=self._name,
                status_code=resp.status_code,
                retryable=_retryable_status(resp.status_code),
            )
        data = resp.json()
        return str(data["choices"][0]["message"]["content"] or "")

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
    ) -> AsyncIterator[str]:
        if not self.is_configured():
            raise ProviderError(f"Provider {self._name} missing API key", provider_name=self._name)
        headers = {"Content-Type": "application/json"}
        if _is_valid_api_key(self.api_key):
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            async with (
                self._client(timeout_s) as client,
                client.stream(
                    "POST", f"{self.base_url}/chat/completions", headers=headers, json=payload
                ) as resp,
            ):
                if resp.status_code >= 400:
                    raise ProviderError(
                        f"Provider {self._name} stream HTTP {resp.status_code}",
                        provider_name=self._name,
                        status_code=resp.status_code,
                        retryable=_retryable_status(resp.status_code),
                    )
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue  # e.g. Azure prompt_filter_results or a trailing usage chunk
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        yield str(delta)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Provider {self._name} stream timeout", provider_name=self._name, retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Provider {self._name} stream transport error: {exc}",
                provider_name=self._name,
                retryable=True,
            ) from exc


class GroqProvider(OpenAICompatibleProvider):
    """Async Groq OpenAI-compatible provider reading GROQ_API_KEY from environment."""

    def __init__(
        self,
        *,
        name: str = "groq",
        policy: DataPolicy = "trusted-cloud",
        model: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
        api_key: str | None = None,
        require_api_key: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        resolved_model = model or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL
        resolved_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        super().__init__(
            name=name,
            policy=policy,
            model=resolved_model,
            base_url=base_url,
            api_key=resolved_key,
            require_api_key=require_api_key,
            transport=transport,
        )


def _build_gemini_payload(
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
) -> dict[str, Any]:
    """Translate OpenAI-style chat messages to Gemini generateContent payload."""
    system_msgs = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        if role == "system":
            continue
        gemini_role = "model" if role == "assistant" else "user"
        contents.append({"role": gemini_role, "parts": [{"text": msg.get("content", "")}]})

    if not contents:
        contents.append({"role": "user", "parts": [{"text": ""}]})

    generation_config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    if json_mode:
        generation_config["responseMimeType"] = "application/json"

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": generation_config,
    }
    if system_msgs:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_msgs)}]}
    return payload


def _extract_gemini_text(data: dict[str, Any]) -> str:
    """Extract concatenated text parts from a Gemini generateContent JSON payload."""
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(str(part.get("text", "")) for part in parts if part.get("text"))


class GeminiProvider:
    """Async Google Gemini REST API provider sending API key via x-goog-api-key header."""

    def __init__(
        self,
        *,
        name: str = "gemini",
        policy: DataPolicy = "trusted-cloud",
        model: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._name = name
        self._policy = policy
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.base_url = base_url.rstrip("/")
        if api_key is not None:
            self.api_key = api_key
        else:
            self.api_key = (
                os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            )
        self._transport = transport

    @property
    def name(self) -> str:
        return self._name

    @property
    def policy(self) -> str:
        return self._policy

    def is_configured(self) -> bool:
        return _is_valid_api_key(self.api_key)

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout_s: float = 30.0,
    ) -> str:
        if not self.is_configured():
            raise ProviderError(f"Provider {self._name} missing API key", provider_name=self._name)
        payload = _build_gemini_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        url = f"{self.base_url}/models/{self.model}:generateContent"
        try:
            async with httpx.AsyncClient(timeout=timeout_s, transport=self._transport) as client:
                resp = await client.post(url, headers=self._headers(), json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Provider {self._name} timed out", provider_name=self._name, retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Provider {self._name} transport error: {exc}",
                provider_name=self._name,
                retryable=True,
            ) from exc

        if resp.status_code >= 400:
            raise ProviderError(
                f"Provider {self._name} HTTP {resp.status_code}",
                provider_name=self._name,
                status_code=resp.status_code,
                retryable=_retryable_status(resp.status_code),
            )
        return _extract_gemini_text(resp.json())

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
    ) -> AsyncIterator[str]:
        if not self.is_configured():
            raise ProviderError(f"Provider {self._name} missing API key", provider_name=self._name)
        payload = _build_gemini_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
        )
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse"
        try:
            async with (
                httpx.AsyncClient(timeout=timeout_s, transport=self._transport) as client,
                client.stream("POST", url, headers=self._headers(), json=payload) as resp,
            ):
                if resp.status_code >= 400:
                    raise ProviderError(
                        f"Provider {self._name} stream HTTP {resp.status_code}",
                        provider_name=self._name,
                        status_code=resp.status_code,
                        retryable=_retryable_status(resp.status_code),
                    )
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    text = _extract_gemini_text(json.loads(raw))
                    if text:
                        yield text
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Provider {self._name} stream timeout", provider_name=self._name, retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Provider {self._name} stream transport error: {exc}",
                provider_name=self._name,
                retryable=True,
            ) from exc


class AnthropicProvider:
    """Async Anthropic Messages API provider."""

    def __init__(
        self,
        *,
        name: str = "anthropic",
        policy: DataPolicy = "trusted-cloud",
        model: str = DEFAULT_ANTHROPIC_MODEL,
        base_url: str = "https://api.anthropic.com",
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._name = name
        self._policy = policy
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self._transport = transport

    @property
    def name(self) -> str:
        return self._name

    @property
    def policy(self) -> str:
        return self._policy

    def is_configured(self) -> bool:
        return _is_valid_api_key(self.api_key)

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout_s: float = 30.0,
    ) -> str:
        if not self.is_configured():
            raise ProviderError(f"Provider {self._name} missing API key", provider_name=self._name)
        system_msgs = [m["content"] for m in messages if m["role"] == "system"]
        chat_msgs = [m for m in messages if m["role"] != "system"]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": min(max(temperature, 0.0), 1.0),
            "messages": chat_msgs,
        }
        if system_msgs:
            payload["system"] = "\n\n".join(system_msgs)
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=timeout_s, transport=self._transport) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/messages", headers=headers, json=payload
                )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Provider {self._name} timed out", provider_name=self._name, retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Provider {self._name} transport error: {exc}",
                provider_name=self._name,
                retryable=True,
            ) from exc

        if resp.status_code >= 400:
            raise ProviderError(
                f"Provider {self._name} HTTP {resp.status_code}",
                provider_name=self._name,
                status_code=resp.status_code,
                retryable=_retryable_status(resp.status_code),
            )
        blocks = resp.json().get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
    ) -> AsyncIterator[str]:
        if not self.is_configured():
            raise ProviderError(f"Provider {self._name} missing API key", provider_name=self._name)
        system_msgs = [m["content"] for m in messages if m["role"] == "system"]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": min(max(temperature, 0.0), 1.0),
            "messages": [m for m in messages if m["role"] != "system"],
            "stream": True,
        }
        if system_msgs:
            payload["system"] = "\n\n".join(system_msgs)
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        try:
            async with (
                httpx.AsyncClient(timeout=timeout_s, transport=self._transport) as client,
                client.stream(
                    "POST", f"{self.base_url}/v1/messages", headers=headers, json=payload
                ) as resp,
            ):
                if resp.status_code >= 400:
                    raise ProviderError(
                        f"Provider {self._name} HTTP {resp.status_code}",
                        provider_name=self._name,
                        status_code=resp.status_code,
                        retryable=_retryable_status(resp.status_code),
                    )
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            yield str(delta["text"])
                    elif event.get("type") == "error":
                        raise ProviderError(
                            f"Provider {self._name} stream error", provider_name=self._name
                        )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Provider {self._name} timed out", provider_name=self._name, retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Provider {self._name} transport error: {type(exc).__name__}",
                provider_name=self._name,
                retryable=True,
            ) from exc


class OllamaProvider:
    """Async local Ollama /api/chat provider."""

    def __init__(
        self,
        *,
        name: str = "ollama",
        policy: DataPolicy = "local",
        model: str = "llama3.2",
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._name = name
        self._policy = policy
        self.model = model
        self.base_url = (
            base_url or os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        ).rstrip("/")
        self._transport = transport

    @property
    def name(self) -> str:
        return self._name

    @property
    def policy(self) -> str:
        return self._policy

    def is_configured(self) -> bool:
        return bool(self.base_url and self.model)

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout_s: float = 30.0,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            async with httpx.AsyncClient(timeout=timeout_s, transport=self._transport) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Ollama error: {exc}", provider_name=self._name, retryable=True
            ) from exc
        if resp.status_code >= 400:
            raise ProviderError(
                f"Ollama HTTP {resp.status_code}",
                provider_name=self._name,
                status_code=resp.status_code,
                retryable=resp.status_code >= 500,
            )
        return str(resp.json().get("message", {}).get("content", ""))

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
    ) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        try:
            async with (
                httpx.AsyncClient(timeout=timeout_s, transport=self._transport) as client,
                client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp,
            ):
                if resp.status_code >= 400:
                    raise ProviderError(
                        f"Ollama stream HTTP {resp.status_code}",
                        provider_name=self._name,
                        status_code=resp.status_code,
                        retryable=resp.status_code >= 500,
                    )
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if data.get("error"):
                        raise ProviderError(
                            f"Ollama stream error: {str(data['error'])[:200]}",
                            provider_name=self._name,
                            retryable=False,
                        )
                    chunk = data.get("message", {}).get("content")
                    if chunk:
                        yield str(chunk)
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Ollama stream error: {exc}", provider_name=self._name, retryable=True
            ) from exc


class StaticTestProvider:
    """Deterministic callable provider for unit, fault-injection, and offline tests."""

    def __init__(
        self,
        *,
        name: str = "static",
        policy: DataPolicy = "local",
        handler: Callable[..., Any] | None = None,
        configured: bool = True,
    ) -> None:
        self._name = name
        self._policy = policy
        self._handler = handler
        self._configured = configured

    @property
    def name(self) -> str:
        return self._name

    @property
    def policy(self) -> str:
        return self._policy

    def is_configured(self) -> bool:
        return self._configured

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout_s: float = 30.0,
    ) -> str:
        if self._handler is None:
            return "No handler configured."
        result = self._handler(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            timeout_s=timeout_s,
        )
        if inspect.isawaitable(result):
            result = await result
        return str(result)

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
    ) -> AsyncIterator[str]:
        text = await self.generate(
            messages, temperature=temperature, max_tokens=max_tokens, timeout_s=timeout_s
        )
        for token in text.split(" "):
            yield token + " "


def build_providers(specs: list[ProviderSpec]) -> list[Any]:
    """Build configured LLMProvider instances from declarative ProviderSpec items."""
    providers: list[Any] = []
    for spec in specs:
        if not spec.enabled:
            continue
        if spec.type == "gemini":
            providers.append(
                GeminiProvider(
                    name=spec.name,
                    policy=spec.policy,
                    model=spec.model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
                    base_url=spec.base_url or "https://generativelanguage.googleapis.com/v1beta",
                    api_key=spec.api_key,
                )
            )
        elif spec.type == "groq":
            providers.append(
                GroqProvider(
                    name=spec.name,
                    policy=spec.policy,
                    model=spec.model or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
                    base_url=spec.base_url or "https://api.groq.com/openai/v1",
                    api_key=spec.api_key,
                    require_api_key=(spec.policy != "local"),
                )
            )
        elif spec.type == "openai_compatible":
            providers.append(
                OpenAICompatibleProvider(
                    name=spec.name,
                    policy=spec.policy,
                    model=spec.model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL,
                    base_url=spec.base_url or "https://api.openai.com/v1",
                    api_key=spec.api_key,
                    require_api_key=(spec.policy != "local"),
                )
            )
        elif spec.type == "anthropic":
            providers.append(
                AnthropicProvider(
                    name=spec.name,
                    policy=spec.policy,
                    model=spec.model or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL,
                    base_url=spec.base_url or "https://api.anthropic.com",
                    api_key=spec.api_key,
                )
            )
        elif spec.type == "ollama":
            providers.append(
                OllamaProvider(
                    name=spec.name,
                    policy=spec.policy,
                    model=spec.model or os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL,
                    base_url=spec.base_url,
                )
            )
    return providers


_VALID_POLICIES = {"local", "trusted-cloud", "public-free-tier"}


def _env_policy(kind: str, default: DataPolicy) -> DataPolicy:
    """Read ``<KIND>_DATA_POLICY`` (e.g. GEMINI_DATA_POLICY=public-free-tier) from the env."""
    raw = os.environ.get(f"{kind.upper()}_DATA_POLICY", "").strip().lower()
    if raw and raw not in _VALID_POLICIES:
        raise ConfigError(f"Invalid {kind.upper()}_DATA_POLICY")
    if raw in _VALID_POLICIES:
        return raw  # type: ignore[return-value]
    return default


def _canonical_provider(kind: str) -> str:
    normalized = kind.strip().lower()
    return {"google": "gemini", "openai_compatible": "openai"}.get(normalized, normalized)


def _ollama_env_policy(base_url: str) -> DataPolicy:
    host = urlsplit(base_url).hostname
    is_loopback = host == "localhost"
    if host and not is_loopback:
        with suppress(ValueError):
            is_loopback = ipaddress.ip_address(host).is_loopback
    return _env_policy("ollama", "local" if is_loopback else "trusted-cloud")


def _try_build_env_provider(kind: str) -> Any | None:
    normalized = _canonical_provider(kind)
    provider: Any
    if normalized == "gemini":
        provider = GeminiProvider(policy=_env_policy("gemini", "trusted-cloud"))
        return provider if provider.is_configured() else None
    if normalized == "groq":
        provider = GroqProvider(policy=_env_policy("groq", "trusted-cloud"))
        return provider if provider.is_configured() else None
    if normalized == "openai":
        provider = OpenAICompatibleProvider(
            policy=_env_policy("openai", "trusted-cloud"),
            model=os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL,
            base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        )
        return provider if provider.is_configured() else None
    if normalized == "anthropic":
        provider = AnthropicProvider(
            policy=_env_policy("anthropic", "trusted-cloud"),
            model=os.environ.get("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL,
        )
        return provider if provider.is_configured() else None
    if normalized == "ollama":
        ollama_model = os.environ.get("OLLAMA_MODEL", "").strip()
        if not ollama_model:
            return None
        base_url = os.environ.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434"
        return OllamaProvider(model=ollama_model, base_url=base_url, policy=_ollama_env_policy(base_url))
    return None


def auto_discover_providers(
    *, preferred_order: list[str] | None = None, exclude: Iterable[str] = (),
) -> list[Any]:
    """Discover configured LLM providers dynamically from loaded environment variables."""
    if preferred_order is not None:
        raw_order = preferred_order
    else:
        env_pref = os.environ.get("ANCHOR_PROVIDER_PREFERENCE", "").strip()
        raw_order = (
            [item.strip() for item in env_pref.split(",") if item.strip()]
            if env_pref
            else list(DEFAULT_PROVIDER_PREFERENCE)
        )

    seen = {_canonical_provider(name) for name in exclude}
    providers: list[Any] = []
    for item in raw_order:
        canonical = _canonical_provider(item)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        provider = _try_build_env_provider(canonical)
        if provider is not None:
            providers.append(provider)
    return providers
