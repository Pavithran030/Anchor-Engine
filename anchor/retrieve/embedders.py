"""Dense embedding adapters: zero-download local hashing, OpenAI-compatible, Ollama, and SentenceTransformers."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Any

import httpx
import numpy as np
from asyncer import asyncify

from anchor.core.config import EmbedderConfig
from anchor.core.errors import AnchorError, ProviderError

_WORD_RE = re.compile(r"\w+")
_GEMINI_MAX_BATCH = 100


class HashDenseEmbedder:
    """Deterministic zero-download local dense embedder using multi-scale signed feature hashing."""

    def __init__(self, dimension: int = 384, *, model_name: str = "anchor-hash-384") -> None:
        self._dimension = dimension
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode_one(self, text: str) -> list[float]:
        vec = np.zeros(self._dimension, dtype=np.float32)
        words = _WORD_RE.findall(text.casefold())
        if not words:
            return vec.tolist()

        # Weighted unigrams, word bigrams, and character 4-grams for semantic + lexical similarity
        features: list[tuple[str, float]] = []
        for w in words:
            features.append((f"w:{w}", 1.5))
            if len(w) >= 4:
                for i in range(len(w) - 3):
                    features.append((f"c4:{w[i:i+4]}", 0.35))
        for i in range(len(words) - 1):
            features.append((f"b:{words[i]}_{words[i+1]}", 1.1))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self._dimension
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


def _validate_vectors(vectors: list[Any], count: int, dimension: int, provider: str) -> None:
    if len(vectors) != count:
        raise ProviderError("Unexpected embedding count", provider_name=provider)
    for vector in vectors:
        if len(vector) != dimension or not np.isfinite(vector).all():
            raise ProviderError("Unexpected embedding dimension or non-finite value", provider_name=provider)


class OpenAICompatibleEmbedder:
    """Async embedder for OpenAI, vLLM, TEI, or any OpenAI-compatible /v1/embeddings endpoint."""

    def __init__(
        self,
        *,
        model_name: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        dimension: int = 1536,
        timeout_s: float = 30.0,
        batch_size: int = 64,
    ) -> None:
        self._model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._dimension = dimension
        self.timeout_s = timeout_s
        self.batch_size = batch_size

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        all_vecs: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                resp = await client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self._model_name, "input": batch, "dimensions": self.dimension},
                )
                if resp.status_code >= 400:
                    raise ProviderError(
                        f"Embedding API returned {resp.status_code}",
                        provider_name=self._model_name,
                        status_code=resp.status_code,
                        retryable=resp.status_code in {429, 500, 502, 503, 504},
                    )
                data = resp.json()["data"]
                data.sort(key=lambda item: item.get("index", 0))
                _validate_vectors([item["embedding"] for item in data], len(batch), self.dimension, self.model_name)
                for item in data:
                    vec = item["embedding"]
                    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
                    all_vecs.append([float(x / norm) for x in vec])
        return all_vecs

    async def embed_query(self, query: str) -> list[float]:
        vecs = await self.embed_documents([query])
        return vecs[0]


class OllamaEmbedder:
    """Async embedder targeting a local Ollama instance (/api/embed)."""

    def __init__(
        self,
        *,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://127.0.0.1:11434",
        dimension: int = 768,
        timeout_s: float = 30.0,
    ) -> None:
        self._model_name = model_name
        self.base_url = base_url.rstrip("/")
        self._dimension = dimension
        self.timeout_s = timeout_s

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": self._model_name, "input": texts},
            )
            if resp.status_code >= 400:
                raise ProviderError(
                    f"Ollama embed returned {resp.status_code}",
                    provider_name="ollama",
                    status_code=resp.status_code,
                    retryable=resp.status_code >= 500,
                )
            embeddings = resp.json().get("embeddings", [])
            _validate_vectors(embeddings, len(texts), self.dimension, self.model_name)
            return [
                (np.asarray(v, dtype=np.float32) / max(float(np.linalg.norm(v)), 1e-9)).tolist()
                for v in embeddings
            ]

    async def embed_query(self, query: str) -> list[float]:
        vecs = await self.embed_documents([query])
        return vecs[0]


class SentenceTransformerEmbedder:
    """Optional local neural embedder backed by sentence-transformers (runs off event loop)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str = "cpu") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise AnchorError(
                "SentenceTransformerEmbedder requires optional extra 'anchor-rag[local-ml]'."
            ) from exc
        self._model_name = model_name
        self._model: Any = SentenceTransformer(model_name, device=device)
        self._dimension = int(self._model.get_sentence_embedding_dimension() or 384)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        arr = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return arr.astype(np.float32).tolist()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncify(self._encode_sync)(texts)

    async def embed_query(self, query: str) -> list[float]:
        prefixed = (
            f"Represent this sentence for searching relevant passages: {query}"
            if "bge" in self._model_name.lower()
            else query
        )
        vecs = await self.embed_documents([prefixed])
        return vecs[0]


class GeminiEmbedder:
    """Async Google Gemini embedding adapter using batchEmbedContents with x-goog-api-key."""

    def __init__(
        self,
        *,
        model_name: str = "text-embedding-004",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key: str | None = None,
        dimension: int = 768,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "")
        )
        self._dimension = dimension
        self.timeout_s = timeout_s
        self._transport = transport

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.api_key:
            raise ProviderError("GeminiEmbedder missing GEMINI_API_KEY", provider_name="gemini")
        model_path = (
            self._model_name if self._model_name.startswith("models/") else f"models/{self._model_name}"
        )
        url = f"{self.base_url}/{model_path}:batchEmbedContents"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        requests_payload = [
            {
                "model": model_path,
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": self._dimension,
            }
            for text in texts
        ]
        out: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self._transport) as client:
            # batchEmbedContents accepts at most 100 requests per call.
            for start in range(0, len(requests_payload), _GEMINI_MAX_BATCH):
                batch = requests_payload[start : start + _GEMINI_MAX_BATCH]
                resp = await client.post(url, headers=headers, json={"requests": batch})
                if resp.status_code >= 400:
                    raise ProviderError(
                        f"Gemini embed returned {resp.status_code}",
                        provider_name="gemini",
                        status_code=resp.status_code,
                        retryable=resp.status_code in {429, 500, 502, 503, 504},
                    )
                embeddings = resp.json().get("embeddings", [])
                if len(embeddings) != len(batch):
                    raise ProviderError(
                        f"Gemini returned {len(embeddings)} embeddings for {len(batch)} inputs",
                        provider_name="gemini",
                    )
                _validate_vectors([item.get("values", []) for item in embeddings], len(batch), self.dimension, self.model_name)
                for item in embeddings:
                    vec = np.asarray(item.get("values", []), dtype=np.float32)
                    norm = max(float(np.linalg.norm(vec)), 1e-9)
                    out.append((vec / norm).tolist())
        return out

    async def embed_query(self, query: str) -> list[float]:
        vecs = await self.embed_documents([query])
        return vecs[0]


def build_embedder(config: EmbedderConfig) -> HashDenseEmbedder | OpenAICompatibleEmbedder | OllamaEmbedder | GeminiEmbedder | SentenceTransformerEmbedder:
    """Factory creating the configured Embedder adapter."""
    if config.provider == "local":
        return HashDenseEmbedder(dimension=config.dimension, model_name=config.model)
    if config.provider == "openai_compatible":
        return OpenAICompatibleEmbedder(
            model_name=config.model,
            base_url=config.base_url or "https://api.openai.com/v1",
            api_key=config.api_key,
            dimension=config.dimension,
        )
    if config.provider == "ollama":
        return OllamaEmbedder(
            model_name=config.model,
            base_url=config.base_url or os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            dimension=config.dimension,
        )
    if config.provider == "gemini":
        return GeminiEmbedder(
            model_name=config.model,
            base_url=config.base_url or "https://generativelanguage.googleapis.com/v1beta",
            api_key=config.api_key,
            dimension=config.dimension,
        )
    if config.provider == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name=config.model)
    raise AnchorError(f"Unsupported embedder provider: {config.provider}")
