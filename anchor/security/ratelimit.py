"""Lightweight in-process token-bucket rate limiting middleware (per credential or client IP)."""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict

from starlette.types import ASGIApp, Receive, Scope, Send


class TokenBucketLimiter:
    """Bounded LRU map of token buckets; safe for a single event loop."""

    def __init__(self, *, rate_per_minute: int, burst: int, max_keys: int = 50_000) -> None:
        self.rate_per_s = rate_per_minute / 60.0
        self.burst = float(burst)
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def allow(self, key: str, *, now: float | None = None) -> tuple[bool, float]:
        """Consume one token. Returns (allowed, retry_after_seconds)."""
        ts = time.monotonic() if now is None else now
        tokens, last = self._buckets.get(key, (self.burst, ts))
        tokens = min(self.burst, tokens + (ts - last) * self.rate_per_s)
        if tokens >= 1.0:
            self._buckets[key] = (tokens - 1.0, ts)
            self._buckets.move_to_end(key)
            self._trim()
            return True, 0.0
        self._buckets[key] = (tokens, ts)
        self._buckets.move_to_end(key)
        self._trim()
        return False, (1.0 - tokens) / self.rate_per_s if self.rate_per_s > 0 else 60.0

    def _trim(self) -> None:
        while len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)


class RateLimitMiddleware:
    """Pure-ASGI middleware limiting ``/v1/*`` requests per API credential (or client IP)."""

    def __init__(self, app: ASGIApp, *, limiter: TokenBucketLimiter, path_prefix: str = "/v1/") -> None:
        self.app = app
        self.limiter = limiter
        self.path_prefix = path_prefix

    @staticmethod
    def _client_key(scope: Scope) -> str:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        credential = headers.get("x-api-key") or headers.get("authorization") or headers.get("x-admin-key")
        if credential:
            return "cred:" + hashlib.sha256(credential.encode("utf-8")).hexdigest()[:24]
        client = scope.get("client")
        return "ip:" + (client[0] if client else "unknown")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not str(scope.get("path", "")).startswith(self.path_prefix):
            await self.app(scope, receive, send)
            return
        allowed, retry_after = self.limiter.allow(self._client_key(scope))
        if allowed:
            await self.app(scope, receive, send)
            return
        body = json.dumps({"detail": "Rate limit exceeded"}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 429,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"retry-after", str(max(1, int(retry_after + 0.999))).encode("ascii")),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
