"""Optional Redis shared CacheBackend for multi-pod scalable deployments."""

from __future__ import annotations

import json
from typing import Any

from anchor.core.errors import AnchorError


class RedisCacheBackend:
    """Redis-backed CacheBackend (requires optional extra 'anchor-engine[redis]')."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0", *, prefix: str = "anchor:cache") -> None:
        self.redis_url = redis_url
        self.prefix = prefix
        self._client: Any = None

    async def initialize(self) -> None:
        try:
            import redis.asyncio as aioredis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise AnchorError(
                "RedisCacheBackend requires optional extra 'anchor-engine[redis]'."
            ) from exc
        self._client = aioredis.from_url(self.redis_url, decode_responses=True)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _scope_hash_key(self, scope_key: str) -> str:
        return f"{self.prefix}:scope:{scope_key}"

    def _col_set_key(self, collection_key: str) -> str:
        return f"{self.prefix}:col:{collection_key}"

    async def get_exact(self, scope_key: str, normalized_query: str) -> dict[str, Any] | None:
        raw = await self._client.hget(self._scope_hash_key(scope_key), normalized_query)
        if raw is None:
            return None
        record = json.loads(raw)
        return record["payload"]

    async def list_scope_entries(self, scope_key: str) -> list[dict[str, Any]]:
        entries = await self._client.hgetall(self._scope_hash_key(scope_key))
        out = []
        for norm_q, raw in entries.items():
            rec = json.loads(raw)
            out.append(
                {
                    "normalized_query": norm_q,
                    "embedding": rec.get("embedding"),
                    "payload": rec["payload"],
                }
            )
        return out

    async def put_entry(
        self,
        *,
        scope_key: str,
        collection_key: str,
        normalized_query: str,
        embedding: list[float] | None,
        payload: dict[str, Any],
        ttl_s: int,
        max_entries: int,
    ) -> None:
        skey = self._scope_hash_key(scope_key)
        ckey = self._col_set_key(collection_key)
        val = json.dumps({"embedding": embedding, "payload": payload})
        await self._client.hset(skey, normalized_query, val)
        await self._client.expire(skey, ttl_s)
        await self._client.sadd(ckey, skey)

    async def invalidate_collection(self, collection_key: str) -> int:
        ckey = self._col_set_key(collection_key)
        scope_keys = await self._client.smembers(ckey)
        if not scope_keys:
            return 0
        deleted = await self._client.delete(*scope_keys, ckey)
        return int(deleted)

    async def flush_all(self) -> int:
        keys = await self._client.keys(f"{self.prefix}:*")
        if not keys:
            return 0
        return int(await self._client.delete(*keys))

    async def stats(self) -> dict[str, Any]:
        keys = await self._client.keys(f"{self.prefix}:scope:*")
        return {"entries": len(keys), "backend": "redis"}
