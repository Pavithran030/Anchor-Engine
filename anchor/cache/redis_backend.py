"""Optional Redis shared CacheBackend for multi-pod scalable deployments."""

from __future__ import annotations

import json
from typing import Any

from anchor.core.errors import AnchorError


class RedisCacheBackend:
    """Redis-backed CacheBackend (requires optional extra 'anchor-rag[redis]')."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0", *, prefix: str = "anchor:cache") -> None:
        self.redis_url = redis_url
        self.prefix = prefix
        self._client: Any = None

    async def initialize(self) -> None:
        try:
            import redis.asyncio as aioredis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise AnchorError(
                "RedisCacheBackend requires optional extra 'anchor-rag[redis]'."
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
        tenant_id: str = "",
        max_entries_per_tenant: int | None = None,
    ) -> None:
        skey = self._scope_hash_key(scope_key)
        ckey = self._col_set_key(collection_key)
        val = json.dumps({"embedding": embedding, "payload": payload})
        # Bound each scope: a full scope is reset rather than growing without limit.
        per_scope_cap = max(1, min(max_entries, max_entries_per_tenant or max_entries))
        if int(await self._client.hlen(skey)) >= per_scope_cap:
            await self._client.delete(skey)
        pipe = self._client.pipeline()
        pipe.hset(skey, normalized_query, val)
        pipe.expire(skey, ttl_s)
        pipe.sadd(ckey, skey)
        pipe.expire(ckey, ttl_s)
        await pipe.execute()

    async def invalidate_collection(self, collection_key: str) -> int:
        ckey = self._col_set_key(collection_key)
        scope_keys = await self._client.smembers(ckey)
        if not scope_keys:
            return 0
        deleted = await self._client.delete(*scope_keys, ckey)
        return int(deleted)

    async def flush_all(self) -> int:
        deleted = 0
        batch: list[str] = []
        async for key in self._client.scan_iter(match=f"{self.prefix}:*", count=500):
            batch.append(key)
            if len(batch) >= 500:
                deleted += int(await self._client.delete(*batch))
                batch.clear()
        if batch:
            deleted += int(await self._client.delete(*batch))
        return deleted

    async def stats(self) -> dict[str, Any]:
        scopes = 0
        async for _ in self._client.scan_iter(match=f"{self.prefix}:scope:*", count=500):
            scopes += 1
        return {"entries": scopes, "backend": "redis"}
