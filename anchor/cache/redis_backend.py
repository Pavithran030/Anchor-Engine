"""Optional Redis shared CacheBackend for multi-pod scalable deployments."""

from __future__ import annotations

import hashlib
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

    def _key(self, kind: str, *parts: str) -> str:
        digest = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
        return f"{self.prefix}:v2:{kind}:{digest}"

    # Every index mutation is atomic with the payload mutation. The expiry index also
    # cleans up membership records after Redis expires a payload independently.
    _cleanup = """
        local function remove(id)
            local raw = redis.call('HGET', KEYS[1], id)
            if raw then
                for _, index in ipairs(cjson.decode(raw)) do redis.call('ZREM', index, id) end
            end
            redis.call('DEL', id)
            redis.call('HDEL', KEYS[1], id)
            redis.call('ZREM', KEYS[2], id)
            redis.call('ZREM', KEYS[3], id)
        end
        local clock = redis.call('TIME')
        local now = tonumber(clock[1]) + tonumber(clock[2]) / 1000000
        for _, id in ipairs(redis.call('ZRANGEBYSCORE', KEYS[2], '-inf', now)) do remove(id) end
    """

    def _indexes(self) -> list[str]:
        return [f"{self.prefix}:v2:{name}" for name in ("membership", "expiry", "age")]

    async def get_exact(self, scope_key: str, normalized_query: str) -> dict[str, Any] | None:
        raw = await self._client.get(self._key("entry", scope_key, normalized_query))
        return json.loads(raw)["payload"] if raw else None

    async def list_scope_entries(self, scope_key: str) -> list[dict[str, Any]]:
        ids = await self._client.zrange(self._key("scope", scope_key), 0, -1)
        if not ids:
            return []
        return [json.loads(raw) for raw in await self._client.mget(ids) if raw is not None]

    async def put_entry(
        self, *, scope_key: str, collection_key: str, normalized_query: str,
        embedding: list[float] | None, payload: dict[str, Any], ttl_s: int,
        max_entries: int, tenant_id: str = "", max_entries_per_tenant: int | None = None,
    ) -> None:
        keys = [*self._indexes(), self._key("entry", scope_key, normalized_query),
                self._key("scope", scope_key), self._key("collection", collection_key),
                self._key("tenant", tenant_id)]
        record = json.dumps(dict(normalized_query=normalized_query, embedding=embedding, payload=payload))
        script = self._cleanup + """
            remove(KEYS[4])
            redis.call('SET', KEYS[4], ARGV[1], 'EX', ARGV[2])
            redis.call('HSET', KEYS[1], KEYS[4], cjson.encode({KEYS[5],KEYS[6],KEYS[7]}))
            redis.call('ZADD', KEYS[2], now + tonumber(ARGV[2]), KEYS[4])
            for _, idx in ipairs({KEYS[3],KEYS[5],KEYS[6],KEYS[7]}) do
                redis.call('ZADD', idx, now, KEYS[4])
            end
            local function trim(idx, cap)
                while redis.call('ZCARD', idx) > tonumber(cap) do
                    remove(redis.call('ZRANGE', idx, 0, 0)[1])
                end
            end
            trim(KEYS[7], ARGV[4])
            trim(KEYS[3], ARGV[3])
        """
        await self._client.eval(script, len(keys), *keys, record, ttl_s, max_entries,
                                max_entries_per_tenant or max_entries)

    async def invalidate_collection(self, collection_key: str) -> int:
        script = self._cleanup + """
            local ids = redis.call('ZRANGE', KEYS[4], 0, -1)
            for _, id in ipairs(ids) do remove(id) end
            return #ids
        """
        return int(await self._client.eval(script, 4, *self._indexes(), self._key("collection", collection_key)))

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
        size = await self._client.eval(self._cleanup + "return redis.call('ZCARD', KEYS[3])", 3, *self._indexes())
        return {"entries": int(size), "backend": "redis"}
