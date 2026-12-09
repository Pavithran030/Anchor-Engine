"""Scoped semantic cache with tenant/ACL/collection-version isolation and LRU/TTL eviction."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from anchor.core.interfaces import CacheBackend
from anchor.core.models import AnswerResponse, Principal
from anchor.store._utils import cosine_similarity_batch, pack_embedding, unpack_embedding

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_query(query: str) -> str:
    """Canonicalize query whitespace and casing for exact cache lookup."""
    return _WHITESPACE_RE.sub(" ", query.strip().lower())


def build_cache_scope_key(
    *,
    principal: Principal,
    collection_id: str,
    collection_version: str,
    index_generation: str,
    scope: list[str] | None = None,
) -> tuple[str, str]:
    """Build deterministic scope key and collection invalidation key."""
    scope_fields = set(scope or ["tenant", "acl"])
    tenant_part = principal.tenant_id if "tenant" in scope_fields else "*"
    acl_part = principal.acl_scope_hash() if "acl" in scope_fields else "*"
    scope_key = f"{tenant_part}|{acl_part}|{collection_id}|{collection_version}|{index_generation}"
    collection_key = f"{principal.tenant_id}|{collection_id}"
    return scope_key, collection_key


class InMemoryCacheBackend:
    """In-memory LRU + TTL CacheBackend with global and per-tenant capacity limits."""

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [k for k, v in self._entries.items() if v["expires_at"] <= now]
        for k in expired:
            del self._entries[k]

    async def get_exact(self, scope_key: str, normalized_query: str) -> dict[str, Any] | None:
        self._evict_expired()
        key = (scope_key, normalized_query)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry["payload"]  # type: ignore[no-any-return]

    async def list_scope_entries(self, scope_key: str) -> list[dict[str, Any]]:
        self._evict_expired()
        return [
            {"normalized_query": k[1], "embedding": v["embedding"], "payload": v["payload"]}
            for k, v in self._entries.items()
            if k[0] == scope_key
        ]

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
        self._evict_expired()
        key = (scope_key, normalized_query)
        self._entries[key] = {
            "collection_key": collection_key,
            "tenant_id": tenant_id,
            "embedding": embedding,
            "payload": payload,
            "expires_at": time.time() + ttl_s,
        }
        self._entries.move_to_end(key)
        if max_entries_per_tenant is not None:
            tenant_keys = [k for k, v in self._entries.items() if v.get("tenant_id") == tenant_id]
            for k in tenant_keys[: max(0, len(tenant_keys) - max_entries_per_tenant)]:
                del self._entries[k]
        while len(self._entries) > max_entries:
            self._entries.popitem(last=False)

    async def invalidate_collection(self, collection_key: str) -> int:
        keys = [k for k, v in self._entries.items() if v["collection_key"] == collection_key]
        for k in keys:
            del self._entries[k]
        return len(keys)

    async def flush_all(self) -> int:
        count = len(self._entries)
        self._entries.clear()
        return count

    async def stats(self) -> dict[str, Any]:
        self._evict_expired()
        return {"entries": len(self._entries), "backend": "memory"}


class EmbeddedCacheBackend:
    """Persistent SQLite WAL cache backend (LRU + TTL, per-tenant caps, zero pickle).

    Database work runs in a worker thread so cache lookups never block the event loop.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self._conn is not None:
            return

        def _init() -> sqlite3.Connection:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    scope_key TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    collection_key TEXT NOT NULL,
                    embedding_blob BLOB,
                    payload_json TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    last_accessed REAL NOT NULL,
                    PRIMARY KEY (scope_key, normalized_query)
                )
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(semantic_cache)")}
            if "tenant_id" not in cols:
                conn.execute("ALTER TABLE semantic_cache ADD COLUMN tenant_id TEXT NOT NULL DEFAULT ''")
                # last_accessed used to hold monotonic_ns values that do not survive a reboot.
                conn.execute("UPDATE semantic_cache SET last_accessed = 0")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_col ON semantic_cache (collection_key)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_lru ON semantic_cache (last_accessed ASC)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_tenant ON semantic_cache (tenant_id, last_accessed ASC)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_exp ON semantic_cache (expires_at)")
            conn.commit()
            return conn

        async with self._lock:
            self._conn = await asyncio.to_thread(_init)

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    async def _run(self, fn: Any) -> Any:
        if self._conn is None:
            raise RuntimeError("EmbeddedCacheBackend must be initialized before use")
        conn = self._conn
        async with self._lock:

            def _go() -> Any:
                try:
                    out = fn(conn)
                    conn.commit()
                    return out
                except BaseException:
                    conn.rollback()
                    raise

            from anchor.store.embedded import _run_to_completion

            return await _run_to_completion(_go)

    async def get_exact(self, scope_key: str, normalized_query: str) -> dict[str, Any] | None:
        def _q(conn: sqlite3.Connection) -> dict[str, Any] | None:
            now = time.time()
            row = conn.execute(
                """
                SELECT payload_json FROM semantic_cache
                WHERE scope_key = ? AND normalized_query = ? AND expires_at > ?
                """,
                (scope_key, normalized_query, now),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE semantic_cache SET last_accessed = ? WHERE scope_key = ? AND normalized_query = ?",
                (now, scope_key, normalized_query),
            )
            return json.loads(row["payload_json"])  # type: ignore[no-any-return]

        return await self._run(_q)  # type: ignore[no-any-return]

    async def list_scope_entries(self, scope_key: str) -> list[dict[str, Any]]:
        def _q(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            return conn.execute(
                """
                SELECT normalized_query, embedding_blob, payload_json
                FROM semantic_cache
                WHERE scope_key = ? AND expires_at > ?
                """,
                (scope_key, time.time()),
            ).fetchall()

        out: list[dict[str, Any]] = []
        for row in await self._run(_q):
            arr = unpack_embedding(row["embedding_blob"])
            out.append(
                {
                    "normalized_query": row["normalized_query"],
                    "embedding": arr.tolist() if arr is not None else None,
                    "payload": json.loads(row["payload_json"]),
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
        blob = pack_embedding(embedding)
        payload_json = json.dumps(payload)

        def _p(conn: sqlite3.Connection) -> None:
            now = time.time()
            conn.execute("DELETE FROM semantic_cache WHERE expires_at <= ?", (now,))
            conn.execute(
                """
                INSERT INTO semantic_cache (
                    scope_key, normalized_query, collection_key, tenant_id,
                    embedding_blob, payload_json, expires_at, last_accessed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope_key, normalized_query) DO UPDATE SET
                    collection_key=excluded.collection_key,
                    tenant_id=excluded.tenant_id,
                    embedding_blob=excluded.embedding_blob,
                    payload_json=excluded.payload_json,
                    expires_at=excluded.expires_at,
                    last_accessed=excluded.last_accessed
                """,
                (scope_key, normalized_query, collection_key, tenant_id, blob, payload_json, now + ttl_s, now),
            )
            if max_entries_per_tenant is not None:
                t_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM semantic_cache WHERE tenant_id = ?", (tenant_id,)
                    ).fetchone()[0]
                )
                if t_count > max_entries_per_tenant:
                    conn.execute(
                        """
                        DELETE FROM semantic_cache WHERE rowid IN (
                            SELECT rowid FROM semantic_cache WHERE tenant_id = ?
                            ORDER BY last_accessed ASC LIMIT ?
                        )
                        """,
                        (tenant_id, t_count - max_entries_per_tenant),
                    )
            total = int(conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0])
            if total > max_entries:
                conn.execute(
                    """
                    DELETE FROM semantic_cache WHERE rowid IN (
                        SELECT rowid FROM semantic_cache ORDER BY last_accessed ASC LIMIT ?
                    )
                    """,
                    (total - max_entries,),
                )

        await self._run(_p)

    async def invalidate_collection(self, collection_key: str) -> int:
        return await self._run(  # type: ignore[no-any-return]
            lambda conn: conn.execute(
                "DELETE FROM semantic_cache WHERE collection_key = ?", (collection_key,)
            ).rowcount
        )

    async def flush_all(self) -> int:
        return await self._run(  # type: ignore[no-any-return]
            lambda conn: conn.execute("DELETE FROM semantic_cache").rowcount
        )

    async def stats(self) -> dict[str, Any]:
        row = await self._run(
            lambda conn: conn.execute(
                "SELECT COUNT(*) AS cnt FROM semantic_cache WHERE expires_at > ?", (time.time(),)
            ).fetchone()
        )
        return {"entries": int(row["cnt"]) if row else 0, "backend": "embedded_sqlite"}


class SemanticCache:
    """Correctness-first semantic cache with strict scope keys and non-cacheability guards."""

    def __init__(
        self,
        *,
        backend: CacheBackend | None = None,
        enabled: bool = True,
        threshold: float = 0.95,
        max_entries: int = 500,
        ttl_s: int = 86400,
        scope: list[str] | None = None,
        max_entries_per_tenant: int | None = None,
    ) -> None:
        self.backend: CacheBackend = backend or InMemoryCacheBackend()
        self.max_entries_per_tenant = max_entries_per_tenant
        self.enabled = enabled
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.scope = scope or ["tenant", "acl"]
        self.hits = 0
        self.misses = 0

    async def get(
        self,
        *,
        principal: Principal,
        collection_id: str,
        collection_version: str,
        index_generation: str,
        query: str,
        query_embedding: list[float] | None,
    ) -> AnswerResponse | None:
        if not self.enabled:
            return None

        scope_key, _ = build_cache_scope_key(
            principal=principal,
            collection_id=collection_id,
            collection_version=collection_version,
            index_generation=index_generation,
            scope=self.scope,
        )
        norm_q = normalize_query(query)
        exact_payload = await self.backend.get_exact(scope_key, norm_q)
        if exact_payload is not None:
            self.hits += 1
            resp = AnswerResponse.model_validate(exact_payload)
            resp.cache_hit = True
            resp.lane = "cache"
            return resp

        if query_embedding is not None:
            entries = await self.backend.list_scope_entries(scope_key)
            candidates = [e for e in entries if e.get("embedding") is not None]
            if candidates:
                import numpy as np

                vecs = [np.asarray(e["embedding"], dtype=np.float32) for e in candidates]
                sims = cosine_similarity_batch(query_embedding, vecs)
                best_idx = max(range(len(sims)), key=lambda i: sims[i])
                if sims[best_idx] >= self.threshold:
                    self.hits += 1
                    resp = AnswerResponse.model_validate(candidates[best_idx]["payload"])
                    resp.cache_hit = True
                    resp.lane = "cache"
                    return resp

        self.misses += 1
        return None

    async def put(
        self,
        *,
        principal: Principal,
        collection_id: str,
        collection_version: str,
        index_generation: str,
        query: str,
        query_embedding: list[float] | None,
        response: AnswerResponse,
    ) -> bool:
        if not self.enabled or not response.flags.is_cacheable():
            return False

        scope_key, collection_key = build_cache_scope_key(
            principal=principal,
            collection_id=collection_id,
            collection_version=collection_version,
            index_generation=index_generation,
            scope=self.scope,
        )
        norm_q = normalize_query(query)
        payload = response.model_dump(mode="json")
        await self.backend.put_entry(
            scope_key=scope_key,
            collection_key=collection_key,
            normalized_query=norm_q,
            embedding=query_embedding,
            payload=payload,
            ttl_s=self.ttl_s,
            max_entries=self.max_entries,
            tenant_id=principal.tenant_id,
            max_entries_per_tenant=self.max_entries_per_tenant,
        )
        return True

    async def invalidate_collection(self, tenant_id: str, collection_id: str) -> int:
        return await self.backend.invalidate_collection(f"{tenant_id}|{collection_id}")

    async def stats(self) -> dict[str, Any]:
        backend_stats = await self.backend.stats()
        total = self.hits + self.misses
        return {
            **backend_stats,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }
