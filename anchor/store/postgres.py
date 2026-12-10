"""PostgreSQL Store adapter: full Store port with FTS, generations, ACL-in-query, and pgvector.

* Sparse retrieval uses a generated ``tsvector`` column with a GIN index (OR semantics, ts_rank).
* Dense retrieval uses ``pgvector`` (HNSW, cosine) when the extension is available. Without it the
  adapter stores ``real[]`` embeddings and ranks ACL-eligible rows client-side with numpy, so the
  adapter also works on managed Postgres offerings without pgvector (at smaller scale).
* Deletions and ACL updates apply to every generation (erasure survives rollback).
* Connections come from ``psycopg_pool`` when installed, else a single lock-guarded connection.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np

from anchor.core.errors import AnchorError, CollectionNotFoundError, GenerationNotFoundError
from anchor.core.errors import ValidationError as AnchorValidationError
from anchor.core.models import (
    ACL,
    ChunkRecord,
    CollectionInfo,
    DocumentRecord,
    DocumentRevision,
    IndexGeneration,
    Principal,
    ScoredChunk,
    new_id,
    utc_now,
)
from anchor.security.acl import is_principal_authorized, validate_metadata_filter
from anchor.store._utils import compute_collection_fingerprint

_EMPTY_FP = compute_collection_fingerprint([])
_TOKEN_RE = re.compile(r"\w+")
_SAFE_META_KEY = re.compile(r"^[A-Za-z0-9_.-]+$")

_CHUNK_COLUMNS = (
    "tenant_id, collection_id, generation_id, chunk_id, document_id, parent_id, position, page, "
    "section_path, text, contextualized_text, display_name, public_url, source_hash, language, "
    "is_parent, metadata_json, visibility, owner_id, allowed_users_json, allowed_roles_json"
)


def build_postgres_acl_sql(principal: Principal, alias: str = "c", *, require_acl: bool = True) -> tuple[str, list[Any]]:
    """Compile parameterized PostgreSQL ACL-in-query predicate using JSONB operators."""
    if not require_acl:
        return "TRUE", []
    clauses = [
        f"{alias}.visibility = 'public'",
        f"{alias}.owner_id = %s",
        f"{alias}.allowed_users_json ? %s",
    ]
    params: list[Any] = [principal.user_id, principal.user_id]
    roles = sorted(set(principal.roles))
    if roles:
        clauses.append(f"{alias}.allowed_roles_json ?| %s")
        params.append(roles)
    return "(" + " OR ".join(clauses) + ")", params


def build_postgres_metadata_sql(
    metadata_filter: dict[str, Any] | None, alias: str = "c"
) -> tuple[str, list[Any]]:
    """Compile a validated metadata equality / membership filter over ``metadata_json``."""
    if not metadata_filter:
        return "TRUE", []
    validate_metadata_filter(metadata_filter)
    clauses: list[str] = []
    params: list[Any] = []
    for key, value in sorted(metadata_filter.items()):
        if not _SAFE_META_KEY.match(key):
            raise AnchorValidationError(f"Unsupported metadata filter key: {key!r}")
        if isinstance(value, list):
            if not value:
                return "FALSE", []
            ors = " OR ".join(f"{alias}.metadata_json -> %s = %s::jsonb" for _ in value)
            clauses.append(f"({ors})")
            for v in value:
                params.extend([key, json.dumps(v)])
        elif value is None:
            clauses.append(f"({alias}.metadata_json -> %s) = 'null'::jsonb")
            params.append(key)
        else:
            clauses.append(f"{alias}.metadata_json -> %s = %s::jsonb")
            params.extend([key, json.dumps(value)])
    return " AND ".join(clauses), params


def build_tsquery(query: str) -> str:
    """OR-combined, injection-safe tsquery text (alphanumeric lexemes only)."""
    seen: list[str] = []
    for tok in _TOKEN_RE.findall(query.casefold()):
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= 24:
            break
    return " | ".join(seen)


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(x):.7g}" for x in vec) + "]"


class PostgresPgvectorStore:
    """Scalable Store adapter targeting PostgreSQL (+ pgvector when available)."""

    def __init__(
        self,
        dsn: str,
        *,
        embedding_dim: int = 384,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
        use_pgvector: bool | None = None,
    ) -> None:
        self.dsn = dsn
        self.embedding_dim = embedding_dim
        self._min_pool = min_pool_size
        self._max_pool = max_pool_size
        self._force_pgvector = use_pgvector
        self.has_pgvector = False
        self._pool: Any = None
        self._single: Any = None
        self._single_lock = asyncio.Lock()

    # ------------------------------------------------------------------ connections

    @asynccontextmanager
    async def _conn(self) -> AsyncIterator[Any]:
        if self._pool is not None:
            async with self._pool.connection() as conn:
                yield conn
            return
        if self._single is None:
            raise RuntimeError("PostgresPgvectorStore must be initialized before use")
        async with self._single_lock:
            try:
                yield self._single
                await self._single.commit()
            except BaseException:
                await self._single.rollback()
                raise

    async def initialize(self) -> None:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise AnchorError(
                "PostgresPgvectorStore requires optional extra 'anchor-rag[postgres]' (psycopg)."
            ) from exc
        if sys.platform == "win32" and isinstance(
            asyncio.get_running_loop(), getattr(asyncio, "ProactorEventLoop", ())
        ):
            raise AnchorError(
                "psycopg async mode cannot use Windows' ProactorEventLoop; run with "
                "asyncio.WindowsSelectorEventLoopPolicy() (e.g. uvicorn --loop asyncio on a selector loop)."
            )
        try:
            from psycopg_pool import AsyncConnectionPool

            self._pool = AsyncConnectionPool(
                self.dsn,
                min_size=self._min_pool,
                max_size=self._max_pool,
                kwargs={"row_factory": dict_row},
                open=False,
            )
            await self._pool.open(wait=True, timeout=30.0)
        except ImportError:
            self._single = await psycopg.AsyncConnection.connect(self.dsn, row_factory=dict_row)
        await self._create_schema()
        await self._synchronize_active_acls()

    async def _synchronize_active_acls(self) -> None:
        async with self._conn() as conn:
            stale = await self._fetchall(
                conn,
                "SELECT old.tenant_id,old.collection_id,old.generation_id FROM anchor_documents old "
                "JOIN anchor_collections col ON col.tenant_id=old.tenant_id AND col.collection_id=old.collection_id "
                "JOIN anchor_documents active ON active.tenant_id=col.tenant_id AND active.collection_id=col.collection_id "
                "AND active.generation_id=col.active_generation_id AND active.document_id=old.document_id "
                "WHERE old.generation_id<>active.generation_id AND (old.visibility IS DISTINCT FROM active.visibility "
                "OR old.owner_id IS DISTINCT FROM active.owner_id OR old.allowed_users_json IS DISTINCT FROM active.allowed_users_json "
                "OR old.allowed_roles_json IS DISTINCT FROM active.allowed_roles_json) "
                "UNION SELECT old.tenant_id,old.collection_id,old.generation_id FROM anchor_chunks old "
                "JOIN anchor_collections col ON col.tenant_id=old.tenant_id AND col.collection_id=old.collection_id "
                "JOIN anchor_chunks active ON active.tenant_id=col.tenant_id AND active.collection_id=col.collection_id "
                "AND active.generation_id=col.active_generation_id AND active.document_id=old.document_id "
                "WHERE old.generation_id<>active.generation_id AND (old.visibility IS DISTINCT FROM active.visibility "
                "OR old.owner_id IS DISTINCT FROM active.owner_id OR old.allowed_users_json IS DISTINCT FROM active.allowed_users_json "
                "OR old.allowed_roles_json IS DISTINCT FROM active.allowed_roles_json)",
            )
            await conn.execute(
                "UPDATE anchor_documents AS old SET visibility=active.visibility, owner_id=active.owner_id, "
                "allowed_users_json=active.allowed_users_json, allowed_roles_json=active.allowed_roles_json "
                "FROM anchor_collections col JOIN anchor_documents active ON active.tenant_id=col.tenant_id "
                "AND active.collection_id=col.collection_id AND active.generation_id=col.active_generation_id "
                "WHERE old.tenant_id=col.tenant_id AND old.collection_id=col.collection_id "
                "AND old.document_id=active.document_id AND old.generation_id<>active.generation_id "
                "AND (old.visibility IS DISTINCT FROM active.visibility OR old.owner_id IS DISTINCT FROM active.owner_id "
                "OR old.allowed_users_json IS DISTINCT FROM active.allowed_users_json "
                "OR old.allowed_roles_json IS DISTINCT FROM active.allowed_roles_json)"
            )
            await conn.execute(
                "UPDATE anchor_chunks AS old SET visibility=active.visibility, owner_id=active.owner_id, "
                "allowed_users_json=active.allowed_users_json, allowed_roles_json=active.allowed_roles_json "
                "FROM anchor_collections col JOIN anchor_chunks active ON active.tenant_id=col.tenant_id "
                "AND active.collection_id=col.collection_id AND active.generation_id=col.active_generation_id "
                "WHERE old.tenant_id=col.tenant_id AND old.collection_id=col.collection_id "
                "AND old.document_id=active.document_id AND old.generation_id<>active.generation_id "
                "AND (old.visibility IS DISTINCT FROM active.visibility OR old.owner_id IS DISTINCT FROM active.owner_id "
                "OR old.allowed_users_json IS DISTINCT FROM active.allowed_users_json "
                "OR old.allowed_roles_json IS DISTINCT FROM active.allowed_roles_json)"
            )
            for row in stale:
                await self._touch(conn, row["tenant_id"], row["collection_id"], row["generation_id"])

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
        if self._single is not None:
            await self._single.close()
            self._single = None

    async def _create_schema(self) -> None:
        async with self._conn() as conn:
            if self._force_pgvector is not False:
                try:
                    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    self.has_pgvector = True
                except Exception:
                    await conn.rollback()
                    if self._force_pgvector:
                        raise
                    self.has_pgvector = False
            emb_type = f"vector({self.embedding_dim})" if self.has_pgvector else "real[]"
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS anchor_collections (
                    tenant_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    active_generation_id TEXT NOT NULL,
                    version_fingerprint TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    calibrated_confidence_threshold DOUBLE PRECISION,
                    grader_failure_policy TEXT,
                    allowed_provider_policies_json JSONB NOT NULL DEFAULT '["local","trusted-cloud"]',
                    config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (tenant_id, collection_id)
                )
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS anchor_generations (
                    generation_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    version_fingerprint TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL,
                    activated_at TIMESTAMPTZ
                )
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS anchor_documents (
                    tenant_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    generation_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    public_url TEXT,
                    content_hash TEXT NOT NULL,
                    mime_type TEXT NOT NULL DEFAULT 'text/plain',
                    language TEXT NOT NULL DEFAULT 'en',
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    visibility TEXT NOT NULL DEFAULT 'restricted',
                    owner_id TEXT,
                    allowed_users_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                    allowed_roles_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                    deleted BOOLEAN NOT NULL DEFAULT FALSE,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (tenant_id, collection_id, generation_id, document_id)
                )
                """
            )
            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS anchor_chunks (
                    tenant_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    generation_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    parent_id TEXT,
                    position INTEGER NOT NULL DEFAULT 0,
                    page INTEGER,
                    section_path TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    contextualized_text TEXT,
                    display_name TEXT NOT NULL,
                    public_url TEXT,
                    source_hash TEXT NOT NULL DEFAULT '',
                    language TEXT NOT NULL DEFAULT 'en',
                    is_parent BOOLEAN NOT NULL DEFAULT FALSE,
                    metadata_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    visibility TEXT NOT NULL DEFAULT 'restricted',
                    owner_id TEXT,
                    allowed_users_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                    allowed_roles_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                    embedding {emb_type},
                    ts_content tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(contextualized_text, text))
                    ) STORED,
                    PRIMARY KEY (tenant_id, collection_id, generation_id, chunk_id)
                )
                """
            )
            for ddl in (
                "CREATE INDEX IF NOT EXISTS anchor_chunks_doc_idx ON anchor_chunks "
                "(tenant_id, collection_id, document_id)",
                "CREATE INDEX IF NOT EXISTS anchor_chunks_ts_idx ON anchor_chunks USING GIN (ts_content)",
                "CREATE INDEX IF NOT EXISTS anchor_documents_src_idx ON anchor_documents "
                "(tenant_id, collection_id, source_uri)",
                "CREATE INDEX IF NOT EXISTS anchor_documents_owner_idx ON anchor_documents "
                "(tenant_id, collection_id, owner_id)",
                "CREATE INDEX IF NOT EXISTS anchor_generations_col_idx ON anchor_generations "
                "(tenant_id, collection_id, created_at DESC)",
            ):
                await conn.execute(ddl)
            if self.has_pgvector:
                await conn.execute(
                    "CREATE INDEX IF NOT EXISTS anchor_chunks_hnsw_idx ON anchor_chunks "
                    "USING hnsw (embedding vector_cosine_ops)"
                )

    # ------------------------------------------------------------------ mappers

    @staticmethod
    def _acl(row: dict[str, Any]) -> ACL:
        return ACL(
            visibility=row["visibility"],
            owner_id=row["owner_id"],
            allowed_users=list(row["allowed_users_json"] or []),
            allowed_roles=list(row["allowed_roles_json"] or []),
        )

    @staticmethod
    def _collection(row: dict[str, Any]) -> CollectionInfo:
        return CollectionInfo(
            tenant_id=row["tenant_id"],
            collection_id=row["collection_id"],
            active_generation_id=row["active_generation_id"],
            version_fingerprint=row["version_fingerprint"],
            chunk_count=row["chunk_count"],
            calibrated_confidence_threshold=row["calibrated_confidence_threshold"],
            grader_failure_policy=row["grader_failure_policy"],
            allowed_provider_policies=list(row["allowed_provider_policies_json"]),
            config_json=dict(row["config_json"] or {}),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _generation(row: dict[str, Any]) -> IndexGeneration:
        return IndexGeneration(
            generation_id=row["generation_id"],
            tenant_id=row["tenant_id"],
            collection_id=row["collection_id"],
            status=row["status"],
            chunk_count=row["chunk_count"],
            version_fingerprint=row["version_fingerprint"],
            created_at=row["created_at"],
            activated_at=row["activated_at"],
        )

    @classmethod
    def _document(cls, row: dict[str, Any]) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            tenant_id=row["tenant_id"],
            collection_id=row["collection_id"],
            generation_id=row["generation_id"],
            source_uri=row["source_uri"],
            display_name=row["display_name"],
            public_url=row["public_url"],
            content_hash=row["content_hash"],
            mime_type=row["mime_type"],
            language=row["language"],
            chunk_count=row["chunk_count"],
            metadata=dict(row["metadata_json"] or {}),
            acl=cls._acl(row),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            deleted=bool(row["deleted"]),
        )

    @classmethod
    def _chunk(cls, row: dict[str, Any]) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            tenant_id=row["tenant_id"],
            collection_id=row["collection_id"],
            generation_id=row["generation_id"],
            document_id=row["document_id"],
            parent_id=row["parent_id"],
            position=row["position"],
            page=row["page"],
            section_path=row["section_path"],
            text=row["text"],
            contextualized_text=row["contextualized_text"],
            display_name=row["display_name"],
            public_url=row["public_url"],
            source_hash=row["source_hash"],
            language=row["language"],
            is_parent=bool(row["is_parent"]),
            metadata=dict(row["metadata_json"] or {}),
            acl=cls._acl(row),
        )

    # ------------------------------------------------------------------ helpers

    @staticmethod
    async def _fetchone(conn: Any, sql: str, params: Any = ()) -> dict[str, Any] | None:
        cur = await conn.execute(sql, params)
        return await cur.fetchone()  # type: ignore[no-any-return]

    @staticmethod
    async def _fetchall(conn: Any, sql: str, params: Any = ()) -> list[dict[str, Any]]:
        cur = await conn.execute(sql, params)
        return list(await cur.fetchall())

    async def _active_gen(self, conn: Any, tenant_id: str, collection_id: str) -> str | None:
        row = await self._fetchone(
            conn,
            "SELECT active_generation_id FROM anchor_collections WHERE tenant_id = %s AND collection_id = %s",
            (tenant_id, collection_id),
        )
        return str(row["active_generation_id"]) if row else None

    async def _touch(self, conn: Any, tenant_id: str, collection_id: str, generation_id: str) -> None:
        row = await self._fetchone(
            conn,
            "SELECT COUNT(*) AS n FROM anchor_chunks WHERE tenant_id = %s AND collection_id = %s "
            "AND generation_id = %s",
            (tenant_id, collection_id, generation_id),
        )
        count = int(row["n"]) if row else 0
        fp = uuid.uuid4().hex[:24] if count else _EMPTY_FP
        await conn.execute(
            "UPDATE anchor_generations SET chunk_count = %s, version_fingerprint = %s WHERE generation_id = %s",
            (count, fp, generation_id),
        )
        await conn.execute(
            """
            UPDATE anchor_collections SET chunk_count = %s, version_fingerprint = %s, updated_at = %s
            WHERE tenant_id = %s AND collection_id = %s AND active_generation_id = %s
            """,
            (count, fp, utc_now(), tenant_id, collection_id, generation_id),
        )

    # ------------------------------------------------------------------ collections

    async def ensure_collection(
        self, tenant_id: str, collection_id: str, *, config_json: dict[str, Any] | None = None
    ) -> CollectionInfo:
        existing = await self.get_collection(tenant_id, collection_id)
        if existing is not None:
            return existing
        gen_id = new_id("gen")
        now = utc_now()
        async with self._conn() as conn:
            cur = await conn.execute(
                """
                INSERT INTO anchor_collections (
                    tenant_id, collection_id, active_generation_id, version_fingerprint,
                    chunk_count, config_json, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, 0, %s::jsonb, %s, %s)
                ON CONFLICT (tenant_id, collection_id) DO NOTHING
                """,
                (tenant_id, collection_id, gen_id, _EMPTY_FP, json.dumps(config_json or {}), now, now),
            )
            if cur.rowcount:
                await conn.execute(
                    """
                    INSERT INTO anchor_generations (
                        generation_id, tenant_id, collection_id, status, chunk_count,
                        version_fingerprint, created_at, activated_at
                    ) VALUES (%s, %s, %s, 'active', 0, %s, %s, %s)
                    """,
                    (gen_id, tenant_id, collection_id, _EMPTY_FP, now, now),
                )
        col = await self.get_collection(tenant_id, collection_id)
        assert col is not None
        return col

    async def get_collection(self, tenant_id: str, collection_id: str) -> CollectionInfo | None:
        async with self._conn() as conn:
            row = await self._fetchone(
                conn,
                "SELECT * FROM anchor_collections WHERE tenant_id = %s AND collection_id = %s",
                (tenant_id, collection_id),
            )
        return self._collection(row) if row else None

    async def list_collections(self, tenant_id: str) -> list[CollectionInfo]:
        async with self._conn() as conn:
            rows = await self._fetchall(
                conn,
                "SELECT * FROM anchor_collections WHERE tenant_id = %s ORDER BY collection_id",
                (tenant_id,),
            )
        return [self._collection(r) for r in rows]

    async def update_collection_settings(
        self, tenant_id: str, collection_id: str, updates: dict[str, Any]
    ) -> CollectionInfo:
        mapping: dict[str, tuple[str, str, Callable[[Any], Any]]] = {
            "calibrated_confidence_threshold": ("calibrated_confidence_threshold", "%s", lambda v: v),
            "grader_failure_policy": ("grader_failure_policy", "%s", lambda v: v),
            "allowed_provider_policies": ("allowed_provider_policies_json", "%s::jsonb", json.dumps),
            "config_json": ("config_json", "%s::jsonb", json.dumps),
        }
        sets = ["updated_at = %s"]
        params: list[Any] = [utc_now()]
        for key, val in updates.items():
            if key in mapping:
                column, placeholder, enc = mapping[key]
                sets.append(f"{column} = {placeholder}")
                params.append(enc(val))
        async with self._conn() as conn:
            cur = await conn.execute(
                f"UPDATE anchor_collections SET {', '.join(sets)} WHERE tenant_id = %s AND collection_id = %s",
                (*params, tenant_id, collection_id),
            )
            if cur.rowcount == 0:
                raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
        col = await self.get_collection(tenant_id, collection_id)
        assert col is not None
        return col

    # ------------------------------------------------------------------ generations

    async def create_generation(self, tenant_id: str, collection_id: str) -> IndexGeneration:
        await self.ensure_collection(tenant_id, collection_id)
        gen_id = new_id("gen")
        async with self._conn() as conn:
            await conn.execute(
                """
                INSERT INTO anchor_generations (
                    generation_id, tenant_id, collection_id, status, chunk_count,
                    version_fingerprint, created_at
                ) VALUES (%s, %s, %s, 'building', 0, %s, %s)
                """,
                (gen_id, tenant_id, collection_id, _EMPTY_FP, utc_now()),
            )
            row = await self._fetchone(
                conn, "SELECT * FROM anchor_generations WHERE generation_id = %s", (gen_id,)
            )
        assert row is not None
        return self._generation(row)

    async def _activate(
        self, conn: Any, tenant_id: str, collection_id: str, generation_id: str,
        expected_collection: CollectionInfo | None = None,
    ) -> None:
        col = await self._fetchone(
            conn, "SELECT * FROM anchor_collections WHERE tenant_id=%s AND collection_id=%s FOR UPDATE",
            (tenant_id, collection_id),
        )
        if col is None:
            raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
        if expected_collection is not None and self._collection(col) != expected_collection:
            raise GenerationNotFoundError("Collection changed during reindex")
        active = col["active_generation_id"]
        gen = await self._fetchone(
            conn,
            "SELECT status FROM anchor_generations WHERE tenant_id = %s AND collection_id = %s AND generation_id = %s",
            (tenant_id, collection_id, generation_id),
        )
        if gen is None:
            raise GenerationNotFoundError(f"Generation not found: {generation_id}")
        if gen["status"] == "failed":
            raise GenerationNotFoundError("Cannot activate a failed generation")
        if gen["status"] == "building":
            rows = await self._fetchall(conn, "SELECT * FROM anchor_documents WHERE tenant_id=%s AND collection_id=%s AND generation_id=%s",
                                        (tenant_id, collection_id, generation_id))
            for row in rows:
                await self._apply_acl(conn, tenant_id, collection_id, row["document_id"], self._acl(row).model_dump())
        now = utc_now()
        if active != generation_id:
            await conn.execute(
                "UPDATE anchor_generations SET status = 'retired' WHERE generation_id = %s", (active,)
            )
        await conn.execute(
            "UPDATE anchor_generations SET status = 'active', activated_at = %s WHERE generation_id = %s",
            (now, generation_id),
        )
        await conn.execute(
            "UPDATE anchor_collections SET active_generation_id = %s, updated_at = %s "
            "WHERE tenant_id = %s AND collection_id = %s",
            (generation_id, now, tenant_id, collection_id),
        )
        await self._touch(conn, tenant_id, collection_id, generation_id)

    async def fail_generation(self, tenant_id: str, collection_id: str, generation_id: str) -> None:
        async with self._conn() as conn:
            await conn.execute(
                "SELECT 1 FROM anchor_collections WHERE tenant_id=%s AND collection_id=%s FOR UPDATE",
                (tenant_id, collection_id),
            )
            await conn.execute("UPDATE anchor_generations SET status='failed' WHERE tenant_id=%s AND collection_id=%s AND generation_id=%s AND status='building'", (tenant_id, collection_id, generation_id))

    async def activate_generation(
        self, tenant_id: str, collection_id: str, generation_id: str,
        *, expected_collection: CollectionInfo | None = None,
    ) -> CollectionInfo:
        async with self._conn() as conn:
            await self._activate(conn, tenant_id, collection_id, generation_id, expected_collection)
        col = await self.get_collection(tenant_id, collection_id)
        assert col is not None
        return col

    async def rollback_generation(
        self, tenant_id: str, collection_id: str, target_generation_id: str | None = None
    ) -> CollectionInfo:
        async with self._conn() as conn:
            await conn.execute(
                "SELECT 1 FROM anchor_collections WHERE tenant_id=%s AND collection_id=%s FOR UPDATE",
                (tenant_id, collection_id),
            )
            target = target_generation_id
            if target is None:
                active = await self._active_gen(conn, tenant_id, collection_id)
                if active is None:
                    raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
                row = await self._fetchone(
                    conn,
                    """
                    SELECT generation_id FROM anchor_generations
                    WHERE tenant_id = %s AND collection_id = %s AND generation_id <> %s
                      AND status = 'retired'
                    ORDER BY COALESCE(activated_at, created_at) DESC, created_at DESC LIMIT 1
                    """,
                    (tenant_id, collection_id, active),
                )
                if row is None:
                    raise GenerationNotFoundError("No retired generation available to roll back to")
                target = str(row["generation_id"])
            if not await self._fetchone(conn, "SELECT 1 FROM anchor_generations WHERE tenant_id=%s AND collection_id=%s AND generation_id=%s AND status='retired' FOR UPDATE", (tenant_id, collection_id, target)):
                raise GenerationNotFoundError("Rollback requires a retired generation")
            await self._activate(conn, tenant_id, collection_id, target)
        col = await self.get_collection(tenant_id, collection_id)
        assert col is not None
        return col

    async def list_generations(self, tenant_id: str, collection_id: str) -> list[IndexGeneration]:
        async with self._conn() as conn:
            rows = await self._fetchall(
                conn,
                "SELECT * FROM anchor_generations WHERE tenant_id = %s AND collection_id = %s "
                "ORDER BY created_at DESC",
                (tenant_id, collection_id),
            )
        return [self._generation(r) for r in rows]

    async def purge_generations(
        self, tenant_id: str, collection_id: str, *, keep_retired: int = 1
    ) -> int:
        async with self._conn() as conn:
            await conn.execute(
                "SELECT 1 FROM anchor_collections WHERE tenant_id=%s AND collection_id=%s FOR UPDATE",
                (tenant_id, collection_id),
            )
            rows = await self._fetchall(
                conn,
                """
                SELECT generation_id FROM anchor_generations
                WHERE tenant_id = %s AND collection_id = %s AND status IN ('retired', 'failed')
                ORDER BY COALESCE(activated_at, created_at) DESC, created_at DESC
                """,
                (tenant_id, collection_id),
            )
            victims = [str(r["generation_id"]) for r in rows[max(0, keep_retired) :]]
            for gen_id in victims:
                for table in ("anchor_chunks", "anchor_documents"):
                    await conn.execute(
                        f"DELETE FROM {table} WHERE tenant_id = %s AND collection_id = %s AND generation_id = %s",
                        (tenant_id, collection_id, gen_id),
                    )
                await conn.execute("DELETE FROM anchor_generations WHERE generation_id = %s", (gen_id,))
        return len(victims)

    # ------------------------------------------------------------------ documents

    async def upsert_document_and_chunks(
        self,
        document: DocumentRecord,
        chunks: list[ChunkRecord],
        *,
        generation_id: str | None = None,
        expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> tuple[int, int]:
        col = await self.ensure_collection(document.tenant_id, document.collection_id)
        gen_id = generation_id or document.generation_id or col.active_generation_id
        t_id, c_id, d_id = document.tenant_id, document.collection_id, document.document_id
        now = utc_now()
        emb_cast = "%s::vector" if self.has_pgvector else "%s::real[]"
        async with self._conn() as conn:
            await self._check_write(conn, t_id, c_id, d_id, expected_owner, expected_revision)
            gen = await self._fetchone(conn,
                "SELECT status FROM anchor_generations WHERE tenant_id=%s AND collection_id=%s AND generation_id=%s FOR UPDATE",
                (t_id, c_id, gen_id))
            if gen is None or gen["status"] not in {"active", "building"}:
                raise GenerationNotFoundError("Writes require an active or building generation")
            if gen_id == await self._active_gen(conn, t_id, c_id):
                await self._apply_acl(conn, t_id, c_id, d_id, document.acl.model_dump())
            elif expected_owner is not None or expected_revision is not None:
                raise GenerationNotFoundError("Active generation changed during ingestion")
            await conn.execute(
                "DELETE FROM anchor_chunks WHERE tenant_id = %s AND collection_id = %s "
                "AND generation_id = %s AND document_id = %s",
                (t_id, c_id, gen_id, d_id),
            )
            await conn.execute(
                """
                INSERT INTO anchor_documents (
                    tenant_id, collection_id, generation_id, document_id, source_uri, display_name,
                    public_url, content_hash, mime_type, language, chunk_count, metadata_json,
                    visibility, owner_id, allowed_users_json, allowed_roles_json, deleted,
                    created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s,
                          %s::jsonb, %s::jsonb, FALSE, %s, %s)
                ON CONFLICT (tenant_id, collection_id, generation_id, document_id) DO UPDATE SET
                    source_uri = excluded.source_uri, display_name = excluded.display_name,
                    public_url = excluded.public_url, content_hash = excluded.content_hash,
                    mime_type = excluded.mime_type, language = excluded.language,
                    chunk_count = excluded.chunk_count, metadata_json = excluded.metadata_json,
                    visibility = excluded.visibility, owner_id = excluded.owner_id,
                    allowed_users_json = excluded.allowed_users_json,
                    allowed_roles_json = excluded.allowed_roles_json, deleted = FALSE,
                    updated_at = excluded.updated_at
                """,
                (
                    t_id, c_id, gen_id, d_id, document.source_uri, document.display_name,
                    document.public_url, document.content_hash, document.mime_type,
                    document.language, len(chunks), json.dumps(document.metadata),
                    document.acl.visibility, document.acl.owner_id,
                    json.dumps(document.acl.allowed_users), json.dumps(document.acl.allowed_roles),
                    document.created_at, now,
                ),
            )
            rows = []
            for c in chunks:
                emb: Any = None
                if c.embedding is not None:
                    emb = _vec_literal(c.embedding) if self.has_pgvector else [float(x) for x in c.embedding]
                rows.append(
                    (
                        t_id, c_id, gen_id, c.chunk_id, d_id, c.parent_id, c.position, c.page,
                        c.section_path, c.text, c.contextualized_text, c.display_name, c.public_url,
                        c.source_hash, c.language, c.is_parent, json.dumps(c.metadata),
                        c.acl.visibility, c.acl.owner_id, json.dumps(c.acl.allowed_users),
                        json.dumps(c.acl.allowed_roles), emb,
                    )
                )
            if rows:
                async with conn.cursor() as cur:
                    await cur.executemany(
                        f"""
                        INSERT INTO anchor_chunks ({_CHUNK_COLUMNS}, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                                %s::jsonb, %s, %s, %s::jsonb, %s::jsonb, {emb_cast})
                        ON CONFLICT (tenant_id, collection_id, generation_id, chunk_id) DO NOTHING
                        """,
                        rows,
                    )
            await self._touch(conn, t_id, c_id, gen_id)
        return len(chunks), 0

    async def get_existing_chunk_hashes(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> dict[str, str]:
        async with self._conn() as conn:
            rows = await self._fetchall(
                conn,
                "SELECT chunk_id, source_hash FROM anchor_chunks WHERE tenant_id = %s "
                "AND collection_id = %s AND generation_id = %s",
                (tenant_id, collection_id, generation_id),
            )
        return {r["chunk_id"]: r["source_hash"] for r in rows}

    async def get_document(
        self, tenant_id: str, collection_id: str, document_id: str
    ) -> DocumentRecord | None:
        async with self._conn() as conn:
            gen = await self._active_gen(conn, tenant_id, collection_id)
            if gen is None:
                return None
            row = await self._fetchone(
                conn,
                "SELECT * FROM anchor_documents WHERE tenant_id = %s AND collection_id = %s "
                "AND generation_id = %s AND document_id = %s AND NOT deleted",
                (tenant_id, collection_id, gen, document_id),
            )
        return self._document(row) if row else None

    async def get_document_chunks(
        self,
        tenant_id: str,
        collection_id: str,
        document_id: str,
        *,
        generation_id: str | None = None,
    ) -> list[ChunkRecord]:
        async with self._conn() as conn:
            gen = generation_id or await self._active_gen(conn, tenant_id, collection_id)
            if gen is None:
                return []
            rows = await self._fetchall(
                conn,
                f"SELECT {_CHUNK_COLUMNS} FROM anchor_chunks WHERE tenant_id = %s AND collection_id = %s "
                "AND generation_id = %s AND document_id = %s ORDER BY is_parent DESC, position, chunk_id",
                (tenant_id, collection_id, gen, document_id),
            )
        return [self._chunk(r) for r in rows]

    async def list_documents(
        self, tenant_id: str, collection_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[DocumentRecord]:
        async with self._conn() as conn:
            gen = await self._active_gen(conn, tenant_id, collection_id)
            if gen is None:
                return []
            rows = await self._fetchall(
                conn,
                "SELECT * FROM anchor_documents WHERE tenant_id = %s AND collection_id = %s "
                "AND generation_id = %s AND NOT deleted ORDER BY created_at DESC, document_id "
                "LIMIT %s OFFSET %s",
                (tenant_id, collection_id, gen, limit, offset),
            )
        return [self._document(r) for r in rows]

    async def _delete_where(self, tenant_id: str, collection_id: str, column: str, value: str, expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> int:
        assert column in {"document_id", "source_uri", "owner_id"}
        async with self._conn() as conn:
            await self._check_write(conn, tenant_id, collection_id, value, expected_owner, expected_revision)
            rows = await self._fetchall(
                conn,
                f"SELECT generation_id, document_id FROM anchor_documents WHERE tenant_id = %s "
                f"AND collection_id = %s AND {column} = %s",
                (tenant_id, collection_id, value),
            )
            if not rows:
                return 0
            for r in rows:
                for table in ("anchor_chunks", "anchor_documents"):
                    await conn.execute(
                        f"DELETE FROM {table} WHERE tenant_id = %s AND collection_id = %s "
                        "AND generation_id = %s AND document_id = %s",
                        (tenant_id, collection_id, r["generation_id"], r["document_id"]),
                    )
            for gen in {str(r["generation_id"]) for r in rows}:
                await self._touch(conn, tenant_id, collection_id, gen)
        return len({r["document_id"] for r in rows})

    async def delete_document(self, tenant_id: str, collection_id: str, document_id: str, *, expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> int:
        return await self._delete_where(tenant_id, collection_id, "document_id", document_id, expected_owner, expected_revision)

    async def delete_by_source(self, tenant_id: str, collection_id: str, source_uri: str) -> int:
        return await self._delete_where(tenant_id, collection_id, "source_uri", source_uri)

    async def delete_by_owner(self, tenant_id: str, collection_id: str, owner_id: str) -> int:
        return await self._delete_where(tenant_id, collection_id, "owner_id", owner_id)

    async def update_document_acl(
        self, tenant_id: str, collection_id: str, document_id: str, acl: dict[str, Any], *, expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> bool:
        async with self._conn() as conn:
            await self._check_write(conn, tenant_id, collection_id, document_id, expected_owner, expected_revision)
            return await self._apply_acl(conn, tenant_id, collection_id, document_id, acl)

    async def _check_write(self, conn: Any, tenant_id: str, collection_id: str, document_id: str, expected_owner: str | None,
        expected_revision: DocumentRevision | None = None,
    ) -> None:
        from anchor.core.errors import AuthorizationError, DocumentConflictError

        await conn.execute("SELECT 1 FROM anchor_collections WHERE tenant_id=%s AND collection_id=%s FOR UPDATE",
                           (tenant_id, collection_id))
        if expected_owner is not None and await self._fetchall(
            conn, "SELECT 1 FROM anchor_documents WHERE tenant_id=%s AND collection_id=%s AND document_id=%s "
            "AND owner_id IS DISTINCT FROM %s LIMIT 1", (tenant_id, collection_id, document_id, expected_owner)
        ):
            raise AuthorizationError("Document ownership changed")

        if expected_revision is not None:
            row = await self._fetchone(
                conn, "SELECT d.* FROM anchor_documents d JOIN anchor_collections c "
                "ON c.tenant_id=d.tenant_id AND c.collection_id=d.collection_id "
                "AND c.active_generation_id=d.generation_id "
                "WHERE d.tenant_id=%s AND d.collection_id=%s AND d.document_id=%s AND NOT d.deleted",
                (tenant_id, collection_id, document_id),
            )
            revision = self._document(row).revision if row else "absent"
            if revision != expected_revision:
                raise DocumentConflictError("Document changed during the request")

    async def _apply_acl(self, conn: Any, tenant_id: str, collection_id: str, document_id: str, acl: dict[str, Any]) -> bool:
        parsed = ACL.model_validate(acl)
        vals = (
            parsed.visibility,
            parsed.owner_id,
            json.dumps(parsed.allowed_users),
            json.dumps(parsed.allowed_roles),
        )
        gens = await self._fetchall(
            conn,
            "SELECT generation_id FROM anchor_documents WHERE tenant_id = %s AND collection_id = %s "
            "AND document_id = %s",
            (tenant_id, collection_id, document_id),
        )
        if not gens:
            return False
        await conn.execute(
            "UPDATE anchor_documents SET visibility = %s, owner_id = %s, allowed_users_json = %s::jsonb, "
            "allowed_roles_json = %s::jsonb, updated_at = %s WHERE tenant_id = %s AND collection_id = %s "
            "AND document_id = %s",
            (*vals, utc_now(), tenant_id, collection_id, document_id),
        )
        await conn.execute(
            "UPDATE anchor_chunks SET visibility = %s, owner_id = %s, allowed_users_json = %s::jsonb, "
            "allowed_roles_json = %s::jsonb WHERE tenant_id = %s AND collection_id = %s "
            "AND document_id = %s",
            (*vals, tenant_id, collection_id, document_id),
        )
        for g in {str(r["generation_id"]) for r in gens}:
            await self._touch(conn, tenant_id, collection_id, g)
        return True

    async def reset_collection(self, tenant_id: str, collection_id: str) -> None:
        async with self._conn() as conn:
            for table in ("anchor_chunks", "anchor_documents"):
                await conn.execute(
                    f"DELETE FROM {table} WHERE tenant_id = %s AND collection_id = %s",
                    (tenant_id, collection_id),
                )
            gen = await self._active_gen(conn, tenant_id, collection_id)
            if gen is not None:
                await conn.execute(
                    "DELETE FROM anchor_generations WHERE tenant_id = %s AND collection_id = %s "
                    "AND generation_id <> %s",
                    (tenant_id, collection_id, gen),
                )
                await self._touch(conn, tenant_id, collection_id, gen)

    # ------------------------------------------------------------------ retrieval

    async def search_sparse(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        query: str,
        principal: Principal,
        top_k: int = 20,
        metadata_filter: dict[str, Any] | None = None,
        require_acl: bool = True,
        generation_id: str | None = None,
    ) -> list[ScoredChunk]:
        tsq = build_tsquery(query)
        if not tsq:
            return []
        acl_sql, acl_params = build_postgres_acl_sql(principal, alias="c", require_acl=require_acl)
        meta_sql, meta_params = build_postgres_metadata_sql(metadata_filter, alias="c")
        async with self._conn() as conn:
            gen = generation_id or await self._active_gen(conn, tenant_id, collection_id)
            if gen is None:
                return []
            rows = await self._fetchall(
                conn,
                f"""
                SELECT {", ".join("c." + col.strip() for col in _CHUNK_COLUMNS.split(","))},
                       ts_rank(c.ts_content, to_tsquery('english', %s)) AS rank_score
                FROM anchor_chunks c
                WHERE c.tenant_id = %s AND c.collection_id = %s AND c.generation_id = %s
                  AND NOT c.is_parent
                  AND c.ts_content @@ to_tsquery('english', %s)
                  AND {acl_sql} AND {meta_sql}
                ORDER BY rank_score DESC, c.chunk_id ASC
                LIMIT %s
                """,
                (tsq, tenant_id, collection_id, gen, tsq, *acl_params, *meta_params, top_k),
            )
        out: list[ScoredChunk] = []
        for rank, r in enumerate(rows, start=1):
            chunk = self._chunk(r)
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            score = float(r["rank_score"])
            out.append(
                ScoredChunk(
                    chunk=chunk,
                    sparse_score=score,
                    sparse_rank=rank,
                    why={"sparse_ts_rank": round(score, 4), "sparse_rank": rank},
                )
            )
        return out

    async def search_dense(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        query_embedding: list[float],
        principal: Principal,
        top_k: int = 20,
        metadata_filter: dict[str, Any] | None = None,
        require_acl: bool = True,
        generation_id: str | None = None,
    ) -> list[ScoredChunk]:
        if not query_embedding or (
            self.has_pgvector and len(query_embedding) != self.embedding_dim
        ):
            return []
        acl_sql, acl_params = build_postgres_acl_sql(principal, alias="c", require_acl=require_acl)
        meta_sql, meta_params = build_postgres_metadata_sql(metadata_filter, alias="c")
        cols = ", ".join("c." + col.strip() for col in _CHUNK_COLUMNS.split(","))
        async with self._conn() as conn:
            gen = generation_id or await self._active_gen(conn, tenant_id, collection_id)
            if gen is None:
                return []
            if self.has_pgvector:
                vec = _vec_literal(query_embedding)
                rows = await self._fetchall(
                    conn,
                    f"""
                    SELECT {cols}, 1 - (c.embedding <=> %s::vector) AS cosine_score
                    FROM anchor_chunks c
                    WHERE c.tenant_id = %s AND c.collection_id = %s AND c.generation_id = %s
                      AND NOT c.is_parent AND c.embedding IS NOT NULL
                      AND {acl_sql} AND {meta_sql}
                    ORDER BY c.embedding <=> %s::vector ASC, c.chunk_id ASC
                    LIMIT %s
                    """,
                    (vec, tenant_id, collection_id, gen, *acl_params, *meta_params, vec, top_k),
                )
                scored = [(float(r["cosine_score"]), r) for r in rows]
            else:
                rows = await self._fetchall(
                    conn,
                    f"""
                    SELECT {cols}, c.embedding FROM anchor_chunks c
                    WHERE c.tenant_id = %s AND c.collection_id = %s AND c.generation_id = %s
                      AND NOT c.is_parent AND c.embedding IS NOT NULL
                      AND {acl_sql} AND {meta_sql}
                    """,
                    (tenant_id, collection_id, gen, *acl_params, *meta_params),
                )
                q = np.asarray(query_embedding, dtype=np.float32)
                qn = float(np.linalg.norm(q)) or 1.0
                candidates = [r for r in rows if len(r["embedding"] or []) == q.shape[0]]
                if not candidates:
                    return []
                mat = np.asarray([r["embedding"] for r in candidates], dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1)
                norms[norms == 0.0] = 1.0
                sims = (mat @ q) / (norms * qn)
                scored = sorted(
                    zip(sims.tolist(), candidates, strict=True),
                    key=lambda item: (-item[0], item[1]["chunk_id"]),
                )[:top_k]
        out: list[ScoredChunk] = []
        rank = 0
        for score, r in scored:
            chunk = self._chunk(r)
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            rank += 1
            out.append(
                ScoredChunk(
                    chunk=chunk,
                    dense_score=score,
                    dense_rank=rank,
                    why={"dense_cosine": round(score, 4), "dense_rank": rank},
                )
            )
        return out

    async def get_chunks_by_ids(
        self,
        tenant_id: str,
        collection_id: str,
        chunk_ids: list[str],
        principal: Principal,
        *,
        require_acl: bool = True,
        generation_id: str | None = None,
    ) -> list[ChunkRecord]:
        if not chunk_ids:
            return []
        acl_sql, acl_params = build_postgres_acl_sql(principal, alias="c", require_acl=require_acl)
        async with self._conn() as conn:
            gen = generation_id or await self._active_gen(conn, tenant_id, collection_id)
            if gen is None:
                return []
            rows = await self._fetchall(
                conn,
                f"SELECT {_CHUNK_COLUMNS} FROM anchor_chunks c WHERE c.tenant_id = %s AND "
                f"c.collection_id = %s AND c.generation_id = %s AND c.chunk_id = ANY(%s) AND {acl_sql}",
                (tenant_id, collection_id, gen, list(chunk_ids), *acl_params),
            )
        out = [self._chunk(r) for r in rows]
        return [
            c for c in out
            if not require_acl or is_principal_authorized(principal, c.acl, tenant_id=tenant_id)
        ]

    async def get_sibling_chunks(
        self,
        tenant_id: str,
        collection_id: str,
        document_id: str,
        generation_id: str,
        positions: list[int],
        principal: Principal,
        *,
        require_acl: bool = True,
    ) -> list[ChunkRecord]:
        if not positions:
            return []
        acl_sql, acl_params = build_postgres_acl_sql(principal, alias="c", require_acl=require_acl)
        async with self._conn() as conn:
            rows = await self._fetchall(
                conn,
                f"SELECT {_CHUNK_COLUMNS} FROM anchor_chunks c WHERE c.tenant_id = %s AND "
                f"c.collection_id = %s AND c.generation_id = %s AND c.document_id = %s "
                f"AND c.position = ANY(%s) AND NOT c.is_parent AND {acl_sql} ORDER BY c.position",
                (tenant_id, collection_id, generation_id, document_id, list(positions), *acl_params),
            )
        out = [self._chunk(r) for r in rows]
        return [
            c for c in out
            if not require_acl or is_principal_authorized(principal, c.acl, tenant_id=tenant_id)
        ]
