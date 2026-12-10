"""EmbeddedStore: zero-infra SQLite WAL + FTS5 BM25 + cached float32 dense vector index.

Design notes
------------
* All SQLite work runs in worker threads (``asyncio.to_thread``) so the event loop is never
  blocked by disk I/O or FTS scoring.
* Writes are serialized through a single writer connection; reads use a small pool of WAL
  reader connections and therefore run concurrently with each other and with writes.
* ``chunks_fts.rowid`` mirrors ``chunks.rowid`` so per-document FTS maintenance is an indexed
  rowid lookup instead of a full virtual-table scan.
* Dense search uses a per-generation in-memory float32 matrix (normalized once) keyed by the
  generation's version fingerprint, which changes on every write. That makes the cache safe even
  when several processes share one database file.
* Deletions and ACL updates apply to *every* index generation, so erased or re-permissioned data
  can never resurface through a rollback.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from anchor.core.errors import CollectionNotFoundError, GenerationNotFoundError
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
from anchor.security.acl import (
    compile_sqlite_acl_where,
    compile_sqlite_metadata_where,
    is_principal_authorized,
)
from anchor.store._utils import (
    build_fts5_match_query,
    compute_collection_fingerprint,
    pack_embedding,
)

T = TypeVar("T")

SCHEMA_VERSION = 2
_EMPTY_FINGERPRINT = compute_collection_fingerprint([])


def _new_fingerprint() -> str:
    return uuid.uuid4().hex[:24]


@dataclass
class _VectorIndex:
    """Normalized float32 matrices grouped by embedding dimension for one generation."""

    fingerprint: str
    by_dim: dict[int, tuple[np.ndarray, list[str], dict[str, int]]]


async def _run_to_completion(fn: Callable[[], T]) -> T:
    """Run ``fn`` in a worker thread; if the awaiting task is cancelled, still wait for the thread.

    Releasing a lock or pooled connection while its thread is mid-transaction would let the next
    caller observe (or commit) half-finished work.
    """
    fut = asyncio.get_running_loop().run_in_executor(None, fn)
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        await asyncio.wait({fut})
        raise


class EmbeddedStore:
    """Single-directory embedded SQLite store with FTS5 BM25, float32 vectors, and generations."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        read_pool_size: int = 4,
        vector_cache_size: int = 8,
    ) -> None:
        self.db_path = Path(db_path)
        self._read_pool_size = max(1, read_pool_size)
        self._vector_cache_size = max(1, vector_cache_size)
        self._writer: sqlite3.Connection | None = None
        self._write_lock = asyncio.Lock()
        self._readers: asyncio.Queue[sqlite3.Connection] | None = None
        self._reader_conns: list[sqlite3.Connection] = []
        self._vector_cache: OrderedDict[tuple[str, str, str], _VectorIndex] = OrderedDict()
        self._vector_lock = asyncio.Lock()

    # ------------------------------------------------------------------ lifecycle

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    async def initialize(self) -> None:
        if self._writer is not None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        def _init() -> sqlite3.Connection:
            conn = self._connect()
            self._migrate(conn)
            self._synchronize_active_acls(conn)
            conn.commit()
            return conn

        self._writer = await asyncio.to_thread(_init)
        self._readers = asyncio.Queue()
        for _ in range(self._read_pool_size):
            reader = await asyncio.to_thread(self._connect)
            self._reader_conns.append(reader)
            self._readers.put_nowait(reader)

    async def close(self) -> None:
        async with self._write_lock:
            # Wait for in-flight reads to hand their connections back before closing them.
            if self._readers is not None:
                for _ in range(len(self._reader_conns)):
                    await self._readers.get()
            for conn in self._reader_conns:
                conn.close()
            self._reader_conns.clear()
            self._readers = None
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            self._vector_cache.clear()

    async def _write(self, fn: Callable[..., T], *args: Any) -> T:
        if self._writer is None:
            raise RuntimeError("EmbeddedStore must be initialized before use")
        async with self._write_lock:
            conn = self._writer

            def _run() -> T:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    result = fn(conn, *args)
                    conn.commit()
                    return result
                except BaseException:
                    conn.rollback()
                    raise

            return await _run_to_completion(_run)

    async def _read(self, fn: Callable[..., T], *args: Any) -> T:
        if self._readers is None:
            raise RuntimeError("EmbeddedStore must be initialized before use")
        conn = await self._readers.get()
        try:
            return await _run_to_completion(lambda: fn(conn, *args))
        finally:
            if self._readers is not None:
                self._readers.put_nowait(conn)

    # ------------------------------------------------------------------ schema

    @classmethod
    def _migrate(cls, conn: sqlite3.Connection) -> None:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"Database schema {version} exceeds supported version {SCHEMA_VERSION}")
        cls._create_schema(conn)
        if version < 2:
            # v2: chunks_fts.rowid mirrors chunks.rowid for indexed per-document maintenance.
            conn.execute("DROP TABLE IF EXISTS chunks_fts")
            cls._create_fts(conn)
            conn.execute(
                """
                INSERT INTO chunks_fts (
                    rowid, chunk_id, tenant_id, collection_id, generation_id, searchable_text
                )
                SELECT rowid, chunk_id, tenant_id, collection_id, generation_id,
                       COALESCE(contextualized_text, text)
                FROM chunks WHERE is_parent = 0
                """
            )
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @classmethod
    def _synchronize_active_acls(cls, conn: sqlite3.Connection) -> None:
        stale = conn.execute(
            "SELECT old.tenant_id,old.collection_id,old.generation_id FROM documents old "
            "JOIN collections col ON col.tenant_id=old.tenant_id AND col.collection_id=old.collection_id "
            "JOIN documents active ON active.tenant_id=col.tenant_id AND active.collection_id=col.collection_id "
            "AND active.generation_id=col.active_generation_id AND active.document_id=old.document_id "
            "WHERE old.generation_id<>active.generation_id AND (old.visibility IS NOT active.visibility "
            "OR old.owner_id IS NOT active.owner_id OR old.allowed_users_json IS NOT active.allowed_users_json "
            "OR old.allowed_roles_json IS NOT active.allowed_roles_json) "
            "UNION SELECT old.tenant_id,old.collection_id,old.generation_id FROM chunks old "
            "JOIN collections col ON col.tenant_id=old.tenant_id AND col.collection_id=old.collection_id "
            "JOIN chunks active ON active.tenant_id=col.tenant_id AND active.collection_id=col.collection_id "
            "AND active.generation_id=col.active_generation_id AND active.document_id=old.document_id "
            "WHERE old.generation_id<>active.generation_id AND (old.visibility IS NOT active.visibility "
            "OR old.owner_id IS NOT active.owner_id OR old.allowed_users_json IS NOT active.allowed_users_json "
            "OR old.allowed_roles_json IS NOT active.allowed_roles_json)"
        ).fetchall()
        conn.execute(
            "UPDATE documents AS old SET visibility=active.visibility,owner_id=active.owner_id, "
            "allowed_users_json=active.allowed_users_json,allowed_roles_json=active.allowed_roles_json "
            "FROM collections col JOIN documents active ON active.tenant_id=col.tenant_id "
            "AND active.collection_id=col.collection_id AND active.generation_id=col.active_generation_id "
            "WHERE old.tenant_id=col.tenant_id AND old.collection_id=col.collection_id "
            "AND old.document_id=active.document_id AND old.generation_id<>active.generation_id "
            "AND (old.visibility IS NOT active.visibility OR old.owner_id IS NOT active.owner_id "
            "OR old.allowed_users_json IS NOT active.allowed_users_json "
            "OR old.allowed_roles_json IS NOT active.allowed_roles_json)"
        )
        conn.execute(
            "UPDATE chunks AS old SET visibility=active.visibility,owner_id=active.owner_id, "
            "allowed_users_json=active.allowed_users_json,allowed_roles_json=active.allowed_roles_json "
            "FROM collections col JOIN chunks active ON active.tenant_id=col.tenant_id "
            "AND active.collection_id=col.collection_id AND active.generation_id=col.active_generation_id "
            "WHERE old.tenant_id=col.tenant_id AND old.collection_id=col.collection_id "
            "AND old.document_id=active.document_id AND old.generation_id<>active.generation_id "
            "AND (old.visibility IS NOT active.visibility OR old.owner_id IS NOT active.owner_id "
            "OR old.allowed_users_json IS NOT active.allowed_users_json "
            "OR old.allowed_roles_json IS NOT active.allowed_roles_json)"
        )
        for row in stale:
            cls._touch_generation_sync(conn, row["tenant_id"], row["collection_id"], row["generation_id"])

    @staticmethod
    def _create_fts(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                tenant_id UNINDEXED,
                collection_id UNINDEXED,
                generation_id UNINDEXED,
                searchable_text,
                tokenize = 'unicode61'
            )
            """
        )

    @classmethod
    def _create_schema(cls, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS collections (
                tenant_id TEXT NOT NULL,
                collection_id TEXT NOT NULL,
                active_generation_id TEXT NOT NULL,
                version_fingerprint TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                calibrated_confidence_threshold REAL,
                grader_failure_policy TEXT,
                allowed_provider_policies_json TEXT NOT NULL DEFAULT '["local","trusted-cloud"]',
                config_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (tenant_id, collection_id)
            );

            CREATE TABLE IF NOT EXISTS index_generations (
                generation_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                collection_id TEXT NOT NULL,
                status TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                version_fingerprint TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                activated_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_generations_col
                ON index_generations (tenant_id, collection_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS documents (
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
                metadata_json TEXT NOT NULL DEFAULT '{}',
                visibility TEXT NOT NULL DEFAULT 'restricted',
                owner_id TEXT,
                allowed_users_json TEXT NOT NULL DEFAULT '[]',
                allowed_roles_json TEXT NOT NULL DEFAULT '[]',
                deleted INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (tenant_id, collection_id, generation_id, document_id)
            );

            CREATE INDEX IF NOT EXISTS idx_documents_source
                ON documents (tenant_id, collection_id, source_uri);
            CREATE INDEX IF NOT EXISTS idx_documents_owner
                ON documents (tenant_id, collection_id, owner_id);
            CREATE INDEX IF NOT EXISTS idx_documents_doc
                ON documents (tenant_id, collection_id, document_id);

            CREATE TABLE IF NOT EXISTS chunks (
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
                is_parent INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                visibility TEXT NOT NULL DEFAULT 'restricted',
                owner_id TEXT,
                allowed_users_json TEXT NOT NULL DEFAULT '[]',
                allowed_roles_json TEXT NOT NULL DEFAULT '[]',
                embedding_blob BLOB,
                embedding_dim INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (tenant_id, collection_id, generation_id, chunk_id)
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc
                ON chunks (tenant_id, collection_id, generation_id, document_id);
            """
        )
        cls._create_fts(conn)

    # ------------------------------------------------------------------ row mappers

    @staticmethod
    def _row_to_collection(row: sqlite3.Row) -> CollectionInfo:
        return CollectionInfo(
            tenant_id=row["tenant_id"],
            collection_id=row["collection_id"],
            active_generation_id=row["active_generation_id"],
            version_fingerprint=row["version_fingerprint"],
            chunk_count=row["chunk_count"],
            calibrated_confidence_threshold=row["calibrated_confidence_threshold"],
            grader_failure_policy=row["grader_failure_policy"],
            allowed_provider_policies=json.loads(row["allowed_provider_policies_json"]),
            config_json=json.loads(row["config_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _row_to_generation(row: sqlite3.Row) -> IndexGeneration:
        return IndexGeneration(
            generation_id=row["generation_id"],
            tenant_id=row["tenant_id"],
            collection_id=row["collection_id"],
            status=row["status"],
            chunk_count=row["chunk_count"],
            version_fingerprint=row["version_fingerprint"],
            created_at=datetime.fromisoformat(row["created_at"]),
            activated_at=(
                datetime.fromisoformat(row["activated_at"]) if row["activated_at"] else None
            ),
        )

    @staticmethod
    def _row_acl(row: sqlite3.Row) -> ACL:
        return ACL(
            visibility=row["visibility"],
            owner_id=row["owner_id"],
            allowed_users=json.loads(row["allowed_users_json"]),
            allowed_roles=json.loads(row["allowed_roles_json"]),
        )

    @classmethod
    def _row_to_document(cls, row: sqlite3.Row) -> DocumentRecord:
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
            metadata=json.loads(row["metadata_json"]),
            acl=cls._row_acl(row),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            deleted=bool(row["deleted"]),
        )

    @classmethod
    def _row_to_chunk(cls, row: sqlite3.Row) -> ChunkRecord:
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
            metadata=json.loads(row["metadata_json"]),
            acl=cls._row_acl(row),
        )

    # ------------------------------------------------------------------ sync helpers

    @staticmethod
    def _active_generation_sync(
        conn: sqlite3.Connection, tenant_id: str, collection_id: str
    ) -> str | None:
        row = conn.execute(
            "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
            (tenant_id, collection_id),
        ).fetchone()
        return str(row["active_generation_id"]) if row is not None else None

    @staticmethod
    def _touch_generation_sync(
        conn: sqlite3.Connection, tenant_id: str, collection_id: str, generation_id: str
    ) -> None:
        """Refresh chunk count and rotate the version fingerprint after any mutation."""
        count = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM chunks
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                """,
                (tenant_id, collection_id, generation_id),
            ).fetchone()[0]
        )
        fp = _new_fingerprint() if count else _EMPTY_FINGERPRINT
        conn.execute(
            "UPDATE index_generations SET chunk_count = ?, version_fingerprint = ? WHERE generation_id = ?",
            (count, fp, generation_id),
        )
        conn.execute(
            """
            UPDATE collections SET chunk_count = ?, version_fingerprint = ?, updated_at = ?
            WHERE tenant_id = ? AND collection_id = ? AND active_generation_id = ?
            """,
            (count, fp, utc_now().isoformat(), tenant_id, collection_id, generation_id),
        )

    def _get_collection_sync(
        self, conn: sqlite3.Connection, tenant_id: str, collection_id: str
    ) -> CollectionInfo | None:
        row = conn.execute(
            "SELECT * FROM collections WHERE tenant_id = ? AND collection_id = ?",
            (tenant_id, collection_id),
        ).fetchone()
        return self._row_to_collection(row) if row is not None else None

    def _ensure_collection_sync(
        self,
        conn: sqlite3.Connection,
        tenant_id: str,
        collection_id: str,
        config_json: dict[str, Any] | None = None,
    ) -> CollectionInfo:
        existing = self._get_collection_sync(conn, tenant_id, collection_id)
        if existing is not None:
            return existing
        now = utc_now().isoformat()
        gen_id = new_id("gen")
        conn.execute(
            """
            INSERT INTO index_generations (
                generation_id, tenant_id, collection_id, status,
                chunk_count, version_fingerprint, created_at, activated_at
            ) VALUES (?, ?, ?, 'active', 0, ?, ?, ?)
            """,
            (gen_id, tenant_id, collection_id, _EMPTY_FINGERPRINT, now, now),
        )
        conn.execute(
            """
            INSERT INTO collections (
                tenant_id, collection_id, active_generation_id, version_fingerprint,
                chunk_count, config_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (tenant_id, collection_id, gen_id, _EMPTY_FINGERPRINT, json.dumps(config_json or {}), now, now),
        )
        created = self._get_collection_sync(conn, tenant_id, collection_id)
        assert created is not None
        return created

    @staticmethod
    def _delete_docs_sync(
        conn: sqlite3.Connection,
        tenant_id: str,
        collection_id: str,
        doc_keys: list[tuple[str, str]],
    ) -> int:
        """Delete (generation_id, document_id) pairs and their chunks/FTS rows."""
        if not doc_keys:
            return 0
        touched: set[str] = set()
        for gen_id, doc_id in doc_keys:
            conn.execute(
                """
                DELETE FROM chunks_fts WHERE rowid IN (
                    SELECT rowid FROM chunks
                    WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?
                )
                """,
                (tenant_id, collection_id, gen_id, doc_id),
            )
            conn.execute(
                "DELETE FROM chunks WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?",
                (tenant_id, collection_id, gen_id, doc_id),
            )
            conn.execute(
                "DELETE FROM documents WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?",
                (tenant_id, collection_id, gen_id, doc_id),
            )
            touched.add(gen_id)
        for gen_id in touched:
            EmbeddedStore._touch_generation_sync(conn, tenant_id, collection_id, gen_id)
        return len({doc_id for _, doc_id in doc_keys})

    # ------------------------------------------------------------------ collections

    async def ensure_collection(
        self,
        tenant_id: str,
        collection_id: str,
        *,
        config_json: dict[str, Any] | None = None,
    ) -> CollectionInfo:
        existing = await self.get_collection(tenant_id, collection_id)
        if existing is not None:
            return existing
        return await self._write(self._ensure_collection_sync, tenant_id, collection_id, config_json)

    async def get_collection(self, tenant_id: str, collection_id: str) -> CollectionInfo | None:
        return await self._read(self._get_collection_sync, tenant_id, collection_id)

    async def list_collections(self, tenant_id: str) -> list[CollectionInfo]:
        def _q(conn: sqlite3.Connection) -> list[CollectionInfo]:
            rows = conn.execute(
                "SELECT * FROM collections WHERE tenant_id = ? ORDER BY collection_id ASC",
                (tenant_id,),
            ).fetchall()
            return [self._row_to_collection(r) for r in rows]

        return await self._read(_q)

    async def update_collection_settings(
        self, tenant_id: str, collection_id: str, updates: dict[str, Any]
    ) -> CollectionInfo:
        allowed_map: dict[str, tuple[str, Callable[[Any], Any]]] = {
            "calibrated_confidence_threshold": (
                "calibrated_confidence_threshold",
                lambda v: None if v is None else float(v),
            ),
            "grader_failure_policy": ("grader_failure_policy", lambda v: None if v is None else str(v)),
            "allowed_provider_policies": ("allowed_provider_policies_json", json.dumps),
            "config_json": ("config_json", json.dumps),
        }

        def _u(conn: sqlite3.Connection) -> CollectionInfo:
            if self._get_collection_sync(conn, tenant_id, collection_id) is None:
                raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
            sets: list[str] = ["updated_at = ?"]
            params: list[Any] = [utc_now().isoformat()]
            for key, val in updates.items():
                if key in allowed_map:
                    col_name, encoder = allowed_map[key]
                    sets.append(f"{col_name} = ?")
                    params.append(encoder(val))
            params.extend([tenant_id, collection_id])
            conn.execute(
                f"UPDATE collections SET {', '.join(sets)} WHERE tenant_id = ? AND collection_id = ?",
                params,
            )
            updated = self._get_collection_sync(conn, tenant_id, collection_id)
            assert updated is not None
            return updated

        return await self._write(_u)

    # ------------------------------------------------------------------ generations

    async def create_generation(self, tenant_id: str, collection_id: str) -> IndexGeneration:
        def _c(conn: sqlite3.Connection) -> IndexGeneration:
            self._ensure_collection_sync(conn, tenant_id, collection_id)
            gen_id = new_id("gen")
            conn.execute(
                """
                INSERT INTO index_generations (
                    generation_id, tenant_id, collection_id, status,
                    chunk_count, version_fingerprint, created_at
                ) VALUES (?, ?, ?, 'building', 0, ?, ?)
                """,
                (gen_id, tenant_id, collection_id, _EMPTY_FINGERPRINT, utc_now().isoformat()),
            )
            row = conn.execute(
                "SELECT * FROM index_generations WHERE generation_id = ?", (gen_id,)
            ).fetchone()
            return self._row_to_generation(row)

        return await self._write(_c)

    def _activate_sync(
        self, conn: sqlite3.Connection, tenant_id: str, collection_id: str, generation_id: str,
        expected_collection: CollectionInfo | None = None,
    ) -> CollectionInfo:
        col = self._get_collection_sync(conn, tenant_id, collection_id)
        if col is None:
            raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
        if expected_collection is not None and col != expected_collection:
            raise GenerationNotFoundError("Collection changed during reindex")
        gen_row = conn.execute(
            """
            SELECT * FROM index_generations
            WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
            """,
            (tenant_id, collection_id, generation_id),
        ).fetchone()
        if gen_row is None:
            raise GenerationNotFoundError(f"Generation not found: {generation_id}")
        if gen_row["status"] == "failed":
            raise GenerationNotFoundError("Cannot activate a failed generation")
        if gen_row["status"] == "building":
            for row in conn.execute("SELECT * FROM documents WHERE tenant_id=? AND collection_id=? AND generation_id=?",
                                    (tenant_id, collection_id, generation_id)).fetchall():
                self._apply_acl(conn, tenant_id, collection_id, row["document_id"], self._row_acl(row).model_dump())
        now = utc_now().isoformat()
        if col.active_generation_id != generation_id:
            conn.execute(
                "UPDATE index_generations SET status = 'retired' WHERE generation_id = ?",
                (col.active_generation_id,),
            )
        conn.execute(
            "UPDATE index_generations SET status = 'active', activated_at = ? WHERE generation_id = ?",
            (now, generation_id),
        )
        conn.execute(
            """
            UPDATE collections SET active_generation_id = ?, updated_at = ?
            WHERE tenant_id = ? AND collection_id = ?
            """,
            (generation_id, now, tenant_id, collection_id),
        )
        self._touch_generation_sync(conn, tenant_id, collection_id, generation_id)
        updated = self._get_collection_sync(conn, tenant_id, collection_id)
        assert updated is not None
        return updated

    async def fail_generation(self, tenant_id: str, collection_id: str, generation_id: str) -> None:
        def fail(conn: sqlite3.Connection) -> None:
            conn.execute("UPDATE index_generations SET status='failed' WHERE tenant_id=? AND collection_id=? AND generation_id=? AND status='building'", (tenant_id, collection_id, generation_id))
        await self._write(fail)

    async def activate_generation(
        self, tenant_id: str, collection_id: str, generation_id: str,
        *, expected_collection: CollectionInfo | None = None,
    ) -> CollectionInfo:
        return await self._write(self._activate_sync, tenant_id, collection_id, generation_id, expected_collection)

    async def rollback_generation(
        self, tenant_id: str, collection_id: str, target_generation_id: str | None = None
    ) -> CollectionInfo:
        def _r(conn: sqlite3.Connection) -> CollectionInfo:
            col = self._get_collection_sync(conn, tenant_id, collection_id)
            if col is None:
                raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
            target = target_generation_id
            if target is None:
                prev = conn.execute(
                    """
                    SELECT generation_id FROM index_generations
                    WHERE tenant_id = ? AND collection_id = ?
                      AND generation_id != ? AND status = 'retired'
                    ORDER BY COALESCE(activated_at, created_at) DESC, rowid DESC LIMIT 1
                    """,
                    (tenant_id, collection_id, col.active_generation_id),
                ).fetchone()
                if prev is None:
                    raise GenerationNotFoundError("No retired generation available to roll back to")
                target = str(prev["generation_id"])
            if not conn.execute("SELECT 1 FROM index_generations WHERE tenant_id=? AND collection_id=? AND generation_id=? AND status='retired'", (tenant_id, collection_id, target)).fetchone():
                raise GenerationNotFoundError("Rollback requires a retired generation")
            return self._activate_sync(conn, tenant_id, collection_id, target)

        return await self._write(_r)

    async def list_generations(self, tenant_id: str, collection_id: str) -> list[IndexGeneration]:
        def _q(conn: sqlite3.Connection) -> list[IndexGeneration]:
            rows = conn.execute(
                """
                SELECT * FROM index_generations
                WHERE tenant_id = ? AND collection_id = ?
                ORDER BY created_at DESC
                """,
                (tenant_id, collection_id),
            ).fetchall()
            return [self._row_to_generation(r) for r in rows]

        return await self._read(_q)

    async def purge_generations(
        self, tenant_id: str, collection_id: str, *, keep_retired: int = 1
    ) -> int:
        """Physically delete data of retired generations beyond the newest ``keep_retired``."""

        def _p(conn: sqlite3.Connection) -> int:
            rows = conn.execute(
                """
                SELECT generation_id FROM index_generations
                WHERE tenant_id = ? AND collection_id = ? AND status IN ('retired', 'failed')
                ORDER BY COALESCE(activated_at, created_at) DESC, rowid DESC
                """,
                (tenant_id, collection_id),
            ).fetchall()
            victims = [str(r["generation_id"]) for r in rows[max(0, keep_retired) :]]
            for gen_id in victims:
                conn.execute(
                    """
                    DELETE FROM chunks_fts WHERE rowid IN (
                        SELECT rowid FROM chunks
                        WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                    )
                    """,
                    (tenant_id, collection_id, gen_id),
                )
                for table in ("chunks", "documents"):
                    conn.execute(
                        f"DELETE FROM {table} WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?",
                        (tenant_id, collection_id, gen_id),
                    )
                conn.execute("DELETE FROM index_generations WHERE generation_id = ?", (gen_id,))
            return len(victims)

        return await self._write(_p)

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
        def _u(conn: sqlite3.Connection) -> tuple[int, int]:
            col = self._ensure_collection_sync(conn, document.tenant_id, document.collection_id)
            gen_id = generation_id or document.generation_id or col.active_generation_id
            t_id, c_id, d_id = document.tenant_id, document.collection_id, document.document_id
            self._check_write(conn, t_id, c_id, d_id, expected_owner, expected_revision)
            gen = conn.execute("SELECT status FROM index_generations WHERE tenant_id=? AND collection_id=? AND generation_id=?",
                               (t_id, c_id, gen_id)).fetchone()
            if gen is None or gen["status"] not in {"active", "building"}:
                raise GenerationNotFoundError("Writes require an active or building generation")
            if gen_id == col.active_generation_id:
                self._apply_acl(conn, t_id, c_id, d_id, document.acl.model_dump())
            elif expected_owner is not None or expected_revision is not None:
                raise GenerationNotFoundError("Active generation changed during ingestion")
            conn.execute(
                """
                DELETE FROM chunks_fts WHERE rowid IN (
                    SELECT rowid FROM chunks
                    WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?
                )
                """,
                (t_id, c_id, gen_id, d_id),
            )
            conn.execute(
                "DELETE FROM chunks WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?",
                (t_id, c_id, gen_id, d_id),
            )
            now = utc_now().isoformat()
            conn.execute(
                """
                INSERT INTO documents (
                    tenant_id, collection_id, generation_id, document_id, source_uri,
                    display_name, public_url, content_hash, mime_type, language,
                    chunk_count, metadata_json, visibility, owner_id,
                    allowed_users_json, allowed_roles_json, deleted, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(tenant_id, collection_id, generation_id, document_id) DO UPDATE SET
                    source_uri=excluded.source_uri,
                    display_name=excluded.display_name,
                    public_url=excluded.public_url,
                    content_hash=excluded.content_hash,
                    mime_type=excluded.mime_type,
                    language=excluded.language,
                    chunk_count=excluded.chunk_count,
                    metadata_json=excluded.metadata_json,
                    visibility=excluded.visibility,
                    owner_id=excluded.owner_id,
                    allowed_users_json=excluded.allowed_users_json,
                    allowed_roles_json=excluded.allowed_roles_json,
                    deleted=0,
                    updated_at=excluded.updated_at
                """,
                (
                    t_id,
                    c_id,
                    gen_id,
                    d_id,
                    document.source_uri,
                    document.display_name,
                    document.public_url,
                    document.content_hash,
                    document.mime_type,
                    document.language,
                    len(chunks),
                    json.dumps(document.metadata),
                    document.acl.visibility,
                    document.acl.owner_id,
                    json.dumps(document.acl.allowed_users),
                    json.dumps(document.acl.allowed_roles),
                    document.created_at.isoformat(),
                    now,
                ),
            )
            for chunk in chunks:
                cur = conn.execute(
                    """
                    INSERT INTO chunks (
                        tenant_id, collection_id, generation_id, chunk_id, document_id,
                        parent_id, position, page, section_path, text, contextualized_text,
                        display_name, public_url, source_hash, language, is_parent,
                        metadata_json, visibility, owner_id, allowed_users_json,
                        allowed_roles_json, embedding_blob, embedding_dim
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, collection_id, generation_id, chunk_id) DO NOTHING
                    """,
                    (
                        t_id,
                        c_id,
                        gen_id,
                        chunk.chunk_id,
                        d_id,
                        chunk.parent_id,
                        chunk.position,
                        chunk.page,
                        chunk.section_path,
                        chunk.text,
                        chunk.contextualized_text,
                        chunk.display_name,
                        chunk.public_url,
                        chunk.source_hash,
                        chunk.language,
                        1 if chunk.is_parent else 0,
                        json.dumps(chunk.metadata),
                        chunk.acl.visibility,
                        chunk.acl.owner_id,
                        json.dumps(chunk.acl.allowed_users),
                        json.dumps(chunk.acl.allowed_roles),
                        pack_embedding(chunk.embedding),
                        len(chunk.embedding) if chunk.embedding is not None else 0,
                    ),
                )
                if not chunk.is_parent and cur.rowcount:
                    conn.execute(
                        """
                        INSERT INTO chunks_fts (
                            rowid, chunk_id, tenant_id, collection_id, generation_id, searchable_text
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (cur.lastrowid, chunk.chunk_id, t_id, c_id, gen_id, chunk.searchable_text),
                    )
            self._touch_generation_sync(conn, t_id, c_id, gen_id)
            return len(chunks), 0

        return await self._write(_u)

    async def get_existing_chunk_hashes(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> dict[str, str]:
        def _q(conn: sqlite3.Connection) -> dict[str, str]:
            rows = conn.execute(
                """
                SELECT chunk_id, source_hash FROM chunks
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                """,
                (tenant_id, collection_id, generation_id),
            ).fetchall()
            return {r["chunk_id"]: r["source_hash"] for r in rows}

        return await self._read(_q)

    async def get_document(
        self, tenant_id: str, collection_id: str, document_id: str
    ) -> DocumentRecord | None:
        def _q(conn: sqlite3.Connection) -> DocumentRecord | None:
            gen_id = self._active_generation_sync(conn, tenant_id, collection_id)
            if gen_id is None:
                return None
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                  AND document_id = ? AND deleted = 0
                """,
                (tenant_id, collection_id, gen_id, document_id),
            ).fetchone()
            return self._row_to_document(row) if row is not None else None

        return await self._read(_q)

    async def get_document_chunks(
        self,
        tenant_id: str,
        collection_id: str,
        document_id: str,
        *,
        generation_id: str | None = None,
    ) -> list[ChunkRecord]:
        """Return every chunk of one document (no ACL filter: callers authorize the document)."""

        def _q(conn: sqlite3.Connection) -> list[ChunkRecord]:
            gen_id = generation_id or self._active_generation_sync(conn, tenant_id, collection_id)
            if gen_id is None:
                return []
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?
                ORDER BY is_parent DESC, position ASC, chunk_id ASC
                """,
                (tenant_id, collection_id, gen_id, document_id),
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

        return await self._read(_q)

    async def list_documents(
        self, tenant_id: str, collection_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[DocumentRecord]:
        def _q(conn: sqlite3.Connection) -> list[DocumentRecord]:
            gen_id = self._active_generation_sync(conn, tenant_id, collection_id)
            if gen_id is None:
                return []
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND deleted = 0
                ORDER BY created_at DESC, document_id ASC LIMIT ? OFFSET ?
                """,
                (tenant_id, collection_id, gen_id, limit, offset),
            ).fetchall()
            return [self._row_to_document(r) for r in rows]

        return await self._read(_q)

    async def _delete_where(
        self, tenant_id: str, collection_id: str, column: str, value: str, expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> int:
        assert column in {"document_id", "source_uri", "owner_id"}

        def _d(conn: sqlite3.Connection) -> int:
            self._check_write(conn, tenant_id, collection_id, value, expected_owner, expected_revision)
            rows = conn.execute(
                f"""
                SELECT generation_id, document_id FROM documents
                WHERE tenant_id = ? AND collection_id = ? AND {column} = ?
                """,
                (tenant_id, collection_id, value),
            ).fetchall()
            keys = [(str(r["generation_id"]), str(r["document_id"])) for r in rows]
            return self._delete_docs_sync(conn, tenant_id, collection_id, keys)

        return await self._write(_d)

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
        def _u(conn: sqlite3.Connection) -> bool:
            self._check_write(conn, tenant_id, collection_id, document_id, expected_owner, expected_revision)
            return self._apply_acl(conn, tenant_id, collection_id, document_id, acl)
        return await self._write(_u)

    @staticmethod
    def _check_write(conn: sqlite3.Connection, tenant_id: str, collection_id: str, document_id: str, expected_owner: str | None,
        expected_revision: DocumentRevision | None = None,
    ) -> None:
        from anchor.core.errors import AuthorizationError, DocumentConflictError

        if expected_owner is not None and conn.execute(
            "SELECT 1 FROM documents WHERE tenant_id=? AND collection_id=? AND document_id=? AND owner_id IS NOT ? LIMIT 1",
            (tenant_id, collection_id, document_id, expected_owner)
        ).fetchone():
            raise AuthorizationError("Document ownership changed")

        if expected_revision is not None:
            row = conn.execute(
                "SELECT d.* FROM documents d JOIN collections c "
                "ON c.tenant_id=d.tenant_id AND c.collection_id=d.collection_id "
                "AND c.active_generation_id=d.generation_id "
                "WHERE d.tenant_id=? AND d.collection_id=? AND d.document_id=? AND NOT d.deleted",
                (tenant_id, collection_id, document_id),
            ).fetchone()
            revision = EmbeddedStore._row_to_document(row).revision if row else "absent"
            if revision != expected_revision:
                raise DocumentConflictError("Document changed during the request")

    def _apply_acl(self, conn: sqlite3.Connection, tenant_id: str, collection_id: str, document_id: str, acl: dict[str, Any]) -> bool:
        parsed = ACL.model_validate(acl)
        params = (
            parsed.visibility,
            parsed.owner_id,
            json.dumps(parsed.allowed_users),
            json.dumps(parsed.allowed_roles),
        )

        gens = [
            str(r["generation_id"])
            for r in conn.execute(
                """
                SELECT generation_id FROM documents
                WHERE tenant_id = ? AND collection_id = ? AND document_id = ?
                """,
                (tenant_id, collection_id, document_id),
            ).fetchall()
        ]
        if not gens:
            return False
        now = utc_now().isoformat()
        conn.execute(
            """
            UPDATE documents
            SET visibility = ?, owner_id = ?, allowed_users_json = ?,
                allowed_roles_json = ?, updated_at = ?
            WHERE tenant_id = ? AND collection_id = ? AND document_id = ?
            """,
            (*params, now, tenant_id, collection_id, document_id),
        )
        conn.execute(
            """
            UPDATE chunks
            SET visibility = ?, owner_id = ?, allowed_users_json = ?, allowed_roles_json = ?
            WHERE tenant_id = ? AND collection_id = ? AND document_id = ?
            """,
            (*params, tenant_id, collection_id, document_id),
        )
        for gen_id in gens:
            self._touch_generation_sync(conn, tenant_id, collection_id, gen_id)
        return True

    async def reset_collection(self, tenant_id: str, collection_id: str) -> None:
        def _r(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                DELETE FROM chunks_fts WHERE rowid IN (
                    SELECT rowid FROM chunks WHERE tenant_id = ? AND collection_id = ?
                )
                """,
                (tenant_id, collection_id),
            )
            conn.execute(
                "DELETE FROM chunks WHERE tenant_id = ? AND collection_id = ?", (tenant_id, collection_id)
            )
            conn.execute(
                "DELETE FROM documents WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            )
            gen_id = self._active_generation_sync(conn, tenant_id, collection_id)
            if gen_id is not None:
                conn.execute(
                    """
                    DELETE FROM index_generations
                    WHERE tenant_id = ? AND collection_id = ? AND generation_id != ?
                    """,
                    (tenant_id, collection_id, gen_id),
                )
                self._touch_generation_sync(conn, tenant_id, collection_id, gen_id)

        await self._write(_r)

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
        match_expr = build_fts5_match_query(query)
        if not match_expr:
            return []
        acl_sql, acl_params = compile_sqlite_acl_where(principal, alias="c", require_acl=require_acl)
        meta_sql, meta_params = compile_sqlite_metadata_where(metadata_filter, alias="c")

        def _q(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            gen_id = generation_id or self._active_generation_sync(conn, tenant_id, collection_id)
            if gen_id is None:
                return []
            sql = f"""
                SELECT c.*, bm25(chunks_fts) AS bm25_score
                FROM chunks_fts
                JOIN chunks c ON c.rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                  AND c.tenant_id = ?
                  AND c.collection_id = ?
                  AND c.generation_id = ?
                  AND c.is_parent = 0
                  AND {acl_sql}
                  AND {meta_sql}
                ORDER BY bm25_score ASC, c.chunk_id ASC
                LIMIT ?
            """
            params = [match_expr, tenant_id, collection_id, gen_id, *acl_params, *meta_params, top_k]
            return conn.execute(sql, params).fetchall()

        rows = await self._read(_q)
        results: list[ScoredChunk] = []
        for rank, row in enumerate(rows, start=1):
            chunk = self._row_to_chunk(row)
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            pos_score = max(0.0, -float(row["bm25_score"]))
            results.append(
                ScoredChunk(
                    chunk=chunk,
                    sparse_score=pos_score,
                    sparse_rank=rank,
                    why={"sparse_bm25": round(pos_score, 4), "sparse_rank": rank},
                )
            )
        return results

    async def _vector_index(
        self, tenant_id: str, collection_id: str, generation_id: str, fingerprint: str
    ) -> _VectorIndex:
        key = (tenant_id, collection_id, generation_id)
        async with self._vector_lock:
            cached = self._vector_cache.get(key)
            if cached is not None and cached.fingerprint == fingerprint:
                self._vector_cache.move_to_end(key)
                return cached

            def _load(conn: sqlite3.Connection) -> _VectorIndex:
                rows = conn.execute(
                    """
                    SELECT chunk_id, embedding_blob, embedding_dim FROM chunks
                    WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                      AND is_parent = 0 AND embedding_blob IS NOT NULL
                    """,
                    (tenant_id, collection_id, generation_id),
                ).fetchall()
                grouped: dict[int, tuple[list[bytes], list[str]]] = {}
                for r in rows:
                    blob = r["embedding_blob"]
                    if not blob:
                        continue
                    dim = len(blob) // 4
                    bucket = grouped.setdefault(dim, ([], []))
                    bucket[0].append(blob)
                    bucket[1].append(str(r["chunk_id"]))
                by_dim: dict[int, tuple[np.ndarray, list[str], dict[str, int]]] = {}
                for dim, (blobs, ids) in grouped.items():
                    mat = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(ids), dim)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    norms[norms == 0.0] = 1.0
                    by_dim[dim] = (
                        np.ascontiguousarray(mat / norms, dtype=np.float32),
                        ids,
                        {cid: i for i, cid in enumerate(ids)},
                    )
                return _VectorIndex(fingerprint=fingerprint, by_dim=by_dim)

            index = await self._read(_load)
            self._vector_cache[key] = index
            self._vector_cache.move_to_end(key)
            while len(self._vector_cache) > self._vector_cache_size:
                self._vector_cache.popitem(last=False)
            return index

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
        if not query_embedding:
            return []
        acl_sql, acl_params = compile_sqlite_acl_where(principal, alias="c", require_acl=require_acl)
        meta_sql, meta_params = compile_sqlite_metadata_where(metadata_filter, alias="c")
        needs_filter = require_acl or bool(metadata_filter)

        def _scope(conn: sqlite3.Connection) -> tuple[str, str, list[str] | None] | None:
            gen_id = generation_id or self._active_generation_sync(conn, tenant_id, collection_id)
            if gen_id is None:
                return None
            fp_row = conn.execute(
                "SELECT version_fingerprint FROM index_generations WHERE generation_id = ?",
                (gen_id,),
            ).fetchone()
            fp = str(fp_row["version_fingerprint"]) if fp_row else ""
            eligible: list[str] | None = None
            if needs_filter:
                eligible = [
                    str(r[0])
                    for r in conn.execute(
                        f"""
                        SELECT c.chunk_id FROM chunks c
                        WHERE c.tenant_id = ? AND c.collection_id = ? AND c.generation_id = ?
                          AND c.is_parent = 0 AND c.embedding_blob IS NOT NULL
                          AND {acl_sql} AND {meta_sql}
                        """,
                        [tenant_id, collection_id, gen_id, *acl_params, *meta_params],
                    ).fetchall()
                ]
            return gen_id, fp, eligible

        scope = await self._read(_scope)
        if scope is None:
            return []
        gen_id, fingerprint, eligible = scope
        if eligible is not None and not eligible:
            return []

        index = await self._vector_index(tenant_id, collection_id, gen_id, fingerprint)
        q = np.asarray(query_embedding, dtype=np.float32)
        entry = index.by_dim.get(int(q.shape[0]))
        if entry is None:
            return []
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        q = q / q_norm
        matrix, ids, pos = entry

        if eligible is not None:
            rows_idx = np.fromiter(
                (pos[cid] for cid in eligible if cid in pos), dtype=np.int64
            )
            if rows_idx.size == 0:
                return []
            sims = matrix[rows_idx] @ q
        else:
            rows_idx = np.arange(len(ids), dtype=np.int64)
            sims = matrix @ q

        k = min(top_k, sims.shape[0])
        if k <= 0:
            return []
        top = np.argpartition(-sims, k - 1)[:k] if k < sims.shape[0] else np.arange(sims.shape[0])
        ranked_pairs = sorted(
            ((float(sims[i]), ids[int(rows_idx[i])]) for i in top),
            key=lambda item: (-item[0], item[1]),
        )
        score_by_id = {cid: score for score, cid in ranked_pairs}
        top_ids = [cid for _, cid in ranked_pairs]

        def _hydrate(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            placeholders = ",".join("?" for _ in top_ids)
            return conn.execute(
                f"""
                SELECT * FROM chunks
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                  AND chunk_id IN ({placeholders})
                """,
                [tenant_id, collection_id, gen_id, *top_ids],
            ).fetchall()

        chunk_by_id = {str(r["chunk_id"]): self._row_to_chunk(r) for r in await self._read(_hydrate)}
        out: list[ScoredChunk] = []
        rank = 0
        for cid in top_ids:
            chunk = chunk_by_id.get(cid)
            if chunk is None:
                continue
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            rank += 1
            score = score_by_id[cid]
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
        acl_sql, acl_params = compile_sqlite_acl_where(principal, alias="c", require_acl=require_acl)
        placeholders = ",".join("?" for _ in chunk_ids)

        def _q(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            gen_id = generation_id or self._active_generation_sync(conn, tenant_id, collection_id)
            if gen_id is None:
                return []
            return conn.execute(
                f"""
                SELECT c.* FROM chunks c
                WHERE c.tenant_id = ? AND c.collection_id = ? AND c.generation_id = ?
                  AND c.chunk_id IN ({placeholders})
                  AND {acl_sql}
                """,
                [tenant_id, collection_id, gen_id, *chunk_ids, *acl_params],
            ).fetchall()

        out: list[ChunkRecord] = []
        for r in await self._read(_q):
            chunk = self._row_to_chunk(r)
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            out.append(chunk)
        return out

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
        acl_sql, acl_params = compile_sqlite_acl_where(principal, alias="c", require_acl=require_acl)
        placeholders = ",".join("?" for _ in positions)

        def _q(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            return conn.execute(
                f"""
                SELECT c.* FROM chunks c
                WHERE c.tenant_id = ? AND c.collection_id = ? AND c.generation_id = ?
                  AND c.document_id = ? AND c.position IN ({placeholders})
                  AND c.is_parent = 0
                  AND {acl_sql}
                ORDER BY c.position ASC
                """,
                [tenant_id, collection_id, generation_id, document_id, *positions, *acl_params],
            ).fetchall()

        out: list[ChunkRecord] = []
        for r in await self._read(_q):
            chunk = self._row_to_chunk(r)
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            out.append(chunk)
        return out
