"""EmbeddedStore: zero-infra SQLite WAL + FTS5 persistent BM25 + float32 dense vectors (zero pickle)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from anchor.core.errors import CollectionNotFoundError, GenerationNotFoundError
from anchor.core.models import (
    ACL,
    ChunkRecord,
    CollectionInfo,
    DocumentRecord,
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
    cosine_similarity_batch,
    pack_embedding,
    unpack_embedding,
)


class EmbeddedStore:
    """Single-directory embedded SQLite store with FTS5 BM25, float32 vectors, and generations."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        async with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._create_schema(self._conn)
            self._conn.commit()

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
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

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                tenant_id UNINDEXED,
                collection_id UNINDEXED,
                generation_id UNINDEXED,
                searchable_text,
                tokenize = 'unicode61'
            );
            """
        )

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("EmbeddedStore must be initialized before use")
        return self._conn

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
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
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
            acl=ACL(
                visibility=row["visibility"],
                owner_id=row["owner_id"],
                allowed_users=json.loads(row["allowed_users_json"]),
                allowed_roles=json.loads(row["allowed_roles_json"]),
            ),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            deleted=bool(row["deleted"]),
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row, *, include_embedding: bool = False) -> ChunkRecord:
        embedding: list[float] | None = None
        if include_embedding and row["embedding_blob"]:
            arr = unpack_embedding(row["embedding_blob"])
            if arr is not None:
                embedding = arr.tolist()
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
            acl=ACL(
                visibility=row["visibility"],
                owner_id=row["owner_id"],
                allowed_users=json.loads(row["allowed_users_json"]),
                allowed_roles=json.loads(row["allowed_roles_json"]),
            ),
            embedding=embedding,
        )

    def _recompute_fingerprint_sync(
        self, conn: sqlite3.Connection, tenant_id: str, collection_id: str, generation_id: str
    ) -> tuple[int, str]:
        rows = conn.execute(
            """
            SELECT chunk_id, visibility, owner_id, allowed_users_json, allowed_roles_json
            FROM chunks
            WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
            ORDER BY chunk_id ASC
            """,
            (tenant_id, collection_id, generation_id),
        ).fetchall()
        items = [
            (
                r["chunk_id"],
                ACL(
                    visibility=r["visibility"],
                    owner_id=r["owner_id"],
                    allowed_users=json.loads(r["allowed_users_json"]),
                    allowed_roles=json.loads(r["allowed_roles_json"]),
                ),
            )
            for r in rows
        ]
        fp = compute_collection_fingerprint(items)
        now = utc_now().isoformat()
        conn.execute(
            """
            UPDATE index_generations
            SET chunk_count = ?, version_fingerprint = ?
            WHERE generation_id = ?
            """,
            (len(items), fp, generation_id),
        )
        conn.execute(
            """
            UPDATE collections
            SET chunk_count = ?, version_fingerprint = ?, updated_at = ?
            WHERE tenant_id = ? AND collection_id = ? AND active_generation_id = ?
            """,
            (len(items), fp, now, tenant_id, collection_id, generation_id),
        )
        return len(items), fp

    def _ensure_collection_sync(
        self,
        conn: sqlite3.Connection,
        tenant_id: str,
        collection_id: str,
        config_json: dict[str, Any] | None = None,
    ) -> CollectionInfo:
        row = conn.execute(
            "SELECT * FROM collections WHERE tenant_id = ? AND collection_id = ?",
            (tenant_id, collection_id),
        ).fetchone()
        if row is not None:
            return self._row_to_collection(row)

        now = utc_now().isoformat()
        gen_id = new_id("gen")
        empty_fp = compute_collection_fingerprint([])
        conn.execute(
            """
            INSERT INTO index_generations (
                generation_id, tenant_id, collection_id, status,
                chunk_count, version_fingerprint, created_at, activated_at
            ) VALUES (?, ?, ?, 'active', 0, ?, ?, ?)
            """,
            (gen_id, tenant_id, collection_id, empty_fp, now, now),
        )
        conn.execute(
            """
            INSERT INTO collections (
                tenant_id, collection_id, active_generation_id, version_fingerprint,
                chunk_count, config_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (
                tenant_id,
                collection_id,
                gen_id,
                empty_fp,
                json.dumps(config_json or {}),
                now,
                now,
            ),
        )
        conn.commit()
        created = conn.execute(
            "SELECT * FROM collections WHERE tenant_id = ? AND collection_id = ?",
            (tenant_id, collection_id),
        ).fetchone()
        assert created is not None
        return self._row_to_collection(created)

    async def ensure_collection(
        self,
        tenant_id: str,
        collection_id: str,
        *,
        config_json: dict[str, Any] | None = None,
    ) -> CollectionInfo:
        conn = self._require_conn()
        async with self._lock:
            return self._ensure_collection_sync(conn, tenant_id, collection_id, config_json)

    async def get_collection(self, tenant_id: str, collection_id: str) -> CollectionInfo | None:
        conn = self._require_conn()
        async with self._lock:
            row = conn.execute(
                "SELECT * FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            return self._row_to_collection(row) if row is not None else None

    async def list_collections(self, tenant_id: str) -> list[CollectionInfo]:
        conn = self._require_conn()
        async with self._lock:
            rows = conn.execute(
                "SELECT * FROM collections WHERE tenant_id = ? ORDER BY collection_id ASC",
                (tenant_id,),
            ).fetchall()
            return [self._row_to_collection(r) for r in rows]

    async def update_collection_settings(
        self, tenant_id: str, collection_id: str, updates: dict[str, Any]
    ) -> CollectionInfo:
        conn = self._require_conn()
        async with self._lock:
            row = conn.execute(
                "SELECT * FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if row is None:
                raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")

            allowed_map = {
                "calibrated_confidence_threshold": ("calibrated_confidence_threshold", lambda v: float(v)),
                "grader_failure_policy": ("grader_failure_policy", lambda v: str(v)),
                "allowed_provider_policies": ("allowed_provider_policies_json", json.dumps),
                "config_json": ("config_json", json.dumps),
            }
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
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_collection(updated)

    async def create_generation(self, tenant_id: str, collection_id: str) -> IndexGeneration:
        conn = self._require_conn()
        async with self._lock:
            self._ensure_collection_sync(conn, tenant_id, collection_id)
            gen_id = new_id("gen")
            now = utc_now().isoformat()
            fp = compute_collection_fingerprint([])
            conn.execute(
                """
                INSERT INTO index_generations (
                    generation_id, tenant_id, collection_id, status,
                    chunk_count, version_fingerprint, created_at
                ) VALUES (?, ?, ?, 'building', 0, ?, ?)
                """,
                (gen_id, tenant_id, collection_id, fp, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM index_generations WHERE generation_id = ?",
                (gen_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_generation(row)

    async def activate_generation(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> CollectionInfo:
        conn = self._require_conn()
        async with self._lock:
            col_row = conn.execute(
                "SELECT * FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col_row is None:
                raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
            gen_row = conn.execute(
                """
                SELECT * FROM index_generations
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                """,
                (tenant_id, collection_id, generation_id),
            ).fetchone()
            if gen_row is None:
                raise GenerationNotFoundError(f"Generation not found: {generation_id}")

            now = utc_now().isoformat()
            prev_gen_id = col_row["active_generation_id"]
            if prev_gen_id != generation_id:
                conn.execute(
                    "UPDATE index_generations SET status = 'retired' WHERE generation_id = ?",
                    (prev_gen_id,),
                )
            conn.execute(
                """
                UPDATE index_generations
                SET status = 'active', activated_at = ?
                WHERE generation_id = ?
                """,
                (now, generation_id),
            )
            conn.execute(
                """
                UPDATE collections
                SET active_generation_id = ?, updated_at = ?
                WHERE tenant_id = ? AND collection_id = ?
                """,
                (generation_id, now, tenant_id, collection_id),
            )
            self._recompute_fingerprint_sync(conn, tenant_id, collection_id, generation_id)
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_collection(updated)

    async def rollback_generation(
        self, tenant_id: str, collection_id: str, target_generation_id: str | None = None
    ) -> CollectionInfo:
        conn = self._require_conn()
        async with self._lock:
            col_row = conn.execute(
                "SELECT * FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col_row is None:
                raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
            if target_generation_id is None:
                prev_row = conn.execute(
                    """
                    SELECT generation_id FROM index_generations
                    WHERE tenant_id = ? AND collection_id = ?
                      AND generation_id != ? AND status = 'retired'
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (tenant_id, collection_id, col_row["active_generation_id"]),
                ).fetchone()
                if prev_row is None:
                    raise GenerationNotFoundError("No retired generation available to roll back to")
                target_generation_id = str(prev_row["generation_id"])
        return await self.activate_generation(tenant_id, collection_id, target_generation_id)

    async def list_generations(self, tenant_id: str, collection_id: str) -> list[IndexGeneration]:
        conn = self._require_conn()
        async with self._lock:
            rows = conn.execute(
                """
                SELECT * FROM index_generations
                WHERE tenant_id = ? AND collection_id = ?
                ORDER BY created_at DESC
                """,
                (tenant_id, collection_id),
            ).fetchall()
            return [self._row_to_generation(r) for r in rows]

    async def upsert_document_and_chunks(
        self,
        document: DocumentRecord,
        chunks: list[ChunkRecord],
        *,
        generation_id: str | None = None,
    ) -> tuple[int, int]:
        conn = self._require_conn()
        async with self._lock:
            col = self._ensure_collection_sync(conn, document.tenant_id, document.collection_id)
            gen_id = generation_id or document.generation_id or col.active_generation_id
            now = utc_now().isoformat()

            conn.execute(
                """
                DELETE FROM chunks_fts
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                  AND chunk_id IN (
                      SELECT chunk_id FROM chunks
                      WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?
                  )
                """,
                (
                    document.tenant_id,
                    document.collection_id,
                    gen_id,
                    document.tenant_id,
                    document.collection_id,
                    gen_id,
                    document.document_id,
                ),
            )
            conn.execute(
                """
                DELETE FROM chunks
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?
                """,
                (document.tenant_id, document.collection_id, gen_id, document.document_id),
            )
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
                    document.tenant_id,
                    document.collection_id,
                    gen_id,
                    document.document_id,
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
                blob = pack_embedding(chunk.embedding)
                dim = len(chunk.embedding) if chunk.embedding is not None else 0
                conn.execute(
                    """
                    INSERT INTO chunks (
                        tenant_id, collection_id, generation_id, chunk_id, document_id,
                        parent_id, position, page, section_path, text, contextualized_text,
                        display_name, public_url, source_hash, language, is_parent,
                        metadata_json, visibility, owner_id, allowed_users_json,
                        allowed_roles_json, embedding_blob, embedding_dim
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.tenant_id,
                        chunk.collection_id,
                        gen_id,
                        chunk.chunk_id,
                        chunk.document_id,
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
                        blob,
                        dim,
                    ),
                )
                if not chunk.is_parent:
                    conn.execute(
                        """
                        INSERT INTO chunks_fts (
                            chunk_id, tenant_id, collection_id, generation_id, searchable_text
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.tenant_id,
                            chunk.collection_id,
                            gen_id,
                            chunk.searchable_text,
                        ),
                    )

            self._recompute_fingerprint_sync(conn, document.tenant_id, document.collection_id, gen_id)
            conn.commit()
            return len(chunks), 0

    async def get_existing_chunk_hashes(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> dict[str, str]:
        conn = self._require_conn()
        async with self._lock:
            rows = conn.execute(
                """
                SELECT chunk_id, source_hash FROM chunks
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                """,
                (tenant_id, collection_id, generation_id),
            ).fetchall()
            return {r["chunk_id"]: r["source_hash"] for r in rows}

    async def get_document(
        self, tenant_id: str, collection_id: str, document_id: str
    ) -> DocumentRecord | None:
        conn = self._require_conn()
        async with self._lock:
            col = conn.execute(
                "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col is None:
                return None
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ? AND deleted = 0
                """,
                (tenant_id, collection_id, col["active_generation_id"], document_id),
            ).fetchone()
            return self._row_to_document(row) if row is not None else None

    async def list_documents(
        self, tenant_id: str, collection_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[DocumentRecord]:
        conn = self._require_conn()
        async with self._lock:
            col = conn.execute(
                "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col is None:
                return []
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND deleted = 0
                ORDER BY created_at DESC LIMIT ? OFFSET ?
                """,
                (tenant_id, collection_id, col["active_generation_id"], limit, offset),
            ).fetchall()
            return [self._row_to_document(r) for r in rows]

    def _delete_docs_sync(
        self,
        conn: sqlite3.Connection,
        tenant_id: str,
        collection_id: str,
        generation_id: str,
        doc_ids: list[str],
    ) -> int:
        if not doc_ids:
            return 0
        placeholders = ",".join("?" for _ in doc_ids)
        params: list[Any] = [tenant_id, collection_id, generation_id, *doc_ids]
        conn.execute(
            f"""
            DELETE FROM chunks_fts
            WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
              AND chunk_id IN (
                  SELECT chunk_id FROM chunks
                  WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
                    AND document_id IN ({placeholders})
              )
            """,
            [tenant_id, collection_id, generation_id, *params],
        )
        conn.execute(
            f"""
            DELETE FROM chunks
            WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
              AND document_id IN ({placeholders})
            """,
            params,
        )
        conn.execute(
            f"""
            DELETE FROM documents
            WHERE tenant_id = ? AND collection_id = ? AND generation_id = ?
              AND document_id IN ({placeholders})
            """,
            params,
        )
        self._recompute_fingerprint_sync(conn, tenant_id, collection_id, generation_id)
        conn.commit()
        return len(doc_ids)

    async def delete_document(self, tenant_id: str, collection_id: str, document_id: str) -> int:
        conn = self._require_conn()
        async with self._lock:
            col = conn.execute(
                "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col is None:
                return 0
            exists = conn.execute(
                """
                SELECT 1 FROM documents
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?
                """,
                (tenant_id, collection_id, col["active_generation_id"], document_id),
            ).fetchone()
            if exists is None:
                return 0
            return self._delete_docs_sync(
                conn, tenant_id, collection_id, col["active_generation_id"], [document_id]
            )

    async def delete_by_source(self, tenant_id: str, collection_id: str, source_uri: str) -> int:
        conn = self._require_conn()
        async with self._lock:
            col = conn.execute(
                "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col is None:
                return 0
            rows = conn.execute(
                """
                SELECT document_id FROM documents
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND source_uri = ?
                """,
                (tenant_id, collection_id, col["active_generation_id"], source_uri),
            ).fetchall()
            doc_ids = [r["document_id"] for r in rows]
            return self._delete_docs_sync(
                conn, tenant_id, collection_id, col["active_generation_id"], doc_ids
            )

    async def delete_by_owner(self, tenant_id: str, collection_id: str, owner_id: str) -> int:
        conn = self._require_conn()
        async with self._lock:
            col = conn.execute(
                "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col is None:
                return 0
            rows = conn.execute(
                """
                SELECT document_id FROM documents
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND owner_id = ?
                """,
                (tenant_id, collection_id, col["active_generation_id"], owner_id),
            ).fetchall()
            doc_ids = [r["document_id"] for r in rows]
            return self._delete_docs_sync(
                conn, tenant_id, collection_id, col["active_generation_id"], doc_ids
            )

    async def update_document_acl(
        self, tenant_id: str, collection_id: str, document_id: str, acl: dict[str, Any]
    ) -> bool:
        conn = self._require_conn()
        parsed_acl = ACL.model_validate(acl)
        async with self._lock:
            col = conn.execute(
                "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col is None:
                return False
            gen_id = col["active_generation_id"]
            now = utc_now().isoformat()
            cur = conn.execute(
                """
                UPDATE documents
                SET visibility = ?, owner_id = ?, allowed_users_json = ?,
                    allowed_roles_json = ?, updated_at = ?
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?
                """,
                (
                    parsed_acl.visibility,
                    parsed_acl.owner_id,
                    json.dumps(parsed_acl.allowed_users),
                    json.dumps(parsed_acl.allowed_roles),
                    now,
                    tenant_id,
                    collection_id,
                    gen_id,
                    document_id,
                ),
            )
            if cur.rowcount == 0:
                return False
            conn.execute(
                """
                UPDATE chunks
                SET visibility = ?, owner_id = ?, allowed_users_json = ?, allowed_roles_json = ?
                WHERE tenant_id = ? AND collection_id = ? AND generation_id = ? AND document_id = ?
                """,
                (
                    parsed_acl.visibility,
                    parsed_acl.owner_id,
                    json.dumps(parsed_acl.allowed_users),
                    json.dumps(parsed_acl.allowed_roles),
                    tenant_id,
                    collection_id,
                    gen_id,
                    document_id,
                ),
            )
            self._recompute_fingerprint_sync(conn, tenant_id, collection_id, gen_id)
            conn.commit()
            return True

    async def reset_collection(self, tenant_id: str, collection_id: str) -> None:
        conn = self._require_conn()
        async with self._lock:
            conn.execute(
                "DELETE FROM chunks_fts WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            )
            conn.execute(
                "DELETE FROM chunks WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            )
            conn.execute(
                "DELETE FROM documents WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            )
            col = conn.execute(
                "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col is not None:
                self._recompute_fingerprint_sync(
                    conn, tenant_id, collection_id, col["active_generation_id"]
                )
            conn.commit()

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

        conn = self._require_conn()
        acl_sql, acl_params = compile_sqlite_acl_where(principal, alias="c", require_acl=require_acl)
        meta_sql, meta_params = compile_sqlite_metadata_where(metadata_filter, alias="c")

        async with self._lock:
            if generation_id is None:
                col = conn.execute(
                    "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                    (tenant_id, collection_id),
                ).fetchone()
                if col is None:
                    return []
                generation_id = col["active_generation_id"]

            sql = f"""
                SELECT c.*, bm25(chunks_fts) AS bm25_score
                FROM chunks_fts
                JOIN chunks c
                  ON c.tenant_id = chunks_fts.tenant_id
                 AND c.collection_id = chunks_fts.collection_id
                 AND c.generation_id = chunks_fts.generation_id
                 AND c.chunk_id = chunks_fts.chunk_id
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
            params = [match_expr, tenant_id, collection_id, generation_id, *acl_params, *meta_params, top_k]
            rows = conn.execute(sql, params).fetchall()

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
        conn = self._require_conn()
        acl_sql, acl_params = compile_sqlite_acl_where(principal, alias="c", require_acl=require_acl)
        meta_sql, meta_params = compile_sqlite_metadata_where(metadata_filter, alias="c")

        async with self._lock:
            if generation_id is None:
                col = conn.execute(
                    "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                    (tenant_id, collection_id),
                ).fetchone()
                if col is None:
                    return []
                generation_id = col["active_generation_id"]

            sql = f"""
                SELECT c.*
                FROM chunks c
                WHERE c.tenant_id = ?
                  AND c.collection_id = ?
                  AND c.generation_id = ?
                  AND c.is_parent = 0
                  AND c.embedding_blob IS NOT NULL
                  AND {acl_sql}
                  AND {meta_sql}
            """
            rows = conn.execute(
                sql, [tenant_id, collection_id, generation_id, *acl_params, *meta_params]
            ).fetchall()

        if not rows:
            return []

        chunks: list[ChunkRecord] = []
        vecs = []
        for row in rows:
            arr = unpack_embedding(row["embedding_blob"])
            if arr is None:
                continue
            chunk = self._row_to_chunk(row)
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            chunks.append(chunk)
            vecs.append(arr)

        if not chunks:
            return []

        sims = cosine_similarity_batch(query_embedding, vecs)
        ranked = sorted(
            zip(sims, chunks, strict=True), key=lambda item: (-item[0], item[1].chunk_id)
        )
        return [
            ScoredChunk(
                chunk=chunk,
                dense_score=score,
                dense_rank=rank,
                why={"dense_cosine": round(score, 4), "dense_rank": rank},
            )
            for rank, (score, chunk) in enumerate(ranked[:top_k], start=1)
        ]

    async def get_chunks_by_ids(
        self,
        tenant_id: str,
        collection_id: str,
        chunk_ids: list[str],
        principal: Principal,
        *,
        require_acl: bool = True,
    ) -> list[ChunkRecord]:
        if not chunk_ids:
            return []
        conn = self._require_conn()
        acl_sql, acl_params = compile_sqlite_acl_where(principal, alias="c", require_acl=require_acl)
        placeholders = ",".join("?" for _ in chunk_ids)

        async with self._lock:
            col = conn.execute(
                "SELECT active_generation_id FROM collections WHERE tenant_id = ? AND collection_id = ?",
                (tenant_id, collection_id),
            ).fetchone()
            if col is None:
                return []
            rows = conn.execute(
                f"""
                SELECT c.* FROM chunks c
                WHERE c.tenant_id = ? AND c.collection_id = ? AND c.generation_id = ?
                  AND c.chunk_id IN ({placeholders})
                  AND {acl_sql}
                """,
                [tenant_id, collection_id, col["active_generation_id"], *chunk_ids, *acl_params],
            ).fetchall()

        out: list[ChunkRecord] = []
        for r in rows:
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
        conn = self._require_conn()
        acl_sql, acl_params = compile_sqlite_acl_where(principal, alias="c", require_acl=require_acl)
        placeholders = ",".join("?" for _ in positions)
        async with self._lock:
            rows = conn.execute(
                f"""
                SELECT c.* FROM chunks c
                WHERE c.tenant_id = ? AND c.collection_id = ? AND c.generation_id = ?
                  AND c.document_id = ? AND c.position IN ({placeholders})
                  AND {acl_sql}
                ORDER BY c.position ASC
                """,
                [tenant_id, collection_id, generation_id, document_id, *positions, *acl_params],
            ).fetchall()
        out: list[ChunkRecord] = []
        for r in rows:
            chunk = self._row_to_chunk(r)
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            out.append(chunk)
        return out
