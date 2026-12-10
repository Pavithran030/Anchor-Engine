"""Persistent SQLite job queue with idempotency keys, retries, and dead-letter handling."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from anchor.core.models import JobRecord, new_id, utc_now


class SQLitePersistentJobQueue:
    """SQLite WAL-backed job queue supporting retries, dead-lettering, and idempotency."""

    def __init__(self, db_path: str | Path, *, stale_after_s: float = 900.0) -> None:
        if stale_after_s <= 0:
            raise ValueError("Job lease duration must be positive")
        self.db_path = Path(db_path)
        self.stale_after_s = stale_after_s
        self._conn: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        async with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    payload_json TEXT NOT NULL,
                    result_json TEXT NOT NULL DEFAULT '{}',
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (tenant_id, collection_id, idempotency_key)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (status, created_at ASC)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    tenant_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    registration_id TEXT,
                    PRIMARY KEY (tenant_id, source_id)
                )
                """
            )
            self._conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(sources)")}
            if "registration_id" not in columns:
                self._conn.execute("ALTER TABLE sources ADD COLUMN registration_id TEXT")
            self._conn.execute("UPDATE sources SET registration_id=lower(hex(randomblob(16))) WHERE registration_id IS NULL")
            # Jobs left 'running' by a crashed process are returned to the queue.
            # Only jobs idle for longer than the stale threshold are reclaimed, so a live worker
            # in another process sharing this database keeps its in-flight jobs.
            self._recover_expired(self._conn)
            self._conn.commit()

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SQLitePersistentJobQueue must be initialized before use")
        return self._conn

    def _recover_expired(self, conn: sqlite3.Connection, job_id: str | None = None) -> None:
        now = utc_now()
        conn.execute(
            "UPDATE jobs SET status = CASE WHEN attempts >= max_attempts THEN 'dead_letter' ELSE 'pending' END, "
            "updated_at = ? WHERE status = 'running' AND updated_at <= ? AND (? IS NULL OR job_id = ?)",
            (now.isoformat(), (now - timedelta(seconds=self.stale_after_s)).isoformat(), job_id, job_id),
        )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=row["job_id"],
            tenant_id=row["tenant_id"],
            collection_id=row["collection_id"],
            job_type=row["job_type"],
            idempotency_key=row["idempotency_key"],
            status=row["status"],
            attempts=row["attempts"],
            max_attempts=row["max_attempts"],
            payload=json.loads(row["payload_json"]),
            result=json.loads(row["result_json"]),
            error_message=row["error_message"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    async def enqueue(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        job_type: str,
        idempotency_key: str,
        payload: dict[str, Any],
        max_attempts: int = 3,
    ) -> JobRecord:
        conn = self._require_conn()
        async with self._lock:
            job_id = new_id("job")
            now = utc_now().isoformat()
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, tenant_id, collection_id, job_type, idempotency_key,
                    status, attempts, max_attempts, payload_json, result_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?, '{}', ?, ?)
                ON CONFLICT (tenant_id, collection_id, idempotency_key) DO NOTHING
                """,
                (
                    job_id,
                    tenant_id,
                    collection_id,
                    job_type,
                    idempotency_key,
                    max_attempts,
                    json.dumps(payload),
                    now,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM jobs WHERE tenant_id = ? AND collection_id = ? AND idempotency_key = ?",
                (tenant_id, collection_id, idempotency_key),
            ).fetchone()
            assert row is not None
            return self._row_to_job(row)

    async def claim_next(self) -> JobRecord | None:
        return await self._claim()

    async def claim(self, job_id: str) -> JobRecord | None:
        """Atomically claim one specific pending job (returns None if it is not pending)."""
        return await self._claim(job_id)

    async def _claim(self, job_id: str | None = None) -> JobRecord | None:
        conn = self._require_conn()
        async with self._lock:
            with conn:
                self._recover_expired(conn, job_id)
                row = conn.execute(
                    "UPDATE jobs SET status = 'running', attempts = attempts + 1, updated_at = ? "
                    "WHERE job_id = (SELECT job_id FROM jobs WHERE status = 'pending' AND "
                    "(? IS NULL OR job_id = ?) ORDER BY created_at ASC LIMIT 1) RETURNING *",
                    (utc_now().isoformat(), job_id, job_id),
                ).fetchone()
            return self._row_to_job(row) if row is not None else None

    async def mark_completed(self, job_id: str, result: dict[str, Any] | None = None, *, attempt: int) -> JobRecord | None:
        conn = self._require_conn()
        async with self._lock:
            with conn:
                self._recover_expired(conn, job_id)
                row = conn.execute(
                    "UPDATE jobs SET status = 'completed', result_json = ?, error_message = NULL, updated_at = ? "
                    "WHERE job_id = ? AND status='running' AND attempts=? RETURNING *",
                    (json.dumps(result or {}), utc_now().isoformat(), job_id, attempt),
                ).fetchone()
            return self._row_to_job(row) if row is not None else None

    async def mark_failed(self, job_id: str, error_message: str, *, attempt: int) -> JobRecord | None:
        conn = self._require_conn()
        async with self._lock:
            with conn:
                self._recover_expired(conn, job_id)
                updated = conn.execute(
                    "UPDATE jobs SET status = CASE WHEN attempts >= max_attempts THEN 'dead_letter' ELSE 'pending' END, "
                    "error_message = ?, updated_at = ? WHERE job_id = ? AND status='running' AND attempts=? RETURNING *",
                    (error_message[:1000], utc_now().isoformat(), job_id, attempt),
                ).fetchone()
            return self._row_to_job(updated) if updated is not None else None

    async def renew_lease(self, job_id: str, attempt: int) -> bool:
        conn = self._require_conn()
        async with self._lock:
            with conn:
                self._recover_expired(conn, job_id)
                changed = conn.execute("UPDATE jobs SET updated_at=? WHERE job_id=? AND attempts=? AND status='running'",
                                       (utc_now().isoformat(), job_id, attempt))
            return changed.rowcount == 1

    async def retry_job(self, job_id: str) -> JobRecord | None:
        conn = self._require_conn()
        async with self._lock:
            now = utc_now().isoformat()
            conn.execute(
                "UPDATE jobs SET status = 'pending', max_attempts = attempts + 3, error_message = NULL, updated_at = ? WHERE job_id = ? AND status IN ('failed', 'dead_letter')",
                (now, job_id),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row is not None else None

    async def get(self, job_id: str) -> JobRecord | None:
        conn = self._require_conn()
        async with self._lock:
            with conn:
                self._recover_expired(conn, job_id)
                row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row is not None else None

    async def list_jobs(
        self, tenant_id: str, *, collection_id: str | None = None, limit: int = 50
    ) -> list[JobRecord]:
        conn = self._require_conn()
        clauses = ["tenant_id = ?"]
        params: list[Any] = [tenant_id]
        if collection_id is not None:
            clauses.append("collection_id = ?")
            params.append(collection_id)
        params.append(limit)
        async with self._lock:
            rows = conn.execute(
                f"SELECT * FROM jobs WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    async def queue_depth(self) -> dict[str, int]:
        conn = self._require_conn()
        async with self._lock:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status"
            ).fetchall()
        counts = {r["status"]: int(r["cnt"]) for r in rows}
        return {
            "pending": counts.get("pending", 0),
            "running": counts.get("running", 0),
            "completed": counts.get("completed", 0),
            "dead_letter": counts.get("dead_letter", 0),
        }

    # ------------------------------------------------------------------ source registry

    async def upsert_source(
        self,
        *,
        tenant_id: str,
        source_id: str,
        source_type: str,
        collection_id: str,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        conn = self._require_conn()
        now = utc_now().isoformat()
        async with self._lock:
            row = conn.execute(
                """
                INSERT INTO sources (
                    tenant_id, source_id, source_type, collection_id, config_json, created_at, updated_at, registration_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, source_id) DO UPDATE SET
                    source_type=excluded.source_type,
                    collection_id=excluded.collection_id,
                    config_json=excluded.config_json,
                    updated_at=excluded.updated_at
                RETURNING *
                """,
                (tenant_id, source_id, source_type, collection_id, json.dumps(config), now, now, new_id("reg")),
            ).fetchone()
            conn.commit()
        assert row is not None
        return self._row_to_source(row)

    @staticmethod
    def _row_to_source(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "source_id": row["source_id"],
            "tenant_id": row["tenant_id"],
            "source_type": row["source_type"],
            "collection_id": row["collection_id"],
            "config": json.loads(row["config_json"]),
            "created_at": row["created_at"],
            "registration_id": row["registration_id"],
        }

    async def get_source(self, tenant_id: str, source_id: str) -> dict[str, Any] | None:
        conn = self._require_conn()
        async with self._lock:
            row = conn.execute(
                "SELECT * FROM sources WHERE tenant_id = ? AND source_id = ?", (tenant_id, source_id)
            ).fetchone()
        return self._row_to_source(row) if row is not None else None

    async def list_sources(self, tenant_id: str) -> list[dict[str, Any]]:
        conn = self._require_conn()
        async with self._lock:
            rows = conn.execute(
                "SELECT * FROM sources WHERE tenant_id = ? ORDER BY source_id", (tenant_id,)
            ).fetchall()
        return [self._row_to_source(r) for r in rows]

    async def erase_push_documents(self, tenant_id: str, collection_id: str, owner_id: str) -> None:
        conn = self._require_conn()
        async with self._lock:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                rows = conn.execute(
                    "SELECT source_id, config_json FROM sources WHERE tenant_id=? AND collection_id=? AND source_type='push'",
                    (tenant_id, collection_id),
                ).fetchall()
                for row in rows:
                    config = json.loads(row["config_json"])
                    docs = config.get("documents")
                    if not isinstance(docs, list):
                        continue
                    retained = [doc for doc in docs if not (
                        isinstance(doc, dict) and isinstance(doc.get("acl"), dict)
                        and doc["acl"].get("owner_id") == owner_id
                    )]
                    if len(retained) != len(docs):
                        config["documents"] = retained
                        conn.execute(
                            "UPDATE sources SET config_json=?, updated_at=? WHERE tenant_id=? AND source_id=?",
                            (json.dumps(config), utc_now().isoformat(), tenant_id, row["source_id"]),
                        )

    async def delete_source(self, tenant_id: str, source_id: str) -> bool:
        conn = self._require_conn()
        async with self._lock:
            cur = conn.execute(
                "DELETE FROM sources WHERE tenant_id = ? AND source_id = ?", (tenant_id, source_id)
            )
            conn.commit()
            return cur.rowcount > 0
