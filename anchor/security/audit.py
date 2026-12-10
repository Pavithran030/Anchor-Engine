"""Immutable SQLite and in-memory audit loggers for Anchor governance."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from anchor.core.models import AuditEvent


def pseudonymize_user_id(tenant_id: str, user_id: str) -> str:
    """Stable, non-reversible pseudonym used when a data subject's identity must be erased."""
    digest = hashlib.sha256(f"{tenant_id}|{user_id}".encode()).hexdigest()[:16]
    return f"erased:{digest}"


def _scrub_metadata(value: Any, user_id: str, alias: str) -> Any:
    if isinstance(value, dict):
        return {k: _scrub_metadata(v, user_id, alias) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_metadata(v, user_id, alias) for v in value]
    return alias if value == user_id else value


class InMemoryAuditLogger:
    """Bounded in-memory audit logger for unit tests and ephemeral runs."""

    def __init__(self, *, max_events: int = 50_000) -> None:
        self._events: deque[AuditEvent] = deque(maxlen=max_events)

    async def pseudonymize_user(self, tenant_id: str, user_id: str) -> int:
        alias = pseudonymize_user_id(tenant_id, user_id)
        count = 0
        for event in self._events:
            if event.tenant_id != tenant_id:
                continue
            scrubbed = _scrub_metadata(event.metadata, user_id, alias)
            if event.user_id == user_id or scrubbed != event.metadata:
                event.metadata = scrubbed
                if event.user_id == user_id:
                    event.user_id = alias
                count += 1
        return count

    async def record(self, event: AuditEvent) -> None:
        self._events.append(event)

    async def query_events(
        self,
        *,
        tenant_id: str | None = None,
        collection_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        items = list(reversed(self._events))
        if tenant_id is not None:
            items = [e for e in items if e.tenant_id == tenant_id]
        if collection_id is not None:
            items = [e for e in items if e.collection_id == collection_id]
        return items[:limit]


class SQLiteAuditLogger:
    """Append-only SQLite WAL audit log for queries, ingestion, and admin actions."""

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
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    event_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    collection_id TEXT,
                    trace_id TEXT,
                    lane TEXT,
                    provider_used TEXT,
                    chunk_ids_json TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_tenant_ts "
                "ON audit_logs (tenant_id, timestamp DESC)"
            )
            self._conn.commit()

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    async def record(self, event: AuditEvent) -> None:
        if self._conn is None:
            await self.initialize()
        assert self._conn is not None
        conn = self._conn
        async with self._lock:
            await asyncio.to_thread(self._insert_sync, conn, event)

    @staticmethod
    def _insert_sync(conn: sqlite3.Connection, event: AuditEvent) -> None:
        conn.execute(
            """
            INSERT INTO audit_logs (
                event_id, timestamp, tenant_id, user_id, action,
                collection_id, trace_id, lane, provider_used,
                chunk_ids_json, outcome, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.timestamp.isoformat(),
                event.tenant_id,
                event.user_id,
                event.action,
                event.collection_id,
                event.trace_id,
                event.lane,
                event.provider_used,
                json.dumps(event.chunk_ids),
                event.outcome,
                json.dumps(event.metadata),
            ),
        )
        conn.commit()

    async def pseudonymize_user(self, tenant_id: str, user_id: str) -> int:
        """Replace a data subject's user id with a stable pseudonym (right to erasure)."""
        if self._conn is None:
            await self.initialize()
        assert self._conn is not None
        conn = self._conn
        alias = pseudonymize_user_id(tenant_id, user_id)

        def _u() -> int:
            count = 0
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                for row in conn.execute("SELECT event_id,user_id,metadata_json FROM audit_logs WHERE tenant_id=?", (tenant_id,)):
                    meta = json.loads(row["metadata_json"])
                    scrubbed = _scrub_metadata(meta, user_id, alias)
                    if row["user_id"] == user_id or meta != scrubbed:
                        actor = alias if row["user_id"] == user_id else row["user_id"]
                        conn.execute("UPDATE audit_logs SET user_id=?, metadata_json=? WHERE event_id=?",
                                     (actor, json.dumps(scrubbed), row["event_id"]))
                        count += 1
            return count

        async with self._lock:
            return await asyncio.to_thread(_u)

    async def query_events(
        self,
        *,
        tenant_id: str | None = None,
        collection_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        if self._conn is None:
            await self.initialize()
        assert self._conn is not None
        clauses: list[str] = []
        params: list[object] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if collection_id is not None:
            clauses.append("collection_id = ?")
            params.append(collection_id)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        async with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM audit_logs {where_sql} ORDER BY timestamp DESC LIMIT ?",
                params,
            ).fetchall()
        return [
            AuditEvent(
                event_id=row["event_id"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
                tenant_id=row["tenant_id"],
                user_id=row["user_id"],
                action=row["action"],
                collection_id=row["collection_id"],
                trace_id=row["trace_id"],
                lane=row["lane"],
                provider_used=row["provider_used"],
                chunk_ids=json.loads(row["chunk_ids_json"]),
                outcome=row["outcome"],
                metadata=json.loads(row["metadata_json"]),
            )
            for row in rows
        ]
