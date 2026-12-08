"""PostgreSQL + pgvector + FTS Store adapter (optional scalable tier; no Docker required locally)."""

from __future__ import annotations

import json
from typing import Any

from anchor.core.errors import AnchorError, CollectionNotFoundError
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
from anchor.security.acl import is_principal_authorized
from anchor.store._utils import compute_collection_fingerprint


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


class PostgresPgvectorStore:
    """Scalable Store adapter targeting PostgreSQL + pgvector + tsvector GIN."""

    def __init__(self, dsn: str, *, embedding_dim: int = 384) -> None:
        self.dsn = dsn
        self.embedding_dim = embedding_dim
        self._conn: Any = None

    async def initialize(self) -> None:
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise AnchorError(
                "PostgresPgvectorStore requires optional extra 'anchor-engine[postgres]' (psycopg)."
            ) from exc
        self._conn = await psycopg.AsyncConnection.connect(self.dsn)
        async with self._conn.cursor() as cur:
            await cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            await cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS anchor_collections (
                    tenant_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    active_generation_id TEXT NOT NULL,
                    version_fingerprint TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    calibrated_confidence_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.60,
                    grader_failure_policy TEXT NOT NULL DEFAULT 'fail_open',
                    allowed_provider_policies_json JSONB NOT NULL DEFAULT '["local","trusted-cloud"]',
                    config_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (tenant_id, collection_id)
                );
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
                    embedding vector({self.embedding_dim}),
                    ts_content tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(contextualized_text, text))
                    ) STORED,
                    PRIMARY KEY (tenant_id, collection_id, generation_id, chunk_id)
                );
                """
            )
            await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def ensure_collection(
        self, tenant_id: str, collection_id: str, *, config_json: dict[str, Any] | None = None
    ) -> CollectionInfo:
        gen_id = new_id("gen")
        now = utc_now()
        fp = compute_collection_fingerprint([])
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO anchor_collections (
                    tenant_id, collection_id, active_generation_id,
                    version_fingerprint, chunk_count, config_json, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, 0, %s::jsonb, %s, %s)
                ON CONFLICT (tenant_id, collection_id) DO NOTHING
                """,
                (tenant_id, collection_id, gen_id, fp, json.dumps(config_json or {}), now, now),
            )
            await self._conn.commit()
        col = await self.get_collection(tenant_id, collection_id)
        assert col is not None
        return col

    async def get_collection(self, tenant_id: str, collection_id: str) -> CollectionInfo | None:
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                SELECT tenant_id, collection_id, active_generation_id, version_fingerprint,
                       chunk_count, calibrated_confidence_threshold, grader_failure_policy,
                       allowed_provider_policies_json, config_json, created_at, updated_at
                FROM anchor_collections WHERE tenant_id = %s AND collection_id = %s
                """,
                (tenant_id, collection_id),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            return CollectionInfo(
                tenant_id=row[0],
                collection_id=row[1],
                active_generation_id=row[2],
                version_fingerprint=row[3],
                chunk_count=row[4],
                calibrated_confidence_threshold=row[5],
                grader_failure_policy=row[6],
                allowed_provider_policies=row[7],
                config_json=row[8],
                created_at=row[9],
                updated_at=row[10],
            )

    async def list_collections(self, tenant_id: str) -> list[CollectionInfo]:
        async with self._conn.cursor() as cur:
            await cur.execute(
                "SELECT collection_id FROM anchor_collections WHERE tenant_id = %s", (tenant_id,)
            )
            rows = await cur.fetchall()
        out = []
        for (cid,) in rows:
            col = await self.get_collection(tenant_id, cid)
            if col:
                out.append(col)
        return out

    async def update_collection_settings(
        self, tenant_id: str, collection_id: str, updates: dict[str, Any]
    ) -> CollectionInfo:
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
        return col

    async def create_generation(self, tenant_id: str, collection_id: str) -> IndexGeneration:
        return IndexGeneration(
            generation_id=new_id("gen"), tenant_id=tenant_id, collection_id=collection_id
        )

    async def activate_generation(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> CollectionInfo:
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE anchor_collections SET active_generation_id = %s, updated_at = %s
                WHERE tenant_id = %s AND collection_id = %s
                """,
                (generation_id, utc_now(), tenant_id, collection_id),
            )
            await self._conn.commit()
        col = await self.get_collection(tenant_id, collection_id)
        assert col is not None
        return col

    async def rollback_generation(
        self, tenant_id: str, collection_id: str, target_generation_id: str | None = None
    ) -> CollectionInfo:
        if target_generation_id is None:
            raise AnchorError("PostgresPgvectorStore requires explicit target_generation_id")
        return await self.activate_generation(tenant_id, collection_id, target_generation_id)

    async def list_generations(self, tenant_id: str, collection_id: str) -> list[IndexGeneration]:
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            return []
        return [
            IndexGeneration(
                generation_id=col.active_generation_id,
                tenant_id=tenant_id,
                collection_id=collection_id,
                status="active",
                chunk_count=col.chunk_count,
                version_fingerprint=col.version_fingerprint,
            )
        ]

    async def upsert_document_and_chunks(
        self,
        document: DocumentRecord,
        chunks: list[ChunkRecord],
        *,
        generation_id: str | None = None,
    ) -> tuple[int, int]:
        col = await self.ensure_collection(document.tenant_id, document.collection_id)
        gen_id = generation_id or col.active_generation_id
        async with self._conn.cursor() as cur:
            for c in chunks:
                vec_str = "[" + ",".join(f"{x:.6f}" for x in c.embedding) + "]" if c.embedding else None
                await cur.execute(
                    """
                    INSERT INTO anchor_chunks (
                        tenant_id, collection_id, generation_id, chunk_id, document_id,
                        parent_id, position, page, section_path, text, contextualized_text,
                        display_name, public_url, source_hash, language, is_parent,
                        metadata_json, visibility, owner_id, allowed_users_json,
                        allowed_roles_json, embedding
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s, %s, %s::jsonb, %s::jsonb, %s::vector
                    )
                    ON CONFLICT (tenant_id, collection_id, generation_id, chunk_id) DO UPDATE SET
                        text = excluded.text,
                        embedding = excluded.embedding
                    """,
                    (
                        c.tenant_id,
                        c.collection_id,
                        gen_id,
                        c.chunk_id,
                        c.document_id,
                        c.parent_id,
                        c.position,
                        c.page,
                        c.section_path,
                        c.text,
                        c.contextualized_text,
                        c.display_name,
                        c.public_url,
                        c.source_hash,
                        c.language,
                        c.is_parent,
                        json.dumps(c.metadata),
                        c.acl.visibility,
                        c.acl.owner_id,
                        json.dumps(c.acl.allowed_users),
                        json.dumps(c.acl.allowed_roles),
                        vec_str,
                    ),
                )
            await self._conn.commit()
        return len(chunks), 0

    async def get_existing_chunk_hashes(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> dict[str, str]:
        return {}

    async def get_document(
        self, tenant_id: str, collection_id: str, document_id: str
    ) -> DocumentRecord | None:
        return None

    async def list_documents(
        self, tenant_id: str, collection_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[DocumentRecord]:
        return []

    async def delete_document(self, tenant_id: str, collection_id: str, document_id: str) -> int:
        async with self._conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM anchor_chunks WHERE tenant_id = %s AND collection_id = %s AND document_id = %s",
                (tenant_id, collection_id, document_id),
            )
            await self._conn.commit()
            return cur.rowcount or 0

    async def delete_by_source(self, tenant_id: str, collection_id: str, source_uri: str) -> int:
        return 0

    async def delete_by_owner(self, tenant_id: str, collection_id: str, owner_id: str) -> int:
        async with self._conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM anchor_chunks WHERE tenant_id = %s AND collection_id = %s AND owner_id = %s",
                (tenant_id, collection_id, owner_id),
            )
            await self._conn.commit()
            return cur.rowcount or 0

    async def update_document_acl(
        self, tenant_id: str, collection_id: str, document_id: str, acl: dict[str, Any]
    ) -> bool:
        parsed = ACL.model_validate(acl)
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE anchor_chunks
                SET visibility = %s, owner_id = %s,
                    allowed_users_json = %s::jsonb, allowed_roles_json = %s::jsonb
                WHERE tenant_id = %s AND collection_id = %s AND document_id = %s
                """,
                (
                    parsed.visibility,
                    parsed.owner_id,
                    json.dumps(parsed.allowed_users),
                    json.dumps(parsed.allowed_roles),
                    tenant_id,
                    collection_id,
                    document_id,
                ),
            )
            await self._conn.commit()
            return (cur.rowcount or 0) > 0

    async def reset_collection(self, tenant_id: str, collection_id: str) -> None:
        async with self._conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM anchor_chunks WHERE tenant_id = %s AND collection_id = %s",
                (tenant_id, collection_id),
            )
            await self._conn.commit()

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
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            return []
        gen_id = generation_id or col.active_generation_id
        acl_sql, acl_params = build_postgres_acl_sql(principal, alias="c", require_acl=require_acl)
        async with self._conn.cursor() as cur:
            await cur.execute(
                f"""
                SELECT c.chunk_id, c.document_id, c.text, c.display_name, c.visibility,
                       c.owner_id, c.allowed_users_json, c.allowed_roles_json,
                       ts_rank(c.ts_content, websearch_to_tsquery('english', %s)) AS rank_score
                FROM anchor_chunks c
                WHERE c.tenant_id = %s AND c.collection_id = %s AND c.generation_id = %s
                  AND c.ts_content @@ websearch_to_tsquery('english', %s)
                  AND {acl_sql}
                ORDER BY rank_score DESC, c.chunk_id ASC
                LIMIT %s
                """,
                (query, tenant_id, collection_id, gen_id, query, *acl_params, top_k),
            )
            rows = await cur.fetchall()
        out: list[ScoredChunk] = []
        for idx, r in enumerate(rows, start=1):
            acl = ACL(visibility=r[4], owner_id=r[5], allowed_users=r[6], allowed_roles=r[7])
            if require_acl and not is_principal_authorized(principal, acl, tenant_id=tenant_id):
                continue
            chunk = ChunkRecord(
                chunk_id=r[0],
                tenant_id=tenant_id,
                collection_id=collection_id,
                generation_id=gen_id,
                document_id=r[1],
                text=r[2],
                display_name=r[3],
                acl=acl,
            )
            out.append(ScoredChunk(chunk=chunk, sparse_score=float(r[8]), sparse_rank=idx))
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
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            return []
        gen_id = generation_id or col.active_generation_id
        acl_sql, acl_params = build_postgres_acl_sql(principal, alias="c", require_acl=require_acl)
        vec_str = "[" + ",".join(f"{x:.6f}" for x in query_embedding) + "]"
        async with self._conn.cursor() as cur:
            await cur.execute(
                f"""
                SELECT c.chunk_id, c.document_id, c.text, c.display_name, c.visibility,
                       c.owner_id, c.allowed_users_json, c.allowed_roles_json,
                       1 - (c.embedding <=> %s::vector) AS cosine_score
                FROM anchor_chunks c
                WHERE c.tenant_id = %s AND c.collection_id = %s AND c.generation_id = %s
                  AND c.embedding IS NOT NULL AND {acl_sql}
                ORDER BY c.embedding <=> %s::vector ASC, c.chunk_id ASC
                LIMIT %s
                """,
                (vec_str, tenant_id, collection_id, gen_id, *acl_params, vec_str, top_k),
            )
            rows = await cur.fetchall()
        out: list[ScoredChunk] = []
        for idx, r in enumerate(rows, start=1):
            acl = ACL(visibility=r[4], owner_id=r[5], allowed_users=r[6], allowed_roles=r[7])
            if require_acl and not is_principal_authorized(principal, acl, tenant_id=tenant_id):
                continue
            chunk = ChunkRecord(
                chunk_id=r[0],
                tenant_id=tenant_id,
                collection_id=collection_id,
                generation_id=gen_id,
                document_id=r[1],
                text=r[2],
                display_name=r[3],
                acl=acl,
            )
            out.append(ScoredChunk(chunk=chunk, dense_score=float(r[8]), dense_rank=idx))
        return out

    async def get_chunks_by_ids(
        self,
        tenant_id: str,
        collection_id: str,
        chunk_ids: list[str],
        principal: Principal,
        *,
        require_acl: bool = True,
    ) -> list[ChunkRecord]:
        return []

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
        return []
