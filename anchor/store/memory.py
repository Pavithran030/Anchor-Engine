"""In-memory Store adapter for fast unit tests and ephemeral prototypes."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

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
from anchor.security.acl import is_principal_authorized, matches_metadata_filter
from anchor.store._utils import compute_collection_fingerprint, cosine_similarity_batch

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


class InMemoryStore:
    """Clean hexagonal in-memory implementation of the Store port."""

    def __init__(self) -> None:
        self._collections: dict[tuple[str, str], CollectionInfo] = {}
        self._generations: dict[tuple[str, str, str], IndexGeneration] = {}
        self._documents: dict[tuple[str, str, str, str], DocumentRecord] = {}
        self._chunks: dict[tuple[str, str, str, str], ChunkRecord] = {}

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    def _recompute_collection_state(self, tenant_id: str, collection_id: str) -> CollectionInfo:
        col = self._collections[(tenant_id, collection_id)]
        gen_id = col.active_generation_id
        active_chunks = [
            c
            for (t, cid, gid, _), c in self._chunks.items()
            if t == tenant_id and cid == collection_id and gid == gen_id
        ]
        fp = compute_collection_fingerprint((c.chunk_id, c.acl) for c in active_chunks)
        col.chunk_count = len(active_chunks)
        col.version_fingerprint = fp
        col.updated_at = utc_now()
        gen = self._generations[(tenant_id, collection_id, gen_id)]
        gen.chunk_count = len(active_chunks)
        gen.version_fingerprint = fp
        return col

    async def ensure_collection(
        self,
        tenant_id: str,
        collection_id: str,
        *,
        config_json: dict[str, Any] | None = None,
    ) -> CollectionInfo:
        key = (tenant_id, collection_id)
        if key in self._collections:
            return self._collections[key]
        gen_id = new_id("gen")
        gen = IndexGeneration(
            generation_id=gen_id,
            tenant_id=tenant_id,
            collection_id=collection_id,
            status="active",
            version_fingerprint=compute_collection_fingerprint([]),
            activated_at=utc_now(),
        )
        self._generations[(tenant_id, collection_id, gen_id)] = gen
        col = CollectionInfo(
            tenant_id=tenant_id,
            collection_id=collection_id,
            active_generation_id=gen_id,
            version_fingerprint=gen.version_fingerprint,
            config_json=dict(config_json or {}),
        )
        self._collections[key] = col
        return col

    async def get_collection(self, tenant_id: str, collection_id: str) -> CollectionInfo | None:
        return self._collections.get((tenant_id, collection_id))

    async def list_collections(self, tenant_id: str) -> list[CollectionInfo]:
        return [c for (t, _), c in self._collections.items() if t == tenant_id]

    async def update_collection_settings(
        self, tenant_id: str, collection_id: str, updates: dict[str, Any]
    ) -> CollectionInfo:
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
        for field_name, val in updates.items():
            if hasattr(col, field_name):
                setattr(col, field_name, val)
        col.updated_at = utc_now()
        return col

    async def create_generation(self, tenant_id: str, collection_id: str) -> IndexGeneration:
        if (tenant_id, collection_id) not in self._collections:
            await self.ensure_collection(tenant_id, collection_id)
        gen_id = new_id("gen")
        gen = IndexGeneration(
            generation_id=gen_id,
            tenant_id=tenant_id,
            collection_id=collection_id,
            status="building",
            version_fingerprint=compute_collection_fingerprint([]),
        )
        self._generations[(tenant_id, collection_id, gen_id)] = gen
        return gen

    async def fail_generation(self, tenant_id: str, collection_id: str, generation_id: str) -> None:
        gen = self._generations.get((tenant_id, collection_id, generation_id))
        if gen and gen.status == "building":
            gen.status = "failed"

    async def activate_generation(
        self, tenant_id: str, collection_id: str, generation_id: str,
        *, expected_collection: CollectionInfo | None = None,
    ) -> CollectionInfo:
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
        if expected_collection is not None and col != expected_collection:
            raise GenerationNotFoundError("Collection changed during reindex")
        gen = self._generations.get((tenant_id, collection_id, generation_id))
        if gen is None:
            raise GenerationNotFoundError(f"Generation not found: {generation_id}")
        if gen.status == "failed":
            raise GenerationNotFoundError("Cannot activate a failed generation")
        if gen.status == "building":
            for (t, c, g, doc_id), doc in self._documents.items():
                if (t, c, g) == (tenant_id, collection_id, generation_id):
                    await self.update_document_acl(t, c, doc_id, doc.acl.model_dump())
        prev_gen = self._generations.get((tenant_id, collection_id, col.active_generation_id))
        if prev_gen is not None and prev_gen.generation_id != generation_id:
            prev_gen.status = "retired"
        gen.status = "active"
        gen.activated_at = utc_now()
        col.active_generation_id = generation_id
        return self._recompute_collection_state(tenant_id, collection_id)

    async def rollback_generation(
        self, tenant_id: str, collection_id: str, target_generation_id: str | None = None
    ) -> CollectionInfo:
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            raise CollectionNotFoundError(f"Collection not found: {tenant_id}/{collection_id}")
        if target_generation_id is None:
            candidates = [
                (order, g)
                for order, ((t, cid, _), g) in enumerate(self._generations.items())
                if t == tenant_id
                and cid == collection_id
                and g.generation_id != col.active_generation_id
                and g.status == "retired"
            ]
            if not candidates:
                raise GenerationNotFoundError("No retired generation available to roll back to")
            candidates.sort(key=lambda item: (item[1].activated_at or item[1].created_at, item[0]), reverse=True)
            target_generation_id = candidates[0][1].generation_id
        gen = self._generations.get((tenant_id, collection_id, target_generation_id))
        if gen is None or gen.status != "retired":
            raise GenerationNotFoundError("Rollback requires a retired generation")
        return await self.activate_generation(tenant_id, collection_id, target_generation_id)

    async def list_generations(self, tenant_id: str, collection_id: str) -> list[IndexGeneration]:
        gens = [
            g
            for (t, cid, _), g in self._generations.items()
            if t == tenant_id and cid == collection_id
        ]
        return sorted(gens, key=lambda g: g.created_at, reverse=True)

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
        self._check_write(document.tenant_id, document.collection_id, document.document_id, expected_owner, expected_revision)
        gen = self._generations.get((document.tenant_id, document.collection_id, gen_id))
        if gen is None or gen.status not in {"active", "building"}:
            raise GenerationNotFoundError("Writes require an active or building generation")
        if gen_id == col.active_generation_id:
            await self.update_document_acl(document.tenant_id, document.collection_id, document.document_id, document.acl.model_dump())
        elif expected_owner is not None or expected_revision is not None:
            raise GenerationNotFoundError("Active generation changed during ingestion")
        doc_copy = document.model_copy(update={
            "generation_id": gen_id, "chunk_count": len(chunks), "updated_at": utc_now(),
        })
        self._documents[(doc_copy.tenant_id, doc_copy.collection_id, gen_id, doc_copy.document_id)] = doc_copy

        # Remove existing chunks for this document in this generation
        to_del = [
            k
            for k, c in self._chunks.items()
            if k[0] == doc_copy.tenant_id
            and k[1] == doc_copy.collection_id
            and k[2] == gen_id
            and c.document_id == doc_copy.document_id
        ]
        for k in to_del:
            del self._chunks[k]

        for chunk in chunks:
            c_copy = chunk.model_copy(update={"generation_id": gen_id}, deep=True)
            self._chunks[(c_copy.tenant_id, c_copy.collection_id, gen_id, c_copy.chunk_id)] = c_copy

        if gen_id == col.active_generation_id:
            self._recompute_collection_state(doc_copy.tenant_id, doc_copy.collection_id)
        else:
            gen = self._generations[(doc_copy.tenant_id, doc_copy.collection_id, gen_id)]
            gen_chunks = [
                c
                for (t, cid, gid, _), c in self._chunks.items()
                if t == doc_copy.tenant_id and cid == doc_copy.collection_id and gid == gen_id
            ]
            gen.chunk_count = len(gen_chunks)
            gen.version_fingerprint = compute_collection_fingerprint(
                (c.chunk_id, c.acl) for c in gen_chunks
            )
        return len(chunks), 0

    async def get_existing_chunk_hashes(
        self, tenant_id: str, collection_id: str, generation_id: str
    ) -> dict[str, str]:
        return {
            c.chunk_id: c.source_hash
            for (t, cid, gid, _), c in self._chunks.items()
            if t == tenant_id and cid == collection_id and gid == generation_id
        }

    async def get_document(
        self, tenant_id: str, collection_id: str, document_id: str
    ) -> DocumentRecord | None:
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            return None
        return self._documents.get((tenant_id, collection_id, col.active_generation_id, document_id))

    async def list_documents(
        self, tenant_id: str, collection_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[DocumentRecord]:
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            return []
        docs = [
            d
            for (t, cid, gid, _), d in self._documents.items()
            if t == tenant_id and cid == collection_id and gid == col.active_generation_id and not d.deleted
        ]
        docs.sort(key=lambda d: d.created_at, reverse=True)
        return docs[offset : offset + limit]

    def _refresh_generation(self, tenant_id: str, collection_id: str, generation_id: str) -> None:
        col = self._collections.get((tenant_id, collection_id))
        if col is not None and col.active_generation_id == generation_id:
            self._recompute_collection_state(tenant_id, collection_id)
            return
        gen = self._generations.get((tenant_id, collection_id, generation_id))
        if gen is None:
            return
        gen_chunks = [
            c
            for (t, cid, gid, _), c in self._chunks.items()
            if t == tenant_id and cid == collection_id and gid == generation_id
        ]
        gen.chunk_count = len(gen_chunks)
        gen.version_fingerprint = compute_collection_fingerprint(
            (c.chunk_id, c.acl) for c in gen_chunks
        )

    async def _delete_matching(self, tenant_id: str, collection_id: str, predicate: Any) -> int:
        """Delete matching documents from *every* generation (erasure must survive rollback)."""
        doc_keys = [
            k
            for k, d in self._documents.items()
            if k[0] == tenant_id and k[1] == collection_id and predicate(d)
        ]
        if not doc_keys:
            return 0
        touched = {(k[2], k[3]) for k in doc_keys}
        for k in doc_keys:
            del self._documents[k]
        chunk_keys = [
            k
            for k, c in self._chunks.items()
            if k[0] == tenant_id and k[1] == collection_id and (k[2], c.document_id) in touched
        ]
        for k in chunk_keys:
            del self._chunks[k]
        for gen_id in {g for g, _ in touched}:
            self._refresh_generation(tenant_id, collection_id, gen_id)
        return len({doc_id for _, doc_id in touched})

    def _check_write(self, tenant_id: str, collection_id: str, document_id: str, expected_owner: str | None,
        expected_revision: DocumentRevision | None = None,
    ) -> None:
        from anchor.core.errors import AuthorizationError, DocumentConflictError

        if expected_owner is not None and any(
            d.acl.owner_id != expected_owner for (t, c, _, doc), d in self._documents.items()
            if (t, c, doc) == (tenant_id, collection_id, document_id)
        ):
            raise AuthorizationError("Document ownership changed")

        if expected_revision is not None:
            collection = self._collections.get((tenant_id, collection_id))
            doc = self._documents.get((tenant_id, collection_id, collection.active_generation_id, document_id)) if collection else None
            revision = doc.revision if doc is not None and not doc.deleted else "absent"
            if revision != expected_revision:
                raise DocumentConflictError("Document changed during the request")

    async def delete_document(self, tenant_id: str, collection_id: str, document_id: str, *, expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> int:
        self._check_write(tenant_id, collection_id, document_id, expected_owner, expected_revision)
        return await self._delete_matching(
            tenant_id, collection_id, lambda d: d.document_id == document_id
        )

    async def delete_by_source(self, tenant_id: str, collection_id: str, source_uri: str) -> int:
        return await self._delete_matching(
            tenant_id, collection_id, lambda d: d.source_uri == source_uri
        )

    async def delete_by_owner(self, tenant_id: str, collection_id: str, owner_id: str) -> int:
        return await self._delete_matching(
            tenant_id, collection_id, lambda d: d.acl.owner_id == owner_id
        )

    async def update_document_acl(
        self, tenant_id: str, collection_id: str, document_id: str, acl: dict[str, Any], *, expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
    ) -> bool:
        self._check_write(tenant_id, collection_id, document_id, expected_owner, expected_revision)
        parsed_acl = ACL.model_validate(acl)
        gens = {
            k[2]
            for k, d in self._documents.items()
            if k[0] == tenant_id and k[1] == collection_id and d.document_id == document_id
        }
        if not gens:
            return False
        for k, doc in self._documents.items():
            if k[0] == tenant_id and k[1] == collection_id and doc.document_id == document_id:
                doc.acl = parsed_acl.model_copy(deep=True)
                doc.updated_at = utc_now()
        for (t, cid, _gid, _), chunk in self._chunks.items():
            if t == tenant_id and cid == collection_id and chunk.document_id == document_id:
                chunk.acl = parsed_acl.model_copy(deep=True)
        for gen_id in gens:
            self._refresh_generation(tenant_id, collection_id, gen_id)
        return True

    async def get_document_chunks(
        self,
        tenant_id: str,
        collection_id: str,
        document_id: str,
        *,
        generation_id: str | None = None,
    ) -> list[ChunkRecord]:
        col = self._collections.get((tenant_id, collection_id))
        gen_id = generation_id or (col.active_generation_id if col else None)
        if gen_id is None:
            return []
        out = [
            c
            for (t, cid, gid, _), c in self._chunks.items()
            if t == tenant_id and cid == collection_id and gid == gen_id and c.document_id == document_id
        ]
        out.sort(key=lambda c: (not c.is_parent, c.position, c.chunk_id))
        return [c.model_copy(deep=True) for c in out]

    async def purge_generations(
        self, tenant_id: str, collection_id: str, *, keep_retired: int = 1
    ) -> int:
        retired = sorted(
            (
                (order, g)
                for order, ((t, cid, _), g) in enumerate(self._generations.items())
                if t == tenant_id and cid == collection_id and g.status in ("retired", "failed")
            ),
            key=lambda item: (item[1].activated_at or item[1].created_at, item[0]),
            reverse=True,
        )
        victims = {g.generation_id for _, g in retired[max(0, keep_retired) :]}
        for store in (self._documents, self._chunks):
            for k in [k for k in store if k[0] == tenant_id and k[1] == collection_id and k[2] in victims]:
                del store[k]
        for gid in victims:
            self._generations.pop((tenant_id, collection_id, gid), None)
        return len(victims)

    async def reset_collection(self, tenant_id: str, collection_id: str) -> None:
        doc_keys = [k for k in self._documents if k[0] == tenant_id and k[1] == collection_id]
        for k in doc_keys:
            del self._documents[k]
        chunk_keys = [k for k in self._chunks if k[0] == tenant_id and k[1] == collection_id]
        for k in chunk_keys:
            del self._chunks[k]
        col = self._collections.get((tenant_id, collection_id))
        if col is not None:
            for gen_key in [
                gk
                for gk in self._generations
                if gk[0] == tenant_id and gk[1] == collection_id and gk[2] != col.active_generation_id
            ]:
                del self._generations[gen_key]
            self._recompute_collection_state(tenant_id, collection_id)

    def _eligible_chunks(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        principal: Principal,
        metadata_filter: dict[str, Any] | None,
        require_acl: bool,
        generation_id: str | None,
    ) -> list[ChunkRecord]:
        col = self._collections.get((tenant_id, collection_id))
        if col is None:
            return []
        gen_id = generation_id or col.active_generation_id
        out: list[ChunkRecord] = []
        for (t, cid, gid, _), chunk in self._chunks.items():
            if t != tenant_id or cid != collection_id or gid != gen_id or chunk.is_parent:
                continue
            if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                continue
            if not matches_metadata_filter(chunk.metadata, metadata_filter):
                continue
            out.append(chunk)
        return out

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
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        candidates = self._eligible_chunks(
            tenant_id=tenant_id,
            collection_id=collection_id,
            principal=principal,
            metadata_filter=metadata_filter,
            require_acl=require_acl,
            generation_id=generation_id,
        )
        if not candidates:
            return []

        tokenized_docs = [_tokenize(c.searchable_text) for c in candidates]
        n_docs = len(tokenized_docs)
        avg_dl = sum(len(d) for d in tokenized_docs) / max(n_docs, 1)
        df: Counter[str] = Counter()
        for doc_toks in tokenized_docs:
            df.update(set(doc_toks))

        k1, b = 1.5, 0.75
        scored: list[tuple[float, str, ChunkRecord]] = []
        for chunk, doc_toks in zip(candidates, tokenized_docs, strict=True):
            tf = Counter(doc_toks)
            dl = len(doc_toks)
            score = 0.0
            for term in set(q_tokens):
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
                score += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-9))
            if score > 0.0:
                scored.append((score, chunk.chunk_id, chunk))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            ScoredChunk(
                chunk=chunk,
                sparse_score=score,
                sparse_rank=rank,
                why={"sparse_bm25": round(score, 4), "sparse_rank": rank},
            )
            for rank, (score, _, chunk) in enumerate(scored[:top_k], start=1)
        ]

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
        candidates = [
            c
            for c in self._eligible_chunks(
                tenant_id=tenant_id,
                collection_id=collection_id,
                principal=principal,
                metadata_filter=metadata_filter,
                require_acl=require_acl,
                generation_id=generation_id,
            )
            if c.embedding is not None and len(c.embedding) == len(query_embedding)
        ]
        if not candidates or not any(query_embedding):
            return []
        vecs = [np.asarray(c.embedding, dtype=np.float32) for c in candidates]
        sims = cosine_similarity_batch(query_embedding, vecs)
        scored = sorted(
            zip(sims, candidates, strict=True),
            key=lambda item: (-item[0], item[1].chunk_id),
        )
        return [
            ScoredChunk(
                chunk=chunk,
                dense_score=score,
                dense_rank=rank,
                why={"dense_cosine": round(score, 4), "dense_rank": rank},
            )
            for rank, (score, chunk) in enumerate(scored[:top_k], start=1)
        ]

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
        col = await self.get_collection(tenant_id, collection_id)
        if col is None:
            return []
        out: list[ChunkRecord] = []
        for cid in chunk_ids:
            chunk = self._chunks.get((tenant_id, collection_id, generation_id or col.active_generation_id, cid))
            if chunk is None:
                continue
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
        pos_set = set(positions)
        out: list[ChunkRecord] = []
        for (t, cid, gid, _), chunk in self._chunks.items():
            if (
                t == tenant_id
                and cid == collection_id
                and gid == generation_id
                and chunk.document_id == document_id
                and chunk.position in pos_set
                and not chunk.is_parent
            ):
                if require_acl and not is_principal_authorized(principal, chunk.acl, tenant_id=tenant_id):
                    continue
                out.append(chunk)
        return sorted(out, key=lambda c: c.position)
