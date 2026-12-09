"""Local performance and latency sanity tests (no Docker; EmbeddedStore SQLite + FTS5 + NumPy)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from anchor.core.config import PipelineConfig
from anchor.core.models import ACL, ChunkRecord, DocumentRecord, Principal
from anchor.eval.metrics import percentile
from anchor.generate.providers import StaticTestProvider
from anchor.sdk.engine import AnchorEngine

# Shared CI runners (with coverage tracing) are much slower and noisier than a developer machine.
_SLACK = float(os.environ.get("ANCHOR_PERF_SLACK", "3" if os.environ.get("CI") else "1"))


@pytest.mark.performance
async def test_embedded_retrieval_and_cache_hit_meet_latency_targets(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.store.backend = "embedded"
    cfg.store.data_dir = str(tmp_path / "perf_data")
    provider = StaticTestProvider(
        name="fast-mock",
        policy="local",
        handler=lambda msgs, **kw: "Service module 10 handles component 10 latency calibration and error code ERR-110 [Document 1].",
    )
    engine = AnchorEngine(config=cfg, providers=[provider])
    await engine.initialize(warmup=True)

    try:
        col = await engine.store.ensure_collection("default", "perf")
        # Bulk seed 500 chunks directly into EmbeddedStore to measure local retrieval & cache latency
        texts = [
            f"Service module {i} handles component {i % 25} latency calibration and error code ERR-{100 + i}."
            for i in range(500)
        ]
        vecs = await engine.embedder.embed_documents(texts)
        chunks = [
            ChunkRecord(
                chunk_id=f"perf_chunk_{i:04d}",
                tenant_id="default",
                collection_id="perf",
                generation_id=col.active_generation_id,
                document_id=f"perf_doc_{i // 10}",
                position=i % 10,
                text=texts[i],
                display_name=f"Service-{i // 10}.md",
                acl=ACL(visibility="public"),
                embedding=vecs[i],
            )
            for i in range(500)
        ]
        for doc_idx in range(50):
            doc_chunks = chunks[doc_idx * 10 : (doc_idx + 1) * 10]
            await engine.store.upsert_document_and_chunks(
                DocumentRecord(
                    document_id=f"perf_doc_{doc_idx}",
                    tenant_id="default",
                    collection_id="perf",
                    generation_id=col.active_generation_id,
                    source_uri=f"perf/{doc_idx}.md",
                    display_name=f"Service-{doc_idx}.md",
                    content_hash=f"h{doc_idx}",
                    acl=ACL(visibility="public"),
                ),
                doc_chunks,
            )

        principal = Principal(tenant_id="default", user_id="bench")
        search_latencies: list[float] = []
        for idx in range(15):
            t0 = time.perf_counter()
            res = await engine.search(
                f"error code ERR-{105 + idx} latency calibration",
                principal=principal,
                collection_id="perf",
                top_k=5,
            )
            search_latencies.append((time.perf_counter() - t0) * 1000.0)
            assert len(res.results) >= 1

        p95_search = percentile(search_latencies, 95)
        assert p95_search < 300.0 * _SLACK, f"p95 search latency too high: {p95_search:.2f}ms"

        # Prime cache then measure cache hit latency (< 50 ms target)
        first = await engine.answer(
            "What handles ERR-110 latency calibration?",
            principal=principal,
            collection_id="perf",
        )
        assert first.cache_hit is False

        cache_latencies: list[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            hit = await engine.answer(
                "What handles ERR-110 latency calibration?",
                principal=principal,
                collection_id="perf",
            )
            cache_latencies.append((time.perf_counter() - t0) * 1000.0)
            assert hit.cache_hit is True

        p95_cache = percentile(cache_latencies, 95)
        assert p95_cache < 50.0 * _SLACK, f"p95 cache hit latency too high: {p95_cache:.2f}ms"
    finally:
        await engine.close()
