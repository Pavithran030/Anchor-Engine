"""Unit tests for lane-aware evaluation metrics, CI gates, synthetic generator, and AutoTune v1."""

from __future__ import annotations

from pathlib import Path

import pytest

from anchor.core.config import PipelineConfig
from anchor.core.models import ACL, ChunkRecord, DocumentInput, Principal
from anchor.eval.autotune import run_autotune
from anchor.eval.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from anchor.eval.runner import EvalItem, check_ci_thresholds, evaluate_engine, load_eval_dataset
from anchor.eval.synthetic import estimate_synthetic_cost, generate_synthetic_eval_items
from anchor.ingest.parsers import ParsedDocument, ParsedSegment
from anchor.sdk.engine import AnchorEngine


@pytest.mark.unit
def test_ir_ranking_metrics_and_ci_threshold_gate() -> None:
    rel = {"d1", "d3"}
    ret = ["d2", "d1", "d4", "d3"]
    assert precision_at_k(rel, ret, 2) == pytest.approx(0.5)
    assert recall_at_k(rel, ret, 4) == pytest.approx(1.0)
    assert reciprocal_rank(rel, ret) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(rel, ret, 4) < 1.0


@pytest.mark.unit
async def test_eval_runner_synthetic_gen_and_autotune(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    engine = AnchorEngine(config=cfg)
    await engine.initialize()
    try:
        docs = [
            DocumentInput(
                document_id="doc-auth",
                tenant_id="default",
                collection_id="kb",
                source_uri="docs/auth.md",
                display_name="Auth Guide",
                content="# Authentication\n\nAnchor uses constant-time HMAC comparison for admin keys and JWT HS256 for user sessions.",
                acl=ACL(visibility="public"),
            ),
            DocumentInput(
                document_id="doc-cache",
                tenant_id="default",
                collection_id="kb",
                source_uri="docs/cache.md",
                display_name="Cache Spec",
                content="# Semantic Cache\n\nCache keys include tenant_id, acl_scope_hash, collection_version, and index_generation with 0.95 cosine threshold.",
                acl=ACL(visibility="public"),
            ),
        ]
        for d in docs:
            await engine.ingest(d)

        # Cost preview + synthetic eval generation
        sample_chunks = [
            ChunkRecord(
                chunk_id="c1",
                tenant_id="default",
                collection_id="kb",
                generation_id="g1",
                document_id="doc-auth",
                text="Anchor uses constant-time HMAC comparison for admin keys.",
                display_name="Auth Guide",
                acl=ACL(visibility="public"),
            ),
            ChunkRecord(
                chunk_id="c2",
                tenant_id="default",
                collection_id="kb",
                generation_id="g1",
                document_id="doc-cache",
                text="Cache keys include tenant_id and acl_scope_hash.",
                display_name="Cache Spec",
                acl=ACL(visibility="public"),
            ),
        ]
        cost_est = estimate_synthetic_cost(num_chunks=len(sample_chunks), use_llm=False)
        assert cost_est["estimated_llm_calls"] == 0
        synth_items = generate_synthetic_eval_items(sample_chunks, max_questions=4)
        assert len(synth_items) >= 2
        assert any(it.unanswerable for it in synth_items)

        # JSONL loading
        golden_file = tmp_path / "golden.jsonl"
        golden_file.write_text(
            '{"id":"q1","question":"What does Anchor use for admin keys?","expected_answer":"constant-time HMAC comparison","relevant_doc_ids":["doc-auth"],"expected_lane":"simple"}\n'
            '{"id":"q2","question":"What is included in cache keys?","expected_answer":"tenant_id acl_scope_hash collection_version","relevant_doc_ids":["doc-cache"],"expected_lane":"simple"}\n',
            encoding="utf-8",
        )
        loaded = load_eval_dataset(golden_file)
        assert len(loaded) == 2

        report = await evaluate_engine(engine=engine, items=loaded, collection_id="kb")
        assert report.total_queries == 2
        assert report.recall_at_20 >= 0.99
        assert "simple" in report.by_lane
        assert check_ci_thresholds(report, {"recall@20": 0.85, "router_acc": 0.90}) == []
        failures = check_ci_thresholds(report, {"recall@20": 1.01})
        assert len(failures) == 1

        # AutoTune v1 Pareto optimization
        tune_report = await run_autotune(
            base_config=cfg,
            documents=docs,
            eval_items=[EvalItem.model_validate(x.model_dump()) for x in loaded],
            collection_id="kb",
            max_trials=4,
        )
        assert len(tune_report.pareto_front) >= 1
        assert "confidence_threshold" in tune_report.recommended_yaml
        assert 0.0 <= tune_report.best_candidate.calibrated_tau <= 1.0
    finally:
        await engine.close()


@pytest.mark.unit
async def test_autotune_api_rechunks_indexed_text_without_reparsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anchor.api.routes import trigger_autotune
    from anchor.api.schemas import AutoTuneRequest

    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    cfg.security.allowed_provider_policies = ["local"]
    cfg.ingestion.chunker.parent_child = False
    cfg.ingestion.chunker.size = 40
    cfg.ingestion.chunker.overlap = 10
    long_text = "".join(chr(65 + i % 26) + str(i).zfill(3) for i in range(30))
    inputs = [
        ("report.pdf", "application/pdf", ParsedSegment("Photon detection method.", page=2, section_path="Methods")),
        ("workbook.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
         ParsedSegment("| Code | Value |\n| --- | --- |\n| H | 19 |", page=3, section_path="Measurements", is_table=True)),
        ("notes.md", "text/markdown", ParsedSegment(long_text, section_path="Notes")),
    ]

    async def inspect_trials(**kwargs):
        corpus = kwargs["parsed_documents"]
        for name, mime, expected in inputs:
            assert corpus[name].mime_type == mime
            [actual] = corpus[name].segments
            assert (actual.text, actual.page, actual.section_path, actual.is_table) == (
                expected.text, expected.page, expected.section_path, expected.is_table,
            )
        return await run_autotune(**kwargs)

    monkeypatch.setattr("anchor.api.routes.run_autotune", inspect_trials)
    async with AnchorEngine(config=cfg, providers=[]) as engine:
        for name, mime, segment in inputs:
            await engine.ingestion.ingest_document(
                DocumentInput(document_id=name, source_uri=name, display_name=name, collection_id="kb",
                              acl=ACL(visibility="public")),
                parsed_document=ParsedDocument([segment], mime_type=mime),
            )
        report = await trigger_autotune(
            AutoTuneRequest(collection_id="kb", max_trials=2, items=[
                {"question": "What is the photon detection method?", "relevant_doc_ids": ["report.pdf"]},
            ]), engine, Principal(tenant_id="default", user_id="operator", is_admin=True),
        )
    assert len(report["all_trials"]) == 2
    assert all(trial["recall_at_20"] == 1 for trial in report["all_trials"])
