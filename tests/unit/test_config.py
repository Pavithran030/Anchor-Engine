"""Unit tests for declarative pipeline-as-code YAML configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from anchor.core.config import PipelineConfig, load_pipeline_config
from anchor.core.errors import ConfigError


@pytest.mark.unit
def test_default_pipeline_config_matches_spec_defaults() -> None:
    cfg = PipelineConfig()
    assert cfg.version == 1
    assert cfg.collection == "default"
    assert cfg.ingestion.pdf.cascade == ["native", "low_level", "ocr"]
    assert cfg.retrieval.fusion.type == "rrf"
    assert cfg.retrieval.fusion.k == 60
    assert cfg.retrieval.lanes.simple.top_k == 3
    assert cfg.retrieval.lanes.complex.top_k == 5
    assert cfg.retrieval.lanes.complex.max_rewrites == 3
    assert cfg.retrieval.grader_failure == "fail_open"
    assert cfg.cache.semantic.threshold == pytest.approx(0.95)
    assert cfg.generation.timeout_s == pytest.approx(30.0)
    assert cfg.generation.total_budget_s == pytest.approx(90.0)
    assert cfg.generation.extractive_fallback is True
    assert cfg.generation.strip_reasoning_tags is True
    assert cfg.security.shield_sources is True


@pytest.mark.unit
def test_load_pipeline_config_interpolates_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_ANCHOR_API_KEY", "secret-token-123")
    monkeypatch.delenv("MISSING_ANCHOR_VAR", raising=False)

    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(
        """
version: 1
collection: support-kb
ingestion:
  pdf: {cascade: [native, low_level, ocr], ocr_dpi: 150}
  chunker: {markdown: header_aware, size: 800, overlap: 100, parent_child: true}
  contextualize: {enabled: false}
retrieval:
  router: {mode: rules_then_classifier}
  lanes:
    simple: {candidates: 20, top_k: 3, grading: confidence_gated}
    complex: {candidates: 30, top_k: 5, grading: confidence_gated_batched, max_rewrites: 3}
  fusion: {type: rrf, k: 60}
  reranker: {model: bge-reranker-base, provider: local, calibrate: true}
  confidence_threshold: auto
  grader_failure: fail_open
cache:
  semantic: {enabled: true, threshold: 0.95, max_entries: 500, scope: [tenant, acl]}
generation:
  providers:
    - {name: primary, type: openai_compatible, policy: trusted-cloud, api_key: "${TEST_ANCHOR_API_KEY}", base_url: "${MISSING_ANCHOR_VAR:-http://127.0.0.1:11434/v1}"}
  timeout_s: 30
  total_budget_s: 90
  extractive_fallback: true
  strip_reasoning_tags: true
  verify: {mode: strict, on_unsupported: abstain}
security:
  acl: required
  shield_sources: true
  allowed_provider_policies: [local, trusted-cloud]
""",
        encoding="utf-8",
    )

    cfg = load_pipeline_config(yaml_path)
    assert cfg.collection == "support-kb"
    assert cfg.ingestion.chunker.parent_child is True
    assert cfg.retrieval.confidence_threshold == "auto"
    assert cfg.generation.providers[0].api_key == "secret-token-123"
    assert cfg.generation.providers[0].base_url == "http://127.0.0.1:11434/v1"


@pytest.mark.unit
def test_load_pipeline_config_rejects_invalid_overlap_and_version(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        """
version: 99
collection: bad
ingestion:
  chunker: {size: 100, overlap: 200}
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_pipeline_config(bad_yaml)
