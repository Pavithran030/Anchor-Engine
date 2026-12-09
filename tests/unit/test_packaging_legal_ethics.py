"""Tests for package API ergonomics, GDPR erasure, compliance checks, and crawler ethics."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

import anchor
from anchor import (
    ACL,
    AnchorEngine,
    ComplianceReport,
    PipelineConfig,
    Principal,
    __version__,
    evaluate_compliance,
)
from anchor.cli.main import app as cli_app
from anchor.core.errors import IngestionError
from anchor.ingest.connectors import WebCrawlerConnector
from anchor.security.auth import AuthManager


@pytest.mark.unit
def test_public_package_exports_and_py_typed() -> None:
    import importlib.metadata

    assert __version__ == importlib.metadata.version("anchor-rag")
    assert hasattr(anchor, "AnchorEngine")
    assert hasattr(anchor, "AnchorClient")
    assert hasattr(anchor, "AsyncAnchorClient")
    assert hasattr(anchor, "evaluate_compliance")
    assert hasattr(anchor, "create_app")
    assert callable(anchor.create_app)

    pkg_dir = Path(anchor.__file__).resolve().parent
    assert (pkg_dir / "py.typed").exists()
    assert (pkg_dir / "_console" / "index.html").exists()


@pytest.mark.unit
async def test_engine_context_manager_ingest_text_and_gdpr_erasure(
    tmp_path: Path,
) -> None:
    cfg = PipelineConfig()
    cfg.store.backend = "embedded"
    cfg.store.data_dir = str(tmp_path / "data")
    cfg.ingestion.pii_mode = "redact"

    async with AnchorEngine(config=cfg) as rag:
        res = await rag.ingest_text(
            "Alice works on Project Helios in Zurich.",
            display_name="helios.md",
            owner_id="alice",
            visibility="restricted",
            allowed_roles=["eng"],
        )
        assert res.chunks_written > 0

        caller = Principal(tenant_id="default", user_id="bob", roles=["eng"])
        found = await rag.search("Project Helios", principal=caller)
        assert len(found.results) >= 1

        # Verify compliance report passes cleanly with redact PII mode
        report = rag.compliance_report()
        assert isinstance(report, ComplianceReport)
        assert report.passed is True
        assert report.strict_passed is True

        # GDPR / CCPA owner erasure removes owner's data and logs erasure audit event
        deleted = await rag.erase_owner_data("alice", tenant_id="default")
        assert deleted == 1  # documents erased (across every index generation)

        after = await rag.search("Project Helios", principal=caller)
        assert after.results == []

        audit_events = [
            e
            for e in await rag.audit_logger.query_events(tenant_id="default")
            if e.action == "erase_owner_data"
        ]
        assert len(audit_events) == 1
        assert audit_events[0].outcome == "deleted_documents=1"
        # The data subject's identity is pseudonymized everywhere in the audit log
        all_events = await rag.audit_logger.query_events(tenant_id="default", limit=500)
        assert all(e.user_id != "alice" for e in all_events)


@pytest.mark.security
def test_compliance_evaluator_detects_legal_privacy_and_network_risks() -> None:
    # Default config passes baseline checks with a warning on pii_mode='detect'
    default_report = evaluate_compliance(PipelineConfig())
    assert default_report.passed is True
    assert default_report.strict_passed is False

    # Unsafe config fails compliance checks
    risky = PipelineConfig()
    risky.ingestion.pdf.engine = "pymupdf"
    risky.ingestion.pii_mode = "off"
    risky.security.acl = "optional"
    risky.security.cors_origins = ["*"]
    risky.security.allowed_provider_policies = ["local", "public-free-tier"]

    bad_report = evaluate_compliance(
        risky,
        host="0.0.0.0",
        allow_anonymous=True,
        auth_manager=AuthManager(allow_anonymous=True),
    )
    assert bad_report.passed is False
    by_code = {f.code: f for f in bad_report.findings}
    assert by_code["LEGAL_PDF_ENGINE"].severity == "warn"
    assert by_code["PRIVACY_PII_GATE"].severity == "fail"
    assert by_code["SECURITY_ACL_ENFORCEMENT"].severity == "fail"
    assert by_code["SECURITY_NETWORK_AUTH"].severity == "fail"


@pytest.mark.unit
def test_cli_compliance_command_passes_with_strict_pipeline_yaml(tmp_path: Path) -> None:
    strict_yaml = tmp_path / "pipeline.yaml"
    strict_yaml.write_text(
        """
version: 1
collection: strict-check
ingestion:
  pdf:
    engine: pypdf
  pii_mode: redact
  injection_mode: sanitize
generation:
  verify:
    mode: strict
    on_unsupported: abstain
security:
  acl: required
  shield_sources: true
  allowed_provider_policies: [local, trusted-cloud]
""",
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(cli_app, ["compliance", "--config", str(strict_yaml), "--strict"])
    assert res.exit_code == 0, res.output
    assert "fail=0" in res.output


@pytest.mark.security
async def test_web_crawler_respects_robots_and_identifies_user_agent() -> None:
    seen_headers: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append((str(request.url), request.headers.get("user-agent", "")))
        if request.url.path == "/robots.txt":
            return httpx.Response(
                200,
                text="User-agent: *\nDisallow: /private/\nAllow: /public/\n",
            )
        if request.url.path == "/public/guide.html":
            return httpx.Response(
                200,
                text="<html><body><h1>Guide</h1><p>Allowed public docs.</p></body></html>",
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    crawler = WebCrawlerConnector()

    # Allowed page succeeds and sends honest anchor-rag User-Agent
    docs = await crawler.fetch_documents(
        {
            "urls": ["https://example.org/public/guide.html"],
            "allowed_domains": ["example.org"],
            "resolve_dns": False,
            "transport": transport,
            "acl": ACL(visibility="public").model_dump(),
        }
    )
    assert len(docs) == 1
    assert docs[0].metadata["robots_checked"] is True
    assert any(url.endswith("/robots.txt") for url, _ in seen_headers)
    assert all(ua.startswith("anchor-rag/") for _, ua in seen_headers)

    # Disallowed path raises IngestionError by default
    with pytest.raises(IngestionError, match="robots.txt"):
        await crawler.fetch_documents(
            {
                "urls": ["https://example.org/private/secret.html"],
                "allowed_domains": ["example.org"],
                "resolve_dns": False,
                "transport": transport,
            }
        )

    # Disallowed path with on_robots_disallow='skip' safely skips without fetching content
    skipped = await crawler.fetch_documents(
        {
            "urls": ["https://example.org/private/secret.html"],
            "allowed_domains": ["example.org"],
            "resolve_dns": False,
            "on_robots_disallow": "skip",
            "transport": transport,
        }
    )
    assert skipped == []
