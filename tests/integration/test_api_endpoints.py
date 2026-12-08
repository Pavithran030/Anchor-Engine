"""Integration tests for FastAPI REST endpoints, auth, security headers, and admin endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from anchor.api.app import create_app
from anchor.core.config import PipelineConfig
from anchor.security.auth import AuthManager


@pytest.mark.integration
def test_api_health_auth_ingest_search_answer_and_admin_endpoints(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.store.backend = "embedded"
    cfg.store.data_dir = str(tmp_path / "data")
    auth = AuthManager(
        api_keys_raw="eng-key:acme:alice:eng;hr-key:acme:bob:hr",
        admin_key="admin-secret-xyz",
        allow_anonymous=False,
    )
    app = create_app(config=cfg, auth_manager=auth)

    with TestClient(app) as client:
        # Health & readiness + security headers
        hz = client.get("/healthz")
        assert hz.status_code == 200
        assert hz.headers["x-content-type-options"] == "nosniff"
        assert hz.headers["x-frame-options"] == "DENY"

        rz = client.get("/readyz")
        assert rz.status_code == 200
        assert rz.json()["ready"] is True

        # Unauthenticated request rejected with 401
        unauth = client.post("/v1/search", json={"query": "hello"})
        assert unauth.status_code == 401

        # Create collection + ingest restricted HR doc and public Eng doc
        eng_headers = {"X-API-Key": "eng-key"}
        hr_headers = {"X-API-Key": "hr-key"}

        r_ing1 = client.post(
            "/v1/documents",
            headers=hr_headers,
            json={
                "collection_id": "kb",
                "display_name": "HR Payroll.md",
                "source_uri": "/internal/hr/payroll.md",
                "content": "Payroll runs on the 25th of every month for all salaried staff.",
                "acl": {"visibility": "restricted", "allowed_roles": ["hr"]},
            },
        )
        assert r_ing1.status_code == 200

        r_ing2 = client.post(
            "/v1/documents",
            headers=eng_headers,
            json={
                "collection_id": "kb",
                "display_name": "Deploy Guide.md",
                "source_uri": "/internal/eng/deploy.md",
                "content": "Deployments use atomic index generations and roll back in one command.",
                "acl": {"visibility": "public"},
            },
        )
        assert r_ing2.status_code == 200

        # Engineer searching for payroll MUST NOT see HR doc
        s_eng = client.post(
            "/v1/search",
            headers=eng_headers,
            json={"collection_id": "kb", "query": "payroll salaried staff"},
        )
        assert s_eng.status_code == 200
        s_data = s_eng.json()
        assert s_data["trace_id"].startswith("tr_")
        assert s_data["index_generation"].startswith("gen_")
        assert all("Payroll" not in r["chunk"]["text"] for r in s_data["results"])

        # HR searching & answering finds HR doc, with shielded source paths
        a_hr = client.post(
            "/v1/answer",
            headers=hr_headers,
            json={"collection_id": "kb", "query": "When does payroll run?"},
        )
        assert a_hr.status_code == 200
        a_data = a_hr.json()
        assert "25th" in a_data["answer"]
        assert "/internal/hr/payroll.md" not in a_data["answer"]
        assert a_data["trace_id"].startswith("tr_")
        assert a_data["lane"] in {"simple", "complex", "cache"}
        assert a_data["index_generation"].startswith("gen_")

        # Admin endpoints reject bad key, allow constant-time match
        assert client.get("/v1/admin/audit", headers={"X-Admin-Key": "wrong"}).status_code == 403
        audit = client.get("/v1/admin/audit", headers={"X-Admin-Key": "admin-secret-xyz"})
        assert audit.status_code == 200
        assert len(audit.json()["events"]) >= 2

        # Metrics & Console UI served cleanly
        assert client.get("/metrics").status_code == 403
        m_resp = client.get("/metrics", headers={"X-Admin-Key": "admin-secret-xyz"})
        assert m_resp.status_code == 200
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "Anchor" in ui_resp.text
