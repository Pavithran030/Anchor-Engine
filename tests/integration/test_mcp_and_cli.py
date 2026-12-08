"""Integration tests for FastMCP server tools, Python SDK, and Typer CLI."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from anchor.cli.main import app as cli_app
from anchor.core.config import PipelineConfig
from anchor.mcp.server import create_mcp_server
from anchor.sdk.engine import AnchorEngine


@pytest.mark.integration
async def test_mcp_server_tools_execute_against_engine(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.store.backend = "embedded"
    cfg.store.data_dir = str(tmp_path / "mcp_data")
    engine = AnchorEngine(config=cfg)
    await engine.initialize()
    try:
        mcp = create_mcp_server(engine=engine)
        ingest_out = await mcp.call_tool(
            "anchor_ingest_text",
            {
                "params": {
                    "collection_id": "kb",
                    "display_name": "MCP Doc",
                    "text": "Anchor exposes stdio and HTTP FastMCP tools for agentic IDEs.",
                    "visibility": "public",
                }
            },
        )
        assert ingest_out is not None

        search_out = await mcp.call_tool(
            "anchor_search",
            {"params": {"query": "FastMCP tools", "collection_id": "kb", "top_k": 3}},
        )
        assert search_out is not None

        answer_out = await mcp.call_tool(
            "anchor_answer",
            {"params": {"query": "What MCP tools does Anchor expose?", "collection_id": "kb"}},
        )
        assert answer_out is not None
    finally:
        await engine.close()


@pytest.mark.integration
def test_cli_init_ingest_attach_ask_and_eval_ci_gate(tmp_path: Path) -> None:
    runner = CliRunner()
    work_dir = tmp_path / "cli_proj"
    work_dir.mkdir()
    cfg_path = work_dir / "pipeline.yaml"

    # 1. anchor init
    res_init = runner.invoke(cli_app, ["init", "--dir", str(work_dir)])
    assert res_init.exit_code == 0, res_init.output
    assert cfg_path.exists()

    # 2. Create corpus file & ingest via CLI
    corpus_dir = work_dir / "docs"
    corpus_dir.mkdir()
    (corpus_dir / "faq.md").write_text(
        "# Anchor CLI\n\nAnchor runs locally with SQLite FTS5 and zero Docker containers.",
        encoding="utf-8",
    )
    res_ingest = runner.invoke(
        cli_app,
        ["ingest", str(corpus_dir), "--config", str(cfg_path), "--collection", "default"],
    )
    assert res_ingest.exit_code == 0, res_ingest.output

    # 3. anchor attach against a local SQLite DB table
    ext_db = work_dir / "app.db"
    conn = sqlite3.connect(ext_db)
    conn.execute("CREATE TABLE articles (id INTEGER PRIMARY KEY, title TEXT, body TEXT, org_id TEXT)")
    conn.execute(
        "INSERT INTO articles VALUES (1, 'Onboarding', 'Attach existing relational tables in minutes.', 'public')"
    )
    conn.commit()
    conn.close()

    res_attach = runner.invoke(
        cli_app,
        [
            "attach",
            f"sqlite:///{ext_db}",
            "--table",
            "articles",
            "--text-cols",
            "title,body",
            "--config",
            str(cfg_path),
            "--collection",
            "default",
        ],
    )
    assert res_attach.exit_code == 0, res_attach.output

    # 4. anchor ask
    res_ask = runner.invoke(
        cli_app,
        ["ask", "How does Anchor run locally?", "--config", str(cfg_path), "--json"],
    )
    assert res_ask.exit_code == 0, res_ask.output
    ask_payload = json.loads(res_ask.output)
    assert "SQLite" in ask_payload["answer"]
    assert ask_payload["trace_id"].startswith("tr_")

    # 5. anchor eval CI gate pass & fail
    golden = work_dir / "golden.jsonl"
    golden.write_text(
        json.dumps(
            {
                "id": "g1",
                "question": "How does Anchor run locally?",
                "expected_answer": "SQLite FTS5 zero Docker",
                "relevant_doc_ids": [],
                "expected_lane": "simple",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    res_eval_ok = runner.invoke(
        cli_app,
        ["eval", "--config", str(cfg_path), "--set", str(golden), "--fail-under", "router_acc=0.90"],
    )
    assert res_eval_ok.exit_code == 0, res_eval_ok.output

    res_eval_fail = runner.invoke(
        cli_app,
        ["eval", "--config", str(cfg_path), "--set", str(golden), "--fail-under", "faithfulness=0.9999"],
    )
    assert res_eval_fail.exit_code != 0
