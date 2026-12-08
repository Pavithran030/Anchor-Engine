# Anchor Quickstart (Python Package & Local Zero-Docker Mode)

Get a grounded RAG engine installed and answering questions in minutes with zero external daemons or Docker containers.

## 1. Install the Package

Install into your project environment:

```bash
pip install anchor-engine
# Or build & install from this repository:
# uv build && pip install dist/anchor_engine-0.1.0-py3-none-any.whl
```

For local development from the cloned repository:

```bash
uv sync --python 3.11
```

Copy `.env.example` to `.env` and add whichever API key you want to use (`GEMINI_API_KEY` and/or `GROQ_API_KEY`):

```env
GEMINI_API_KEY=your-gemini-key
GROQ_API_KEY=your-groq-key
# Optional: swap priority order (default: gemini,groq,openai,anthropic,ollama)
ANCHOR_PROVIDER_PREFERENCE=gemini,groq
```

Anchor automatically reads `.env` at startup and routes generation to whichever provider keys are configured (cascading in priority order if both are set). Without external keys, it falls back safely to grounded verbatim excerpts.

## 2. Use Directly Inside Your Python Package

```python
import asyncio
from anchor import AnchorEngine, Principal

async def run_rag() -> None:
    async with AnchorEngine() as rag:
        await rag.ingest_text(
            "# SLA Policy\n\nEnterprise customers receive 99.95% uptime SLA.",
            display_name="sla.md",
            visibility="restricted",
            owner_id="alice",
            allowed_roles=["support"],
        )
        caller = Principal(tenant_id="default", user_id="bob", roles=["support"])
        result = await rag.answer("What is the Enterprise uptime SLA?", principal=caller)
        print(result.answer)

        # Check legal, privacy, security & ethics compliance before production rollout
        report = rag.compliance_report()
        assert report.passed

        # GDPR / CCPA owner erasure
        await rag.erase_owner_data("alice")

asyncio.run(run_rag())
```

## 3. CLI Quickstart & Compliance Check

```bash
uv run anchor compliance --strict
uv run anchor init --dir .
uv run anchor ingest ./examples --collection default
uv run anchor search "hybrid RRF k=60"
uv run anchor ask "How does Anchor prevent cross-tenant leaks?"
```

## 4. Attach an Existing Database Table (Optional)

```bash
uv run anchor attach sqlite:///./app.db --table articles --text-cols title,body --acl-col org_id
```

## 5. Run the API Server & Packaged Admin Console

```bash
uv run anchor serve --host 127.0.0.1 --port 8000
```

- **Admin Console UI:** `http://127.0.0.1:8000/` (bundled inside the wheel!)
- **OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health / Readiness / Metrics:** `/healthz`, `/readyz`, `/metrics`
- **SSE Streaming:** `POST /v1/answer/stream` (`event: step`, `event: token`, `event: done`)
- **OpenAI-Compatible Endpoint:** `POST /v1/chat/completions`

## 6. Run as an MCP Server & CI Eval Gates

```bash
uv run anchor mcp --transport stdio
uv run anchor eval --config examples/pipeline.yaml --set golden.jsonl --fail-under recall@20=0.85,router_acc=0.90
```
