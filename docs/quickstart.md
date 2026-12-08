# Anchor Quickstart (Local Zero-Docker Mode)

Get a grounded RAG engine attached and answering questions in under 5 minutes with zero external daemons or Docker containers.

## 1. Install Dependencies & Configure `.env`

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

Anchor automatically reads `.env` at startup and routes generation to whichever provider keys are configured (cascading in priority order if both are set).

## 2. Initialize & Ingest

```bash
uv run anchor init --dir .
uv run anchor ingest ./examples --collection default
```

## 3. Attach an Existing Database Table (Optional)

```bash
uv run anchor attach sqlite:///./app.db --table articles --text-cols title,body --acl-col org_id
```

## 4. Ask & Search from CLI

```bash
uv run anchor search "hybrid RRF k=60"
uv run anchor ask "How does Anchor prevent cross-tenant leaks?"
```

## 5. Run the API Server & Admin Console

```bash
uv run anchor serve --host 127.0.0.1 --port 8000
```

- **Admin Console UI:** `http://127.0.0.1:8000/`
- **OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health / Readiness / Metrics:** `/healthz`, `/readyz`, `/metrics`
- **SSE Streaming:** `POST /v1/answer/stream` (`event: step`, `event: token`, `event: done`)
- **OpenAI-Compatible Endpoint:** `POST /v1/chat/completions`

## 6. Run as an MCP Server

```bash
uv run anchor mcp --transport stdio
```

## 7. Run Evaluation & CI Gates

```bash
uv run anchor eval --config examples/pipeline.yaml --set golden.jsonl --fail-under recall@20=0.85,router_acc=0.90
```
