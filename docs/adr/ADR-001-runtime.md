# ADR-001: Runtime Language, Framework, and Local-First Execution Footprint

- **Status:** Accepted
- **Date:** 2026-12-08
- **Context:** Anchor needs to run as a standalone, drop-in RAG engine across three footprints (embedded, single-node, scalable) with strong PDF/document parsing, ML/embedding ecosystem support, async concurrency, SSE streaming, and MCP server support. For the current phase, all development and verification must run **locally on a workstation without Docker or external container daemons**.
- **Decision:**
  - Use **Python 3.11+** with **FastAPI** (`>=0.141.0` with native `EventSourceResponse` / `ServerSentEvent`, `app.frontend()`, `Annotated` dependencies, and `max_body_size`) and `asyncio` + worker threads (`anyio.to_thread` / `asyncer`) for CPU-bound parsing and scoring.
  - Manage dependencies and scripts reproducibly with **uv** (`pyproject.toml` + `uv.lock`).
  - Defer Dockerfiles, Compose stacks, Helm charts, and container-based integration tests (`testcontainers`) until local verification is complete.
- **Consequences:**
  - Single-process embedded mode starts in seconds via `anchor serve` or in-process `AnchorEngine`.
  - CPU-heavy operations (PyMuPDF parsing, embedding inference, reranking) must never block the FastAPI event loop; they run inside bounded worker thread pools.
  - Future container packaging can wrap the exact same ASGI entrypoint (`anchor.api.app:create_app`) without code changes.
