# Third-Party Software Licenses

`anchor-engine` is distributed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

## 1. Default Core Runtime Dependencies (Permissive / Apache-2.0 Compatible)

Installing `pip install anchor-engine` installs **only** permissive dependencies:

| Package | Purpose | License |
|---|---|---|
| `fastapi` | REST & SSE HTTP server | MIT |
| `uvicorn` | ASGI server | BSD-3-Clause |
| `pydantic` | Data models & YAML validation | MIT |
| `pyyaml` | YAML config loader/dumper | MIT |
| `numpy` | Dense vector math & float32 storage | BSD-3-Clause |
| `scipy` | Sparse/numerical operations | BSD-3-Clause |
| `httpx` | Async HTTP client for LLM APIs & connectors | BSD-3-Clause |
| `pypdf` | Default PDF text & layout parser | BSD-3-Clause |
| `openpyxl` | XLSX spreadsheet parser | MIT |
| `python-pptx` | PPTX slide & speaker-note parser | MIT |
| `lxml` | Safe HTML/XML parsing | BSD-3-Clause |
| `defusedxml` | XXE-safe DOCX XML parsing | PSFL |
| `python-multipart` | Multipart file upload parsing | Apache-2.0 |
| `typer` | CLI entrypoint (`anchor`) | MIT |
| `mcp` | Model Context Protocol server (`MCPServer`) | MIT |
| `opentelemetry-api` | Tracing API | Apache-2.0 |
| `opentelemetry-sdk` | Tracing SDK | Apache-2.0 |
| `asyncer` | Async thread-pool bridge | MIT |
| `pyjwt` | HS256 JWT authentication | MIT |
| `python-dotenv` | `.env` configuration loader | BSD-3-Clause |

*(Transitive dependencies include `starlette`, `sse-starlette`, `httpcore`, `h11`, `anyio`, `certifi` (MPL-2.0 file-level), `cryptography` (Apache-2.0 OR BSD-3-Clause), `click`, `markdown-it-py`, `rich`, `pillow` (MIT-CMU), `protobuf` (BSD-3-Clause), etc.)*

## 2. Optional Extras (`pip install anchor-engine[<extra>]`)

| Extra | Package | License | Legal Notice |
|---|---|---|---|
| `qdrant` | `qdrant-client` | Apache-2.0 | Permissive |
| `redis` | `redis` | MIT | Permissive |
| `local-ml` | `sentence-transformers`, `onnxruntime` | Apache-2.0 / MIT | Permissive |
| `postgres` | `psycopg[binary]` | **LGPL-3.0** | Library copyleft; review LGPL-3.0 if statically bundling |
| `pdf-agpl` | `pymupdf` | **AGPL-3.0 / Commercial** | **Copyleft warning:** NOT installed by default. AGPL-3.0 requires source disclosure for network services unless a commercial Artifex license is held |

## 3. Verifying Your Installed Environment

You can audit installed package licenses at any time in your environment and run Anchor's built-in compliance check:

```bash
anchor compliance
```
