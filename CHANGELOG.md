# Changelog

## 0.1.0 (2026-12-08)

- Initial release of `anchor-engine` on branch `rag-pack` as an installable Apache-2.0 Python package (`pip install anchor-engine`).
- **Storage & Security:** SQLite WAL + FTS5 hybrid store (`EmbeddedStore`, zero `pickle`), immutable index generations & atomic rollback, mandatory tenant partitioning, ACL-in-query filtering, scoped semantic cache, PII detection/redaction, prompt-injection scanning, SSRF protection, constant-time admin key & JWT auth, SQLite audit log.
- **Ingestion & Parsing:** Replaced core AGPL `pymupdf` dependency with permissive `pypdf` (`BSD-3-Clause`) for the default 3-tier PDF cascade (keeping `[pdf-agpl]` opt-in), plus DOCX, PPTX, XLSX, HTML, Markdown, CSV, JSON/JSONL, Python AST, and `LocalFilesystemConnector`, `GitRepoConnector`, `SQLTableConnector`, ethical `robots.txt`-aware `WebCrawlerConnector`, and `PushApiConnector`.
- **CRAG Control & Generation:** Adaptive routing (`no_retrieval`, `simple`, `complex`, opt-in `agentic`), RRF fusion (`k=60`), calibrated reranking, confidence-gated batched grading, bounded rewrites, auto `.env` provider discovery (`GeminiProvider`, `GroqProvider`, `OpenAICompatibleProvider`, `AnthropicProvider`, `OllamaProvider`), data-policy tags, claim verification, and verbatim extractive fallback.
- **Package Ergonomics & Compliance:** Public top-level exports in `anchor`, PEP 561 `py.typed`, async context manager (`async with AnchorEngine()`), `ingest_text()`, `erase_owner_data()`, bundled Admin Console assets inside wheels, `evaluate_compliance()` & `anchor compliance` preflight check, plus `NOTICE`, `THIRD_PARTY_LICENSES.md`, `PRIVACY.md`, `ETHICS.md`, and `MODEL_CARD.md`.
