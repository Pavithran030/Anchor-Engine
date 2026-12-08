# Contributing to Anchor

Thank you for contributing to `anchor-engine`!

## License & Developer Certificate of Origin

All contributions are licensed under the **Apache License, Version 2.0** (`LICENSE`).
By submitting a pull request or patch, you certify that you have the legal right to contribute the work under Apache-2.0 (equivalent to the Developer Certificate of Origin v1.1).

## Dependency & Compliance Rules

- Core runtime dependencies in `pyproject.toml` **must remain Apache-2.0 compatible** (MIT, BSD, Apache-2.0, PSFL, ISC, MPL-2.0 file-level). Do not add AGPL or GPL dependencies to core `[project.dependencies]`.
- Never use `pickle` anywhere in storage, caching, or serialization.
- Never commit `.env` files, real API keys, or sensitive fixtures.
- Preserve multi-tenant isolation, ACL-in-query enforcement, and SSRF checks on all new connectors or stores.

## Local Development Setup

```bash
git clone <repo-url>
cd RAG
uv sync --python 3.11
uv run ruff check anchor/ tests/ benchmarks/ examples/
uv run pytest
node --test sdk/js/test.mjs
```

Please keep test coverage passing with zero warnings (`ruff check`) and include targeted tests for every new feature or bug fix.
