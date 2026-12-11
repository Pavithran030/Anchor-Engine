# Anchor RAG

Anchor is a local-first retrieval-augmented generation (RAG) engine for Python. It combines keyword and vector search, applies document permissions during retrieval, and answers with citations or declines when it cannot find enough evidence.

Start with a local SQLite index and no model API key. Use Anchor as a Python library, from the command line, or through its HTTP and MCP servers. The project is in beta.

## Install

Requires Python 3.11 or later. The distribution is named `anchor-rag`. The Python import and CLI command are both `anchor`.

```bash
python -m pip install anchor-rag
```

## Quick start

This example uses an in-memory index and the built-in extractive fallback. It returns a cited passage without calling a model provider.

```python
import asyncio

from anchor import AnchorEngine, PipelineConfig


async def main():
    config = PipelineConfig()
    config.store.backend = "memory"

    async with AnchorEngine(config=config, providers=[]) as engine:
        await engine.ingest_text(
            "Customers can request a refund within 30 days of purchase.",
            display_name="refund-policy.txt",
            visibility="public",
        )
        response = await engine.answer("How long do customers have to request a refund?")
        print(response.answer)
        for citation in response.citations:
            print(f"[{citation.ref_id}] {citation.display_name}")


asyncio.run(main())
```

For a persistent local index and web console, run the following in a new project directory.

```bash
anchor init
python -c "from pathlib import Path; Path('policy.txt').write_text('Customers can request a refund within 30 days of purchase.', encoding='utf-8')"
anchor ingest policy.txt
anchor serve
```

Open the [web console](http://127.0.0.1:8000/) or the [interactive API docs](http://127.0.0.1:8000/docs). In the same workspace, use `anchor ask "What is the refund window?"` to query the local index from the CLI or `anchor mcp` to start the stdio MCP server.

## Features

- **Hybrid retrieval** combines BM25 keyword search and vector similarity with reciprocal rank fusion and reranking.
- **Access control** applies tenant and document permissions before results reach the reranker or model when ACL enforcement is enabled.
- **Grounded answers** cite retrieved evidence. The pipeline can retry weak retrieval with a rewritten query and decline when evidence remains insufficient.
- **Provider policy** restricts which model providers a collection can use. Configure Gemini, Groq, OpenAI-compatible APIs, Anthropic, or Ollama, or use the built-in extractive fallback.
- **Ingestion and evaluation** cover formats such as Markdown, HTML, PDF, and Office documents. Evaluation and AutoTune help measure and adjust retrieval and answer behavior.
- **Interfaces** include an async Python SDK, CLI, REST API, server-sent events, an OpenAI-compatible chat endpoint, and MCP.

## Configuration and deployment

`anchor init` creates `pipeline.yaml` and a local data directory. To enable model generation, configure a provider in the YAML file or start with the [example environment file](https://github.com/Pavithran030/anchor-rag/blob/main/.env.example). The server defaults to loopback for local development. Before exposing it to a network, configure API keys or JWT authentication and use `anchor serve --require-auth`. Operator endpoints use a separate `X-Admin-Key`.

The default setup needs no external database. Install an extra and configure the associated backend when needed.

| Extra | Adds |
| --- | --- |
| `postgres` | PostgreSQL storage with pgvector support |
| `qdrant` | Qdrant vector search backed by SQLite document storage |
| `redis` | Redis semantic cache |
| `local-ml` | Local sentence-transformer embeddings and cross-encoder reranking |
| `all` | PostgreSQL, Qdrant, and Redis extras |
| `pdf-agpl` | Optional PyMuPDF support for scanned PDF rendering, subject to its AGPL or commercial license |

For example, install PostgreSQL support with `python -m pip install "anchor-rag[postgres]"`. Run one API worker per deployment because jobs, source registrations, audit records, and rate limits depend on local state.

## Project links

- [Source and issue tracker](https://github.com/Pavithran030/anchor-rag)
- [Changelog](https://github.com/Pavithran030/anchor-rag/blob/main/CHANGELOG.md)
- [Security and vulnerability reporting](https://github.com/Pavithran030/anchor-rag/blob/main/SECURITY.md)
- [Privacy, data policies, and erasure](https://github.com/Pavithran030/anchor-rag/blob/main/PRIVACY.md)
- [Contributing](https://github.com/Pavithran030/anchor-rag/blob/main/CONTRIBUTING.md)
- [Apache 2.0 license](https://github.com/Pavithran030/anchor-rag/blob/main/LICENSE) and [third-party notices](https://github.com/Pavithran030/anchor-rag/blob/main/THIRD_PARTY_LICENSES.md)
