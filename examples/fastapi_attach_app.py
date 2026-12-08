"""Example: attaching AnchorEngine in-process to an existing FastAPI service."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from anchor.core.config import PipelineConfig
from anchor.core.models import ACL, DocumentInput, Principal
from anchor.sdk import AnchorEngine

cfg = PipelineConfig()
cfg.store.data_dir = ".anchor_data_example"
engine = AnchorEngine(config=cfg)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await engine.initialize(warmup=True)
    await engine.ingest(
        DocumentInput(
            document_id="faq-1",
            tenant_id="acme",
            collection_id="support",
            source_uri="internal://faq.md",
            display_name="Support FAQ",
            content="Customers on the Pro plan receive 99.9% uptime SLA and 24h support.",
            acl=ACL(visibility="restricted", allowed_roles=["support", "customer"]),
        )
    )
    try:
        yield
    finally:
        await engine.close()


app = FastAPI(title="Existing App + Anchor RAG", lifespan=lifespan)


@app.get("/ask")
async def ask_support(q: str, user_id: str = "u1", role: str = "customer") -> dict[str, object]:
    res = await engine.answer(
        q,
        principal=Principal(tenant_id="acme", user_id=user_id, roles=[role]),
        collection_id="support",
    )
    return {
        "answer": res.answer,
        "lane": res.lane,
        "trace_id": res.trace_id,
        "citations": [c.model_dump() for c in res.citations],
    }
