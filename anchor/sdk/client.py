"""Python sync and async HTTP SDK clients for attaching to an Anchor server."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx


class AsyncAnchorClient:
    """Async Python SDK client for Anchor REST and SSE APIs."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        admin_key: str | None = None,
        timeout_s: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.admin_key = admin_key
        self.timeout_s = timeout_s
        self._external_client = http_client

    def _headers(self, *, admin: bool = False) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        if admin and self.admin_key:
            headers["X-Admin-Key"] = self.admin_key
        return headers

    async def _request(self, method: str, path: str, *, json_body: Any = None, admin: bool = False) -> Any:
        if self._external_client is not None:
            resp = await self._external_client.request(
                method,
                f"{self.base_url}{path}",
                headers=self._headers(admin=admin),
                json=json_body,
            )
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.request(
                method,
                f"{self.base_url}{path}",
                headers=self._headers(admin=admin),
                json=json_body,
            )
            resp.raise_for_status()
            return resp.json()

    async def ingest_text(
        self,
        *,
        text: str,
        display_name: str,
        collection_id: str = "default",
        source_uri: str | None = None,
        visibility: str = "restricted",
        allowed_roles: list[str] | None = None,
        allowed_users: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "collection_id": collection_id,
            "display_name": display_name,
            "source_uri": source_uri or f"sdk://{display_name}",
            "content": text,
            "metadata": metadata or {},
            "acl": {
                "visibility": visibility,
                "allowed_roles": allowed_roles or [],
                "allowed_users": allowed_users or [],
            },
        }
        return await self._request("POST", "/v1/documents", json_body=payload)

    async def search(
        self,
        *,
        query: str,
        collection_id: str = "default",
        top_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "collection_id": collection_id}
        if top_k is not None:
            payload["top_k"] = top_k
        if metadata_filter is not None:
            payload["metadata_filter"] = metadata_filter
        return await self._request("POST", "/v1/search", json_body=payload)

    async def answer(
        self,
        *,
        query: str,
        collection_id: str = "default",
        metadata_filter: dict[str, Any] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "collection_id": collection_id}
        if metadata_filter is not None:
            payload["metadata_filter"] = metadata_filter
        if conversation_history is not None:
            payload["conversation_history"] = conversation_history
        return await self._request("POST", "/v1/answer", json_body=payload)

    async def stream_answer(
        self,
        *,
        query: str,
        collection_id: str = "default",
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        payload = {"query": query, "collection_id": collection_id}
        client = self._external_client or httpx.AsyncClient(timeout=self.timeout_s)
        close_after = self._external_client is None
        try:
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/answer/stream",
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                current_event = "message"
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        current_event = line[6:].strip()
                    elif line.startswith("data:"):
                        raw = line[5:].strip()
                        if raw:
                            yield current_event, json.loads(raw)
        finally:
            if close_after:
                await client.aclose()

    async def list_collections(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/v1/collections")
        return list(data.get("collections", []))

    async def rollback(
        self, collection_id: str, *, target_generation_id: str | None = None
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            f"/v1/collections/{collection_id}/rollback",
            json_body={"target_generation_id": target_generation_id},
            admin=True,
        )


class AnchorClient:
    """Synchronous Python SDK client wrapping Anchor HTTP endpoints."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def search(self, query: str, *, collection_id: str = "default", top_k: int = 5) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(
                f"{self.base_url}/v1/search",
                headers=self._headers(),
                json={"query": query, "collection_id": collection_id, "top_k": top_k},
            )
            resp.raise_for_status()
            return resp.json()

    def answer(self, query: str, *, collection_id: str = "default") -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(
                f"{self.base_url}/v1/answer",
                headers=self._headers(),
                json={"query": query, "collection_id": collection_id},
            )
            resp.raise_for_status()
            return resp.json()
