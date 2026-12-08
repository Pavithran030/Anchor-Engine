"""Optional thin LangGraph-compatible runnable adapter around CRAGController (zero hard dependency)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from anchor.control.state_machine import CRAGController
from anchor.core.models import Principal


class LangGraphCRAGAdapter:
    """Exposes CRAGController via .ainvoke(input_dict) / .astream(input_dict) semantics."""

    def __init__(self, controller: CRAGController) -> None:
        self.controller = controller

    async def ainvoke(self, state_input: dict[str, Any]) -> dict[str, Any]:
        principal = state_input.get("principal") or Principal(
            tenant_id=str(state_input.get("tenant_id", "default")),
            user_id=str(state_input.get("user_id", "local-user")),
            roles=list(state_input.get("roles", [])),
        )
        resp = await self.controller.run(
            query=str(state_input["question"]),
            principal=principal,
            collection_id=str(state_input.get("collection_id", "default")),
            metadata_filter=state_input.get("metadata_filter"),
        )
        return resp.model_dump(mode="json")

    async def astream(self, state_input: dict[str, Any]) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        principal = state_input.get("principal") or Principal(
            tenant_id=str(state_input.get("tenant_id", "default")),
            user_id=str(state_input.get("user_id", "local-user")),
            roles=list(state_input.get("roles", [])),
        )
        async for ev, data in self.controller.stream(
            query=str(state_input["question"]),
            principal=principal,
            collection_id=str(state_input.get("collection_id", "default")),
            metadata_filter=state_input.get("metadata_filter"),
        ):
            yield ev, data
