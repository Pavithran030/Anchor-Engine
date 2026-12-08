"""Shared pytest fixtures for Anchor test suites."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

_PROVIDER_ENV_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OLLAMA_MODEL",
)
_ENV_PREFIXES = ("ANCHOR_", "GEMINI_", "GROQ_", "OPENAI_", "ANTHROPIC_", "OLLAMA_")


@pytest.fixture(autouse=True)
def _isolate_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests isolated from developer .env files and ambient Anchor/provider settings."""
    for var in list(os.environ):
        if var.startswith(_ENV_PREFIXES) and not var.startswith("ANCHOR_TEST_"):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANCHOR_DISABLE_DOTENV", "1")
    for var in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def temp_data_dir(tmp_path: Path) -> Path:
    """Provide an isolated temporary directory for Anchor local state."""
    data_dir = tmp_path / "anchor_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


@pytest.fixture(scope="session")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    """psycopg's async mode cannot run on Windows' default Proactor loop."""
    if sys.platform == "win32" and os.environ.get("ANCHOR_TEST_POSTGRES_DSN"):
        return asyncio.WindowsSelectorEventLoopPolicy()  # type: ignore[attr-defined]
    return asyncio.get_event_loop_policy()
