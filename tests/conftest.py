"""Shared pytest fixtures for Anchor test suites."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


_PROVIDER_ENV_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OLLAMA_MODEL",
    "ANCHOR_PROVIDER_PREFERENCE",
)


@pytest.fixture(autouse=True)
def _isolate_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests isolated from developer .env files unless explicitly enabled."""
    monkeypatch.setenv("ANCHOR_DISABLE_DOTENV", "1")
    for var in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def temp_data_dir(tmp_path: Path) -> Path:
    """Provide an isolated temporary directory for Anchor local state."""
    data_dir = tmp_path / "anchor_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
