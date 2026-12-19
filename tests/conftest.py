"""Shared pytest fixtures for deterministic offline CLI testing."""

from __future__ import annotations

import pytest

from ocr_bench.agent_io import AGENT_ENV_VARS


@pytest.fixture(autouse=True)
def _clear_agent_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests deterministic whether invoked by a human terminal or a coding agent harness."""
    monkeypatch.delenv("AI_AGENT", raising=False)
    for var in AGENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
