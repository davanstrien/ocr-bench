"""Tests for the HF Space entry point."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ocr_bench import space


def test_space_main_creates_read_only_app_and_runs_uvicorn(monkeypatch):
    monkeypatch.setenv("REPOS", "org/my-results, org/other-results")
    fake_app = MagicMock()

    with (
        patch("ocr_bench.space.create_app", return_value=fake_app) as mock_create,
        patch("ocr_bench.space.uvicorn.run") as mock_run,
    ):
        space.main()

    mock_create.assert_called_once_with("org/my-results", read_only=True)
    mock_run.assert_called_once_with(fake_app, host="0.0.0.0", port=7860)
