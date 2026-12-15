"""Tests for Hub publishing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pyarrow.parquet as pq
import pytest
from datasets import load_dataset
from huggingface_hub import CommitOperationAdd, CommitOperationDelete
from huggingface_hub.errors import RepositoryNotFoundError

from ocr_bench.elo import ComparisonResult, Leaderboard, compute_elo
from ocr_bench.publish import (
    PREPROCESSING_VERSION,
    EvalMetadata,
    _align_metadata_rows,
    build_leaderboard_rows,
    build_metadata_row,
    evaluation_provenance_hash,
    hash_judge_specs,
    load_existing_comparisons,
    load_existing_metadata,
    publish_checkpoint,
    publish_results,
)


def _make_board() -> Leaderboard:
    return Leaderboard(
        elo={"model-a": 1550.0, "model-b": 1450.0, "model-c": 1500.0},
        wins={"model-a": 3, "model-b": 1, "model-c": 2},
        losses={"model-a": 1, "model-b": 3, "model-c": 2},
        ties={"model-a": 1, "model-b": 1, "model-c": 1},
        comparison_log=[
            {"sample_idx": 0, "model_a": "model-a", "model_b": "model-b", "winner": "A"},
        ],
    )


class TestBuildLeaderboardRows:
    def test_rows_ordered_by_elo(self):
        board = _make_board()
        rows = build_leaderboard_rows(board)
        assert rows[0]["model"] == "model-a"
        assert rows[1]["model"] == "model-c"
        assert rows[2]["model"] == "model-b"

    def test_elo_rounded(self):
        board = Leaderboard(
            elo={"m": 1523.7},
            wins={"m": 1},
            losses={"m": 0},
            ties={"m": 0},
        )
        rows = build_leaderboard_rows(board)
        assert rows[0]["elo"] == 1524

    def test_win_pct(self):
        board = _make_board()
        rows = build_leaderboard_rows(board)
        # model-a: 3 wins / 5 total = 60%
        assert rows[0]["win_pct"] == 60

    def test_zero_games_win_pct(self):
        board = Leaderboard(
            elo={"m": 1500.0},
            wins={"m": 0},
            losses={"m": 0},
            ties={"m": 0},
        )
        rows = build_leaderboard_rows(board)
        assert rows[0]["win_pct"] == 0

    def test_failed_model_is_unranked_row_without_elo(self):
        board = _make_board()
        rows = build_leaderboard_rows(
            board,
            failed_models=["model-b"],
            failed_outputs={"model-b": 50},
        )
        assert [row["model"] for row in rows] == ["model-a", "model-c", "model-b"]
        failed = rows[-1]
        assert failed["status"] == "failed"
        assert failed["elo"] is None
        assert failed["win_pct"] is None
        assert failed["failed_outputs"] == 50

    def test_partial_failure_remains_ranked_but_degraded(self):
        rows = build_leaderboard_rows(_make_board(), failed_outputs={"model-a": 1})
        model_a = next(row for row in rows if row["model"] == "model-a")
        assert model_a["status"] == "degraded"
        assert model_a["elo"] == 1550
        assert model_a["failed_outputs"] == 1


class TestBuildMetadataRow:
    def test_auto_timestamp(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["judge-a"],
            seed=42,
            max_samples=10,
            total_comparisons=30,
            valid_comparisons=28,
        )
        row = build_metadata_row(meta)
        assert row["source_dataset"] == "repo/data"
        assert row["source_split"] == "train"
        assert row["timestamp"]  # auto-filled
        assert '"judge-a"' in row["judge_models"]

    def test_source_split_recorded(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            source_split="validation",
            judge_models=["judge-a"],
            seed=42,
            max_samples=10,
            total_comparisons=30,
            valid_comparisons=28,
        )
        assert build_metadata_row(meta)["source_split"] == "validation"

    def test_source_fingerprints_and_selection_recorded(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            source_split="validation",
            source_fingerprint="pages123",
            source_column_fingerprints={"a": "aaa", "b": "bbb"},
            source_configs=["a", "b"],
            source_columns={"a": "org/A", "b": "org/B"},
            source_output_columns={"a": "ocr_v2", "b": "markdown"},
            judge_models=["judge-a"],
            judge_spec_hashes=hash_judge_specs(["https://judge.example/v1/:judge-a"]),
            seed=42,
            max_samples=10,
            total_comparisons=30,
            valid_comparisons=28,
            min_chars=8,
        )
        row = build_metadata_row(meta)
        assert row["source_fingerprint"] == "pages123"
        assert json.loads(row["source_column_fingerprints"]) == {"a": "aaa", "b": "bbb"}
        assert json.loads(row["source_configs"]) == ["a", "b"]
        assert json.loads(row["source_columns"]) == {"a": "org/A", "b": "org/B"}
        assert json.loads(row["source_output_columns"]) == {"a": "ocr_v2", "b": "markdown"}
        assert json.loads(row["judge_spec_hashes"]) == hash_judge_specs(
            ["https://judge.example/v1/:judge-a"]
        )
        assert row["min_chars"] == 8

    def test_judge_spec_metadata_does_not_publish_endpoint_secrets(self):
        secret_spec = "https://user:password@private.example/v1/?api_key=secret"
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["private-judge"],
            judge_spec_hashes=hash_judge_specs([secret_spec]),
            seed=42,
            max_samples=10,
            total_comparisons=30,
            valid_comparisons=28,
        )

        serialized = json.dumps(build_metadata_row(meta))
        assert secret_spec not in serialized
        assert "password" not in serialized
        assert "api_key" not in serialized
        assert json.loads(build_metadata_row(meta)["judge_spec_hashes"]) == hash_judge_specs(
            [secret_spec]
        )


def test_metadata_row_records_model_coverage():
    coverage = {"model-a": {"sampled_pages": 5, "ranked_pages": 4, "sentinel_pages": 1}}
    meta = EvalMetadata(
        source_dataset="user/data",
        judge_models=["org/judge"],
        seed=42,
        max_samples=5,
        total_comparisons=3,
        valid_comparisons=3,
        model_coverage=coverage,
    )
    row = build_metadata_row(meta)
    assert json.loads(row["model_coverage"]) == coverage
    # A 0.0.6 metadata row has no model_coverage; the union of keys keeps both.
    old_row = {k: v for k, v in row.items() if k != "model_coverage"}
    aligned = _align_metadata_rows([old_row, row])
    assert aligned[0]["model_coverage"] is None
    assert json.loads(aligned[1]["model_coverage"]) == coverage


class TestEvaluationProvenanceHash:
    def _kwargs(self):
        return {
            "source_dataset": "repo/data",
            "source_split": "train",
            "source_fingerprint": "pages",
            "source_column_fingerprints": {"a": "aaa", "b": "bbb"},
            "source_columns": {"a": "A", "b": "B"},
            "source_output_columns": {"a": "ocr_v2", "b": "markdown"},
            "judge_specs": ["https://judge.example/v1/:judge"],
            "seed": 42,
            "max_samples": 10,
            "prompt_hash": "prompt",
            "judge_text_mode": "normalized",
            "max_ocr_text_len": 2500,
            "judge_image_dim": 1024,
            "max_tokens": 4096,
            "min_chars": 20,
        }

    def test_hash_pins_preprocessing_v3_and_differs_from_v1_and_v2(self):
        # Bumped to preprocessing_version=3 when XML delimiter escaping, the
        # hardened image-verification prompts, and new default caps landed so
        # older boards fail closed on resume instead of silently mixing
        # incompatible verdicts. Reporting fields such as
        # EvalMetadata.model_coverage must never enter this hash.
        assert PREPROCESSING_VERSION == 3
        h = evaluation_provenance_hash(**self._kwargs())
        assert h != "c33ed457a7e36655aa0a1fef07311ffe27146e5df90be22ebc3d9525e1e7cdb8"
        assert h != "a3d359890d31a6cf1522d553ce3bf819705ec3931d5d51668ae71a5f0cb244f6"
        assert h == "1912dd673007c94868675e3dff7a30f71fa2e39d8cd8af5462aef6953265ba7f"

    def test_is_stable_across_mapping_order(self):
        kwargs = self._kwargs()
        first = evaluation_provenance_hash(**kwargs)
        kwargs["source_columns"] = {"b": "B", "a": "A"}
        assert evaluation_provenance_hash(**kwargs) == first

    @pytest.mark.parametrize(
        ("field", "changed"),
        [
            ("source_split", "validation"),
            ("source_fingerprint", "different-pages"),
            ("source_column_fingerprints", {"a": "changed", "b": "bbb"}),
            ("source_columns", {"a": "different-model", "b": "B"}),
            ("source_output_columns", {"a": "ocr_v3", "b": "markdown"}),
            ("judge_specs", ["https://other.example/v1/:judge"]),
            ("seed", 7),
            ("prompt_hash", "other-prompt"),
            ("min_chars", 0),
            ("max_samples", 5),
            ("judge_text_mode", "raw"),
            ("max_ocr_text_len", 1000),
            ("judge_image_dim", 512),
            ("max_tokens", 2048),
            ("preprocessing_version", 1),
            ("reasoning_effort", "low"),
            ("both_orders", True),
        ],
    )
    def test_changes_when_guarded_input_changes(self, field, changed):
        kwargs = self._kwargs()
        original = evaluation_provenance_hash(**kwargs)
        kwargs[field] = changed
        assert evaluation_provenance_hash(**kwargs) != original

    def test_reasoning_effort_none_preserves_pinned_hash_and_values_distinguish(self):
        kwargs = self._kwargs()
        base = evaluation_provenance_hash(**kwargs)
        assert evaluation_provenance_hash(**kwargs, reasoning_effort=None) == base
        low = evaluation_provenance_hash(**kwargs, reasoning_effort="low")
        high = evaluation_provenance_hash(**kwargs, reasoning_effort="high")
        none_explicit = evaluation_provenance_hash(**kwargs, reasoning_effort="none")
        assert len({base, low, high, none_explicit}) == 4

    def test_metadata_row_records_preprocessing_version(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["judge-a"],
            seed=42,
            max_samples=10,
            total_comparisons=30,
            valid_comparisons=28,
        )
        assert build_metadata_row(meta)["preprocessing_version"] == PREPROCESSING_VERSION

    def test_openai_compatible_endpoint_is_part_of_identity(self):
        kwargs = self._kwargs()
        first = evaluation_provenance_hash(**kwargs)
        kwargs["judge_specs"] = ["https://another.example/v1/:judge"]
        assert evaluation_provenance_hash(**kwargs) != first

    def test_preserved_timestamp(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["judge-a"],
            seed=42,
            max_samples=10,
            total_comparisons=30,
            valid_comparisons=28,
            timestamp="2026-02-20T12:00:00+00:00",
        )
        row = build_metadata_row(meta)
        assert row["timestamp"] == "2026-02-20T12:00:00+00:00"

    def test_from_prs_default(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
        )
        row = build_metadata_row(meta)
        assert row["from_prs"] is False

    def test_budget_fields_default(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
        )
        row = build_metadata_row(meta)
        assert row["max_comparisons"] is None
        assert row["budget_exhausted"] is False

    def test_adaptive_fields_default(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
        )
        row = build_metadata_row(meta)
        # Not known unless the judge run states them.
        assert row["adaptive"] is None
        assert row["ocr_bench_version"] == ""

    def test_failed_outputs_scope_is_the_judged_sample(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
        )
        assert build_metadata_row(meta)["failed_outputs_scope"] == "sample"

    def test_run_mode_and_version_recorded(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
            adaptive=False,
            ocr_bench_version="1.2.3",
        )
        row = build_metadata_row(meta)
        assert row["adaptive"] is False
        assert row["ocr_bench_version"] == "1.2.3"

    def test_budget_fields_recorded(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j"],
            seed=42,
            max_samples=10,
            total_comparisons=12,
            valid_comparisons=12,
            max_comparisons=12,
            budget_exhausted=True,
        )
        row = build_metadata_row(meta)
        assert row["max_comparisons"] == 12
        assert row["budget_exhausted"] is True

    def test_auto_tied_defaults_zero(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
        )
        assert build_metadata_row(meta)["auto_tied"] == 0

    def test_auto_tied_recorded(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j"],
            seed=42,
            max_samples=10,
            total_comparisons=8,
            valid_comparisons=8,
            auto_tied=2,
        )
        assert build_metadata_row(meta)["auto_tied"] == 2

    def test_cap_fields_default(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
        )
        row = build_metadata_row(meta)
        assert row["max_ocr_text_len"] == 8000
        assert row["judge_image_dim"] == 1536
        assert row["judge_text_mode"] == "normalized"

    def test_judge_text_mode_recorded(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
            judge_text_mode="raw",
        )
        assert build_metadata_row(meta)["judge_text_mode"] == "raw"

    def test_cap_fields_recorded(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
            max_ocr_text_len=12000,
            judge_image_dim=2048,
        )
        row = build_metadata_row(meta)
        assert row["max_ocr_text_len"] == 12000
        assert row["judge_image_dim"] == 2048

    def test_criteria_fields_default(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
        )
        row = build_metadata_row(meta)
        assert row["criteria"] == "default"
        assert row["prompt_hash"] == ""

    def test_criteria_fields_recorded(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j"],
            seed=42,
            max_samples=10,
            total_comparisons=12,
            valid_comparisons=12,
            criteria="table-fidelity",
            prompt_hash="fe138e71ecc3",
        )
        row = build_metadata_row(meta)
        assert row["criteria"] == "table-fidelity"
        assert row["prompt_hash"] == "fe138e71ecc3"

    def test_failed_outputs_serialized(self):
        import json

        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=10,
            total_comparisons=1,
            valid_comparisons=1,
            failed_outputs={"model-x": 5},
        )
        row = build_metadata_row(meta)
        assert json.loads(row["failed_outputs"]) == {"model-x": 5}

    def test_failed_outputs_default_empty(self):
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
        )
        row = build_metadata_row(meta)
        assert row["failed_outputs"] == "{}"
        assert row["failed_models"] == "[]"

    def test_failed_models_serialized(self):
        import json

        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=[],
            seed=42,
            max_samples=10,
            total_comparisons=1,
            valid_comparisons=1,
            failed_models=["model-x"],
        )
        assert json.loads(build_metadata_row(meta)["failed_models"]) == ["model-x"]

    def test_reasoning_effort_and_judge_failure_fields_default_and_recorded(self):
        default_meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j"],
            seed=42,
            max_samples=10,
            total_comparisons=5,
            valid_comparisons=5,
        )
        default_row = build_metadata_row(default_meta)
        assert default_row["reasoning_effort"] is None
        assert default_row["judge_failures_by_model"] == "{}"
        assert default_row["judge_truncated_calls"] == 0

        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j"],
            seed=42,
            max_samples=10,
            total_comparisons=5,
            valid_comparisons=3,
            reasoning_effort="low",
            judge_failures_by_model={"model-a": 2, "model-b": 2},
            judge_truncated_calls=3,
        )
        row = build_metadata_row(meta)
        assert row["reasoning_effort"] == "low"
        assert json.loads(row["judge_failures_by_model"]) == {"model-a": 2, "model-b": 2}
        assert row["judge_truncated_calls"] == 3

        # Aligning with a legacy metadata row backfills None cleanly.
        legacy = {"source_dataset": "repo/data", "judge_models": '["j"]'}
        aligned = _align_metadata_rows([legacy, row])
        assert aligned[0]["reasoning_effort"] is None
        assert aligned[0]["judge_failures_by_model"] is None
        assert aligned[0]["judge_truncated_calls"] is None
        assert aligned[1]["reasoning_effort"] == "low"
        assert aligned[1]["judge_truncated_calls"] == 3


class TestAlignMetadataRows:
    def test_union_of_keys_filled_with_none(self):
        # Old row lacks the budget columns a newer row carries.
        rows = [
            {"source_dataset": "d", "total_comparisons": 5},
            {"source_dataset": "d", "total_comparisons": 6, "budget_exhausted": True},
        ]
        aligned = _align_metadata_rows(rows)
        expected_keys = {"source_dataset", "total_comparisons", "budget_exhausted"}
        assert all(set(r) == expected_keys for r in aligned)
        # The older row gets a null for the new column rather than dropping it.
        assert aligned[0]["budget_exhausted"] is None
        assert aligned[1]["budget_exhausted"] is True

    def test_empty(self):
        assert _align_metadata_rows([]) == []

    def test_cap_fields_survive_append_over_old_rows(self):
        # Regression for the metadata schema drop (#45): an old metadata row
        # predates max_ocr_text_len/judge_image_dim. Appending a new row that
        # carries them must NOT drop them just because the old row (schema-
        # defining, first) lacks them — _align_metadata_rows backfills None.
        old_row = build_metadata_row(
            EvalMetadata(
                source_dataset="repo/data",
                judge_models=["j"],
                seed=42,
                max_samples=10,
                total_comparisons=5,
                valid_comparisons=5,
            )
        )
        del old_row["max_ocr_text_len"]
        del old_row["judge_image_dim"]
        new_row = build_metadata_row(
            EvalMetadata(
                source_dataset="repo/data",
                judge_models=["j"],
                seed=42,
                max_samples=10,
                total_comparisons=6,
                valid_comparisons=6,
                max_ocr_text_len=12000,
                judge_image_dim=2048,
            )
        )
        aligned = _align_metadata_rows([old_row, new_row])
        # Both fields present on every row (schema union); old row backfilled None.
        assert all("max_ocr_text_len" in r and "judge_image_dim" in r for r in aligned)
        assert aligned[0]["max_ocr_text_len"] is None
        assert aligned[0]["judge_image_dim"] is None
        assert aligned[1]["max_ocr_text_len"] == 12000
        assert aligned[1]["judge_image_dim"] == 2048

    def test_old_rows_lacking_criteria_columns_align_to_none(self):
        """Pre-#44 metadata rows have no criteria/prompt_hash; alignment backfills
        them with None rather than dropping the newer row's columns."""
        rows = [
            {"source_dataset": "d", "judge_models": '["j"]'},  # old row
            {
                "source_dataset": "d",
                "judge_models": '["j"]',
                "criteria": "table-fidelity",
                "prompt_hash": "fe138e71ecc3",
            },
        ]
        aligned = _align_metadata_rows(rows)
        assert all("criteria" in r and "prompt_hash" in r for r in aligned)
        assert aligned[0]["criteria"] is None
        assert aligned[0]["prompt_hash"] is None
        assert aligned[1]["criteria"] == "table-fidelity"
        assert aligned[1]["prompt_hash"] == "fe138e71ecc3"


def _commit_files(mock_api: MagicMock) -> tuple[dict[str, bytes], list[str]]:
    """Extract added file payloads and deleted paths from a single create_commit call."""
    mock_api.create_commit.assert_called_once()
    ops = mock_api.create_commit.call_args.kwargs["operations"]
    added: dict[str, bytes] = {}
    deleted: list[str] = []
    for op in ops:
        if isinstance(op, CommitOperationAdd):
            raw = op.path_or_fileobj
            added[op.path_in_repo] = raw if isinstance(raw, bytes) else bytes(raw)
        elif isinstance(op, CommitOperationDelete):
            deleted.append(op.path_in_repo)
    return added, deleted


def _read_parquet_rows(payload: bytes) -> list[dict]:
    import io

    return pq.read_table(io.BytesIO(payload)).to_pylist()


def _write_commit_to_dir(root: Path, added: dict[str, bytes]) -> None:
    for rel_path, data in added.items():
        dest = root / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


class TestPublishCheckpoint:
    def test_pushes_comparisons_and_minimal_readme_on_fresh_repo(self, tmp_path):
        api = MagicMock()
        api.list_repo_files.return_value = [".gitattributes"]
        results = [
            ComparisonResult(
                sample_idx=0,
                model_a="a",
                model_b="b",
                winner="A",
                provenance_hash="safe123",
            ),
            ComparisonResult(sample_idx=1, model_a="a", model_b="b", winner="B"),
        ]
        publish_checkpoint("user/results", results, ["a", "b"], api=api)

        added, deleted = _commit_files(api)
        assert sorted(added) == ["README.md", "comparisons/train-00000-of-00001.parquet"]
        assert deleted == []
        rows = _read_parquet_rows(added["comparisons/train-00000-of-00001.parquet"])
        assert rows[0]["provenance_hash"] == "safe123"

        # Fresh checkpoint repo must be directly readable by datasets.load_dataset.
        _write_commit_to_dir(tmp_path, added)
        loaded = load_dataset(str(tmp_path), name="comparisons", split="train").to_list()
        assert len(loaded) == 2
        assert loaded[0]["provenance_hash"] == "safe123"

    def test_preserves_existing_readme_with_comparisons_config_and_deletes_stale_shards(
        self, tmp_path
    ):
        existing_card = tmp_path / "README.md"
        existing_card.write_text(
            "---\nconfigs:\n  - config_name: comparisons\n"
            "    data_files:\n      - split: train\n"
            "        path: comparisons/train-*.parquet\n---\n# Existing board\n"
        )
        api = MagicMock()
        api.list_repo_files.return_value = [
            ".gitattributes",
            "README.md",
            "comparisons/train-00000-of-00002.parquet",
            "comparisons/train-00001-of-00002.parquet",
            "data/train-00000-of-00001.parquet",
        ]
        api.hf_hub_download.return_value = str(existing_card)
        results = [ComparisonResult(sample_idx=0, model_a="a", model_b="b", winner="A")]
        publish_checkpoint("user/results", results, ["a", "b"], api=api)

        added, deleted = _commit_files(api)
        assert list(added) == ["comparisons/train-00000-of-00001.parquet"]
        assert deleted == [
            "comparisons/train-00000-of-00002.parquet",
            "comparisons/train-00001-of-00002.parquet",
        ]

    def test_replaces_existing_readme_lacking_comparisons_config(self, tmp_path):
        # A repo created in the Hub UI with a license has a README.md without a
        # configs: block; a checkpoint must add the comparisons config so a
        # killed first run can resume via load_dataset(..., name="comparisons").
        ui_card = tmp_path / "existing_readme.md"
        ui_card.write_text("---\nlicense: apache-2.0\n---\n")
        api = MagicMock()
        api.list_repo_files.return_value = [".gitattributes", "README.md"]
        api.hf_hub_download.return_value = str(ui_card)
        results = [ComparisonResult(sample_idx=0, model_a="a", model_b="b", winner="A")]
        publish_checkpoint("user/results", results, ["a", "b"], api=api)

        added, deleted = _commit_files(api)
        assert sorted(added) == ["README.md", "comparisons/train-00000-of-00001.parquet"]
        assert deleted == []

        repo_dir = tmp_path / "repo"
        _write_commit_to_dir(repo_dir, added)
        loaded = load_dataset(str(repo_dir), name="comparisons", split="train").to_list()
        assert len(loaded) == 1
        assert loaded[0]["winner"] == "A"

    def test_no_push_when_no_results(self):
        api = MagicMock()
        publish_checkpoint("user/results", [], ["a", "b"], api=api)
        api.list_repo_files.assert_not_called()
        api.create_commit.assert_not_called()


class TestPublishResults:
    def test_publishes_all_configs_and_readme_in_one_atomic_commit(self, tmp_path):
        api = MagicMock()
        api.list_repo_files.return_value = [".gitattributes"]
        board = _make_board()
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j1"],
            seed=42,
            max_samples=10,
            total_comparisons=10,
            valid_comparisons=8,
        )
        publish_results("user/results", board, meta, api=api)

        added, deleted = _commit_files(api)
        assert sorted(added) == [
            "README.md",
            "comparisons/train-00000-of-00001.parquet",
            "data/train-00000-of-00001.parquet",
            "metadata/train-00000-of-00001.parquet",
        ]
        assert deleted == []
        api.upload_file.assert_not_called()

        # Verify all three configs round-trip through datasets.load_dataset.
        _write_commit_to_dir(tmp_path, added)
        lb = load_dataset(str(tmp_path), split="train").to_list()
        comps = load_dataset(str(tmp_path), name="comparisons", split="train").to_list()
        metas = load_dataset(str(tmp_path), name="metadata", split="train").to_list()
        assert [r["model"] for r in lb] == ["model-a", "model-c", "model-b"]
        assert len(comps) == 1
        assert len(metas) == 1
        assert metas[0]["source_dataset"] == "repo/data"

    def test_deletes_stale_shards_across_configs_and_creates_missing_repo(self):
        api = MagicMock()
        api.list_repo_files.return_value = [
            "comparisons/train-00000-of-00002.parquet",
            "comparisons/train-00001-of-00002.parquet",
            "data/train-00001-of-00002.parquet",
            "metadata/train-00001-of-00002.parquet",
            "README.md",
        ]
        board = _make_board()
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j1"],
            seed=42,
            max_samples=10,
            total_comparisons=10,
            valid_comparisons=8,
        )
        publish_results("user/results", board, meta, api=api)
        _, deleted = _commit_files(api)
        assert sorted(deleted) == [
            "comparisons/train-00000-of-00002.parquet",
            "comparisons/train-00001-of-00002.parquet",
            "data/train-00001-of-00002.parquet",
            "metadata/train-00001-of-00002.parquet",
        ]

        # Direct caller with a missing repo creates it before committing.
        api2 = MagicMock()
        api2.list_repo_files.side_effect = RepositoryNotFoundError(
            "missing", response=SimpleNamespace(status_code=404, headers={}, request=None)
        )
        publish_results("user/new-results", board, meta, api=api2)
        api2.create_repo.assert_called_once_with(
            "user/new-results", repo_type="dataset", exist_ok=True
        )
        api2.create_commit.assert_called_once()

    def test_publishes_failed_model_as_status_row(self):
        api = MagicMock()
        api.list_repo_files.return_value = []
        board = _make_board()
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j1"],
            seed=42,
            max_samples=10,
            total_comparisons=1,
            valid_comparisons=1,
            failed_outputs={"model-b": 5},
            failed_models=["model-b"],
        )

        publish_results("user/results", board, meta, api=api)

        added, _ = _commit_files(api)
        leaderboard_rows = _read_parquet_rows(added["data/train-00000-of-00001.parquet"])
        failed = next(row for row in leaderboard_rows if row["model"] == "model-b")
        assert failed["status"] == "failed"
        assert failed["elo"] is None

    def test_preserves_out_of_grid_comparisons_without_ranking_them(self):
        api = MagicMock()
        api.list_repo_files.return_value = []
        board = _make_board()
        stale = [
            ComparisonResult(
                sample_idx=7,
                model_a="model-a",
                model_b="retired-model",
                winner="B",
            )
        ]
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j1"],
            seed=42,
            max_samples=10,
            total_comparisons=1,
            valid_comparisons=1,
        )

        publish_results(
            "user/results",
            board,
            meta,
            preserved_comparisons=stale,
            api=api,
        )

        added, _ = _commit_files(api)
        comparison_rows = _read_parquet_rows(added["comparisons/train-00000-of-00001.parquet"])
        assert len(comparison_rows) == len(board.comparison_log) + 1
        assert any(row["model_b"] == "retired-model" for row in comparison_rows)
        leaderboard_rows = _read_parquet_rows(added["data/train-00000-of-00001.parquet"])
        assert all(row["model"] != "retired-model" for row in leaderboard_rows)

    def test_skips_comparisons_if_empty(self):
        api = MagicMock()
        api.list_repo_files.return_value = []
        board = Leaderboard(
            elo={"m": 1500.0},
            wins={"m": 0},
            losses={"m": 0},
            ties={"m": 0},
            comparison_log=[],
        )
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j1"],
            seed=42,
            max_samples=0,
            total_comparisons=0,
            valid_comparisons=0,
        )
        publish_results("user/results", board, meta, api=api)

        added, _ = _commit_files(api)
        assert sorted(added) == [
            "README.md",
            "data/train-00000-of-00001.parquet",
            "metadata/train-00000-of-00001.parquet",
        ]

    def test_appends_existing_metadata(self):
        api = MagicMock()
        api.list_repo_files.return_value = []
        board = _make_board()
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j2"],
            seed=42,
            max_samples=10,
            total_comparisons=5,
            valid_comparisons=5,
        )
        existing_meta = [{"source_dataset": "repo/data", "judge_models": '["j1"]'}]
        publish_results("user/results", board, meta, existing_metadata=existing_meta, api=api)

        added, _ = _commit_files(api)
        meta_rows = _read_parquet_rows(added["metadata/train-00000-of-00001.parquet"])
        assert len(meta_rows) == 2
        assert meta_rows[0]["source_dataset"] == "repo/data"

    def test_aligns_auto_tied_across_metadata_rows(self):
        api = MagicMock()
        api.list_repo_files.return_value = []
        board = _make_board()
        meta = EvalMetadata(
            source_dataset="repo/data",
            judge_models=["j2"],
            seed=42,
            max_samples=10,
            total_comparisons=5,
            valid_comparisons=4,
            auto_tied=1,
        )
        # Older row written before auto_tied existed — _align_metadata_rows must
        # give it the key (filled None) so the appended schema stays consistent.
        existing_meta = [{"source_dataset": "repo/data", "judge_models": '["j1"]'}]
        publish_results("user/results", board, meta, existing_metadata=existing_meta, api=api)

        added, _ = _commit_files(api)
        meta_rows = _read_parquet_rows(added["metadata/train-00000-of-00001.parquet"])
        assert meta_rows[0]["auto_tied"] is None  # aligned onto the old row
        assert meta_rows[1]["auto_tied"] == 1  # this run's count


class TestLoadExistingComparisons:
    @patch("ocr_bench.publish.load_dataset")
    def test_returns_comparison_results(self, mock_load):
        mock_ds = MagicMock()
        mock_ds.__iter__ = lambda self: iter(
            [
                {
                    "sample_idx": 0,
                    "model_a": "ModelA",
                    "model_b": "ModelB",
                    "winner": "A",
                    "reason": "better",
                    "agreement": "1/1",
                    "text_a": "hello",
                    "text_b": "world",
                    "col_a": "col_a",
                    "col_b": "col_b",
                },
            ]
        )
        mock_load.return_value = mock_ds

        results = load_existing_comparisons("user/results")
        assert len(results) == 1
        assert isinstance(results[0], ComparisonResult)
        assert results[0].model_a == "ModelA"
        assert results[0].winner == "A"
        assert results[0].swapped is False

    @patch("ocr_bench.publish.load_dataset")
    def test_display_order_is_read_back_without_swapping_the_winner(self, mock_load):
        row = {
            "sample_idx": 0,
            "model_a": "ModelA",
            "model_b": "ModelB",
            "winner": "A",
            "reason": "better",
            "agreement": "1/1",
        }
        mock_ds = MagicMock()
        mock_ds.__iter__ = lambda self: iter(
            [
                {**row, "shown_first": "B"},
                {**row, "sample_idx": 1, "shown_first": "A"},
                # An auto-tie, a row written before the field existed, and a
                # value that is not a display order.
                {**row, "sample_idx": 2, "shown_first": ""},
                {**row, "sample_idx": 3, "shown_first": None},
                {**row, "sample_idx": 4},
                {**row, "sample_idx": 5, "shown_first": "tie"},
            ]
        )
        mock_load.return_value = mock_ds

        results = load_existing_comparisons("user/results")
        assert [r.shown_first for r in results] == ["B", "A", "", "", "", ""]
        # The stored winner is already un-swapped: reading the display order
        # back must not make compute_elo flip it again.
        assert not any(r.swapped for r in results)
        board = compute_elo(results, ["ModelA", "ModelB"], n_bootstrap=0)
        assert board.wins["ModelA"] == 6
        assert [r["shown_first"] for r in board.comparison_log] == ["B", "A", "", "", "", ""]

    @patch("ocr_bench.publish.load_dataset")
    def test_rows_without_truncation_flags_load_as_not_recorded(self, mock_load):
        # Old published rows predate the truncation flags. They must load
        # cleanly, and "not recorded" (None) must stay apart from "not cut"
        # (False): share reports a count only where it is known.
        mock_ds = MagicMock()
        mock_ds.__iter__ = lambda self: iter(
            [
                {
                    "sample_idx": 0,
                    "model_a": "ModelA",
                    "model_b": "ModelB",
                    "winner": "A",
                    "reason": "better",
                    "agreement": "1/1",
                    "text_a": "hello",
                    "text_b": "world",
                    "col_a": "col_a",
                    "col_b": "col_b",
                },
            ]
        )
        mock_load.return_value = mock_ds
        results = load_existing_comparisons("user/results")
        assert results[0].truncated_a is None
        assert results[0].truncated_b is None

    @patch("ocr_bench.publish.load_dataset")
    def test_reads_truncation_flags(self, mock_load):
        mock_ds = MagicMock()
        mock_ds.__iter__ = lambda self: iter(
            [
                {
                    "sample_idx": 0,
                    "model_a": "ModelA",
                    "model_b": "ModelB",
                    "winner": "A",
                    "truncated_a": True,
                    "truncated_b": False,
                },
            ]
        )
        mock_load.return_value = mock_ds
        results = load_existing_comparisons("user/results")
        assert results[0].truncated_a is True
        assert results[0].truncated_b is False

    @patch("ocr_bench.publish.load_dataset")
    def test_reads_comparison_provenance_hash(self, mock_load):
        mock_ds = MagicMock()
        mock_ds.__iter__ = lambda self: iter(
            [
                {
                    "sample_idx": 0,
                    "model_a": "ModelA",
                    "model_b": "ModelB",
                    "winner": "A",
                    "provenance_hash": "safe123",
                }
            ]
        )
        mock_load.return_value = mock_ds
        assert load_existing_comparisons("user/results")[0].provenance_hash == "safe123"

    @patch("ocr_bench.publish.HfApi")
    @patch("ocr_bench.publish.load_dataset")
    def test_returns_empty_when_comparisons_config_is_absent(self, mock_load, mock_api_cls):
        mock_load.side_effect = Exception("config not found")
        mock_api_cls.return_value.list_repo_files.return_value = ["README.md"]
        results = load_existing_comparisons("user/results")
        assert results == []

    @patch("ocr_bench.publish.HfApi")
    @patch("ocr_bench.publish.load_dataset")
    def test_existing_comparison_files_fail_closed_on_load_error(self, mock_load, mock_api_cls):
        mock_load.side_effect = Exception("temporary parquet failure")
        mock_api_cls.return_value.list_repo_files.return_value = [
            "comparisons/train-00000-of-00001.parquet"
        ]
        with pytest.raises(OSError, match="refusing to overwrite Hub history"):
            load_existing_comparisons("user/results")


class TestLoadExistingMetadata:
    @patch("ocr_bench.publish.load_dataset")
    def test_returns_rows(self, mock_load):
        mock_ds = MagicMock()
        mock_ds.__iter__ = lambda self: iter(
            [{"source_dataset": "repo/data", "timestamp": "2026-02-20"}]
        )
        mock_load.return_value = mock_ds

        rows = load_existing_metadata("user/results")
        assert len(rows) == 1
        assert rows[0]["source_dataset"] == "repo/data"

    @patch("ocr_bench.publish.HfApi")
    @patch("ocr_bench.publish.load_dataset")
    def test_returns_empty_when_metadata_config_is_absent(self, mock_load, mock_api_cls):
        mock_load.side_effect = Exception("config not found")
        mock_api_cls.return_value.list_repo_files.return_value = ["README.md"]
        rows = load_existing_metadata("user/results")
        assert rows == []

    @patch("ocr_bench.publish.HfApi")
    @patch("ocr_bench.publish.load_dataset")
    def test_existing_metadata_files_fail_closed_on_load_error(self, mock_load, mock_api_cls):
        mock_load.side_effect = Exception("temporary parquet failure")
        mock_api_cls.return_value.list_repo_files.return_value = [
            "metadata/train-00000-of-00001.parquet"
        ]
        with pytest.raises(OSError, match="refusing to overwrite Hub history"):
            load_existing_metadata("user/results")


class TestBuildReadme:
    def _make_metadata(self) -> EvalMetadata:
        return EvalMetadata(
            source_dataset="user/data",
            judge_models=["org/judge"],
            seed=42,
            max_samples=10,
            total_comparisons=3,
            valid_comparisons=3,
        )

    def test_coverage_section_lists_every_model(self):
        from ocr_bench.publish import _build_readme

        board = _make_board()
        rows = build_leaderboard_rows(board)
        meta = self._make_metadata()
        meta.model_coverage = {
            "model-a": {"sampled_pages": 10, "ranked_pages": 10, "sentinel_pages": 0},
            "model-b": {"sampled_pages": 10, "ranked_pages": 8, "sentinel_pages": 2},
            "model-c": {"sampled_pages": 10, "ranked_pages": 10, "sentinel_pages": 0},
        }
        readme = _build_readme("user/results", rows, board, meta)
        assert "## Coverage" in readme
        assert "The judged sample has 10 pages." in readme
        assert "| Model | Ranked on | Error sentinels |" in readme
        assert "| model-b | 8 of 10 pages | 2 |" in readme
        # Same order as the leaderboard table.
        section = readme[readme.index("## Coverage") :]
        assert section.index("model-a") < section.index("model-c") < section.index("model-b")

    def test_no_coverage_section_without_coverage(self):
        from ocr_bench.publish import _build_readme

        board = _make_board()
        readme = _build_readme(
            "user/results", build_leaderboard_rows(board), board, self._make_metadata()
        )
        assert "## Coverage" not in readme

    def test_no_license_by_default(self):
        """The results data embeds source-derived text — the tool must not
        claim a license on the publisher's behalf."""
        from ocr_bench.publish import _build_readme

        board = _make_board()
        rows = build_leaderboard_rows(board)
        readme = _build_readme("user/results", rows, board, self._make_metadata())
        assert "license:" not in readme
        # Frontmatter must still open cleanly with the tags block
        assert readme.startswith("---\ntags:")

    def test_explicit_license_included(self):
        from ocr_bench.publish import _build_readme

        board = _make_board()
        rows = build_leaderboard_rows(board)
        readme = _build_readme(
            "user/results", rows, board, self._make_metadata(), license_id="cc0-1.0"
        )
        assert "license: cc0-1.0" in readme

    def test_source_split_included(self):
        from ocr_bench.publish import _build_readme

        board = _make_board()
        rows = build_leaderboard_rows(board)
        meta = self._make_metadata()
        meta.source_split = "validation"

        readme = _build_readme("user/results", rows, board, meta)

        assert "- **Source split**: `validation`" in readme

    def test_pipes_in_model_names_escaped(self):
        from ocr_bench.publish import _build_readme

        board = Leaderboard(
            elo={"weird|name": 1500.0},
            wins={"weird|name": 1},
            losses={"weird|name": 0},
            ties={"weird|name": 0},
        )
        rows = build_leaderboard_rows(board)
        readme = _build_readme("user/results", rows, board, self._make_metadata())
        assert "weird\\|name" in readme
        assert "| weird|name |" not in readme

    def test_comparisons_plain_count_when_no_auto_ties(self):
        """No auto-ties → a single total, no breakdown (avoids "N + 0")."""
        from ocr_bench.publish import _build_readme

        board = _make_board()  # 1 comparison, no "auto" agreement
        rows = build_leaderboard_rows(board)
        readme = _build_readme("user/results", rows, board, self._make_metadata())
        assert "- **Comparisons**: 1" in readme
        assert "auto-tied" not in readme

    def test_comparisons_breakdown_when_auto_ties_present(self):
        """Auto-ties derived from the log (agreement == "auto") are reported
        separately from judged comparisons, resolving the metadata mismatch."""
        from ocr_bench.publish import _build_readme

        board = Leaderboard(
            elo={"model-a": 1500.0, "model-b": 1500.0},
            wins={"model-a": 1, "model-b": 0},
            losses={"model-a": 0, "model-b": 1},
            ties={"model-a": 1, "model-b": 1},
            comparison_log=[
                {
                    "sample_idx": 0,
                    "model_a": "model-a",
                    "model_b": "model-b",
                    "winner": "A",
                    "agreement": "1/1",
                },
                {
                    "sample_idx": 1,
                    "model_a": "model-a",
                    "model_b": "model-b",
                    "winner": "tie",
                    "agreement": "auto",
                },
            ],
        )
        rows = build_leaderboard_rows(board)
        readme = _build_readme("user/results", rows, board, self._make_metadata())
        assert "- **Comparisons**: 1 judged + 1 auto-tied (2 total)" in readme

    def test_surfaces_default_criteria(self):
        from ocr_bench.publish import _build_readme

        board = _make_board()
        rows = build_leaderboard_rows(board)
        readme = _build_readme("user/results", rows, board, self._make_metadata())
        assert "**Judge criteria**: default" in readme

    def test_surfaces_table_fidelity_criteria(self):
        from ocr_bench.publish import _build_readme

        board = _make_board()
        rows = build_leaderboard_rows(board)
        meta = EvalMetadata(
            source_dataset="user/data",
            judge_models=["org/judge"],
            seed=42,
            max_samples=10,
            total_comparisons=3,
            valid_comparisons=3,
            criteria="table-fidelity",
            prompt_hash="fe138e71ecc3",
        )
        readme = _build_readme("user/results", rows, board, meta)
        assert "**Judge criteria**: table-fidelity" in readme
        assert "**Judge prompt hash**: `fe138e71ecc3`" in readme

    def test_surfaces_judge_preprocessing(self):
        from ocr_bench.publish import _build_readme

        board = _make_board()
        rows = build_leaderboard_rows(board)
        meta = self._make_metadata()
        readme = _build_readme("user/results", rows, board, meta)
        assert "**Judge text mode**: normalized" in readme
        assert "**OCR text cap**: 8000 characters per output" in readme
        assert "**Judge image cap**: 1536px" in readme
        assert "Judge reasoning effort" not in readme

    def test_surfaces_reasoning_effort_when_set(self):
        from ocr_bench.publish import _build_readme

        board = _make_board()
        rows = build_leaderboard_rows(board)
        meta = self._make_metadata()
        meta.reasoning_effort = "low"
        readme = _build_readme("user/results", rows, board, meta)
        assert "- **Judge reasoning effort**: `low`" in readme

    def _board_two_models(self) -> Leaderboard:
        return Leaderboard(
            elo={"model-a": 1500.0, "model-b": 1400.0},
            wins={"model-a": 1, "model-b": 0},
            losses={"model-a": 0, "model-b": 1},
            ties={"model-a": 0, "model-b": 0},
        )

    def _metadata_with_failed(self, failed, failed_models=None) -> EvalMetadata:
        return EvalMetadata(
            source_dataset="user/data",
            judge_models=["org/judge"],
            seed=42,
            max_samples=10,
            total_comparisons=1,
            valid_comparisons=1,
            failed_outputs=failed,
            failed_models=failed_models or [],
        )

    def test_failed_outputs_section_and_row_marker(self):
        from ocr_bench.publish import _build_readme

        board = self._board_two_models()
        rows = build_leaderboard_rows(board)
        readme = _build_readme(
            "user/results",
            rows,
            board,
            self._metadata_with_failed({"model-b": 50}, failed_models=["model-b"]),
        )
        assert "## ⚠ Failed outputs" in readme
        assert "| — | model-b ⚠" in readme
        assert "**FAILED**" in readme
        assert "| model-b | 50 |" in readme
        assert "excluded from judging" in readme.lower()

    def test_no_failed_section_when_clean(self):
        from ocr_bench.publish import _build_readme

        board = self._board_two_models()
        rows = build_leaderboard_rows(board)
        readme = _build_readme("user/results", rows, board, self._metadata_with_failed({}))
        assert "## ⚠ Failed outputs" not in readme
        assert "⚠" not in readme

    def test_surfaces_both_orders_and_order_bias_diagnostics(self):
        from ocr_bench.publish import _build_readme, _parquet_bytes

        board = _make_board()
        rows = build_leaderboard_rows(board)
        meta = EvalMetadata(
            source_dataset="user/data",
            judge_models=["org/judge"],
            seed=42,
            max_samples=10,
            total_comparisons=20,
            valid_comparisons=20,
            both_orders=True,
            both_order_pairs=10,
            order_consistency=0.8,
            hard_flip_rate=0.1,
            first_shown_win_rate=0.55,
        )
        readme = _build_readme("user/results", rows, board, meta)
        assert "- **Presentation order**: both A/B orders (half-weighted)" in readme
        assert "10 both-order pairs" in readme
        assert "consistency 80.0%" in readme
        assert "hard flip rate 10.0%" in readme
        assert "first-shown win rate 55.0%" in readme

        # Metadata row round-trips cleanly alongside a legacy row lacking the new columns.
        new_row = build_metadata_row(meta)
        legacy_row = {
            k: v
            for k, v in new_row.items()
            if k
            not in {
                "both_orders",
                "both_order_pairs",
                "order_consistency",
                "hard_flip_rate",
                "first_shown_win_rate",
            }
        }
        aligned = _align_metadata_rows([legacy_row, new_row])
        assert aligned[0]["both_orders"] is None
        assert aligned[1]["both_orders"] is True
        assert aligned[1]["order_consistency"] == pytest.approx(0.8)
        assert len(_parquet_bytes(aligned)) > 0

    def test_load_existing_comparisons_reads_and_defaults_judge_model_and_finish_reason(self):
        rows = [
            {
                "sample_idx": 0,
                "model_a": "a",
                "model_b": "b",
                "winner": "A",
                "reason": "better",
                "agreement": "1/1",
                "shown_first": "A",
                "judge_model": "org/judge-1",
                "finish_reason": "stop",
                "provenance_hash": "h",
            },
            {
                # Legacy row without judge_model / finish_reason columns.
                "sample_idx": 1,
                "model_a": "a",
                "model_b": "b",
                "winner": "B",
                "reason": "clearer",
                "agreement": "1/1",
                "shown_first": "B",
                "provenance_hash": "h",
            },
        ]
        with patch("ocr_bench.publish.load_dataset", return_value=rows):
            loaded = load_existing_comparisons("user/results")
        assert loaded[0].judge_model == "org/judge-1"
        assert loaded[0].finish_reason == "stop"
        assert loaded[1].judge_model == ""
        assert loaded[1].finish_reason == ""
