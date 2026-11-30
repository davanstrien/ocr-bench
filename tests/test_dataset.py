"""Tests for dataset loading and OCR column discovery."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from datasets import Dataset
from datasets import Image as HFImage
from datasets.data_files import EmptyDatasetError
from datasets.exceptions import DataFilesNotFoundError
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from PIL import Image

from ocr_bench.dataset import (
    DatasetError,
    LoadedConfig,
    _find_text_column,
    alignment_keys_identify_rows,
    check_config_alignment,
    discover_configs,
    discover_ocr_columns,
    discover_pr_configs,
    evaluation_input_fingerprints,
    find_alignment_mismatch,
    fingerprint_identity_columns,
    load_config_dataset,
    load_flat_dataset,
    require_dataset_repo,
    shared_alignment_keys,
)


class TestEvaluationInputFingerprints:
    def _dataset(self, *, first_text: str = "a0", first_pixel: str = "white"):
        return Dataset.from_dict(
            {
                "id": ["page-0", "page-1"],
                "image": [
                    Image.new("RGB", (2, 2), first_pixel),
                    Image.new("RGB", (2, 2), "white"),
                ],
                "ocr_a": [first_text, "a1"],
                "ocr_b": ["b0", "b1"],
            }
        )

    def test_fingerprints_pages_and_columns_independently(self):
        original = self._dataset()
        page_fp, column_fps = evaluation_input_fingerprints(
            original, {"ocr_a": "A", "ocr_b": "B"}, [0, 1]
        )

        changed_text = self._dataset(first_text="changed")
        changed_page_fp, changed_column_fps = evaluation_input_fingerprints(
            changed_text, {"ocr_a": "A", "ocr_b": "B"}, [0, 1]
        )
        assert changed_page_fp == page_fp
        assert changed_column_fps["ocr_a"] != column_fps["ocr_a"]
        assert changed_column_fps["ocr_b"] == column_fps["ocr_b"]

        changed_image = self._dataset(first_pixel="black")
        image_page_fp, _ = evaluation_input_fingerprints(
            changed_image, {"ocr_a": "A", "ocr_b": "B"}, [0, 1]
        )
        assert image_page_fp != page_fp

    def test_page_fingerprint_does_not_decode_images(self):
        dataset = self._dataset()
        expected, _ = evaluation_input_fingerprints(dataset, {"ocr_a": "A"}, [0, 1])
        with patch("PIL.Image.open", side_effect=AssertionError("image was decoded")):
            actual, _ = evaluation_input_fingerprints(dataset, {"ocr_a": "A"}, [0, 1])
        assert actual == expected

    def _path_only_dataset(self, path) -> Dataset:
        return Dataset.from_dict({"image": [str(path)], "ocr_a": ["a0"]}).cast_column(
            "image", HFImage()
        )

    def test_path_only_image_fingerprint_follows_file_content(self, tmp_path):
        path = tmp_path / "page.png"
        Image.new("RGB", (2, 2), "white").save(path)
        before, _ = evaluation_input_fingerprints(
            self._path_only_dataset(path), {"ocr_a": "A"}, [0]
        )
        Image.new("RGB", (2, 2), "black").save(path)
        after, _ = evaluation_input_fingerprints(self._path_only_dataset(path), {"ocr_a": "A"}, [0])
        assert before != after

    def test_unreadable_path_only_image_fails_closed(self, tmp_path):
        path = tmp_path / "page.png"
        Image.new("RGB", (2, 2), "white").save(path)
        dataset = self._path_only_dataset(path)
        path.unlink()
        with pytest.raises(DatasetError, match="Cannot fingerprint"):
            evaluation_input_fingerprints(dataset, {"ocr_a": "A"}, [0])

    def test_adding_model_does_not_change_existing_fingerprints(self):
        original = self._dataset()
        page_fp, column_fps = evaluation_input_fingerprints(
            original, {"ocr_a": "A", "ocr_b": "B"}, [0, 1]
        )
        extended = original.add_column("ocr_c", ["c0", "c1"])
        extended_page_fp, extended_column_fps = evaluation_input_fingerprints(
            extended,
            {"ocr_a": "A", "ocr_b": "B", "ocr_c": "C"},
            [0, 1],
        )
        assert extended_page_fp == page_fp
        assert extended_column_fps["ocr_a"] == column_fps["ocr_a"]
        assert extended_column_fps["ocr_b"] == column_fps["ocr_b"]

    def test_fingerprint_prefers_real_image_feature_over_image_metadata_columns(self):
        ds = Dataset.from_dict(
            {
                "id": ["p0", "p1"],
                "image_width": [100, 100],
                "image_url": ["https://a", "https://b"],
                "page_image": [
                    Image.new("RGB", (2, 2), "white"),
                    Image.new("RGB", (2, 2), "white"),
                ],
                "ocr_a": ["a0", "a1"],
            }
        )
        assert fingerprint_identity_columns(ds.column_names, ds.features) == ["id", "page_image"]
        # Without features, backward-compatible name-based fallback still works.
        assert fingerprint_identity_columns(["id", "page_image"]) == ["id", "page_image"]

        # Changing pixels in page_image must change the page fingerprint.
        fp_before, _ = evaluation_input_fingerprints(ds, {"ocr_a": "A"}, [0, 1])
        changed = Dataset.from_dict(
            {
                "id": ["p0", "p1"],
                "image_width": [100, 100],
                "image_url": ["https://a", "https://b"],
                "page_image": [
                    Image.new("RGB", (2, 2), "black"),
                    Image.new("RGB", (2, 2), "white"),
                ],
                "ocr_a": ["a0", "a1"],
            }
        )
        fp_after, _ = evaluation_input_fingerprints(changed, {"ocr_a": "A"}, [0, 1])
        assert fp_before != fp_after

    def test_fingerprint_skips_non_image_metadata_when_no_image_feature(self):
        ds = Dataset.from_dict(
            {"id": ["p0"], "image_width": [100], "image_url": ["https://a"], "ocr_a": ["a0"]}
        )
        assert fingerprint_identity_columns(ds.column_names, ds.features) == ["id"]


# ---------------------------------------------------------------------------
# discover_ocr_columns
# ---------------------------------------------------------------------------


def test_fingerprints_are_unchanged_from_0_0_6():
    # Pinned with ocr-bench 0.0.6. A different value means results repos
    # written by 0.0.6 can no longer resume. Text-only rows keep the pin
    # independent of the image encoder.
    dataset = Dataset.from_dict(
        {
            "id": ["p0", "p1", "p2"],
            "ocr_a": ["alpha", "beta", None],
            "ocr_b": ["[OCR ERROR]", "b1", "b2"],
        }
    )
    page, columns = evaluation_input_fingerprints(dataset, {"ocr_a": "A", "ocr_b": "B"}, [2, 0])
    assert page == "fba738d5c69d902b24bcc59b4637a7b48fcc36521c14bbbe639a29eed2b477e0"
    assert columns == {
        "ocr_a": "1f1dd517c9ea5d030b78b7335c1330811ff60a3789d917b41e80c04effc6ee4e",
        "ocr_b": "6c1a47d1c65e2a2d632aaf7ae8e152515a1d21778f2f0f789c58e26847bf5e92",
    }


class TestDiscoverOcrColumns:
    def test_inference_info_single_entry(self):
        info = json.dumps({"column_name": "markdown_col", "model_id": "org/model-a"})
        ds = Dataset.from_dict(
            {
                "image": [None],
                "markdown_col": ["text"],
                "inference_info": [info],
            }
        )
        result = discover_ocr_columns(ds)
        assert result == {"markdown_col": "org/model-a"}

    def test_inference_info_list(self):
        info = json.dumps(
            [
                {"column_name": "col_a", "model_id": "model-a"},
                {"column_name": "col_b", "model_id": "model-b"},
            ]
        )
        ds = Dataset.from_dict(
            {
                "image": [None],
                "col_a": ["text a"],
                "col_b": ["text b"],
                "inference_info": [info],
            }
        )
        result = discover_ocr_columns(ds)
        assert result == {"col_a": "model-a", "col_b": "model-b"}

    def test_inference_info_fallback_to_model_name(self):
        info = json.dumps({"column_name": "ocr_out", "model_name": "fallback-model"})
        ds = Dataset.from_dict({"image": [None], "ocr_out": ["text"], "inference_info": [info]})
        result = discover_ocr_columns(ds)
        assert result == {"ocr_out": "fallback-model"}

    def test_heuristic_fallback(self):
        ds = Dataset.from_dict(
            {
                "image": [None],
                "markdown_output": ["text"],
                "other": ["data"],
            }
        )
        result = discover_ocr_columns(ds)
        assert "markdown_output" in result
        assert "other" not in result

    def test_heuristic_text_column(self):
        ds = Dataset.from_dict({"image": [None], "text": ["hello"]})
        result = discover_ocr_columns(ds)
        assert result == {"text": "text"}

    def test_no_columns_raises(self):
        ds = Dataset.from_dict({"image": [None], "something_else": ["data"]})
        with pytest.raises(DatasetError, match="No OCR columns"):
            discover_ocr_columns(ds)

    def test_malformed_json_falls_back(self):
        ds = Dataset.from_dict(
            {
                "image": [None],
                "ocr_col": ["text"],
                "inference_info": ["not-json"],
            }
        )
        result = discover_ocr_columns(ds)
        assert "ocr_col" in result

    def test_disambiguates_duplicate_models(self):
        info = json.dumps(
            [
                {"column_name": "col_a", "model_id": "org/same-model"},
                {"column_name": "col_b", "model_id": "org/same-model"},
            ]
        )
        ds = Dataset.from_dict(
            {
                "image": [None],
                "col_a": ["a"],
                "col_b": ["b"],
                "inference_info": [info],
            }
        )
        result = discover_ocr_columns(ds)
        assert result["col_a"] == "same-model (col_a)"
        assert result["col_b"] == "same-model (col_b)"

    def test_column_not_in_dataset_skipped(self):
        """inference_info references a column that doesn't exist — skip it."""
        info = json.dumps({"column_name": "missing_col", "model_id": "model-a"})
        ds = Dataset.from_dict({"image": [None], "ocr_output": ["text"], "inference_info": [info]})
        result = discover_ocr_columns(ds)
        # Falls back to heuristic since inference_info column didn't match
        assert "ocr_output" in result

    def test_inference_info_non_dict_entry_and_null_model_id_handled(self):
        info = json.dumps(
            [
                "not-a-dict",
                {"column_name": "ocr_a", "model_id": None, "model_name": "fallback-a"},
                {"column_name": "ocr_b", "model_id": ""},
            ]
        )
        ds = Dataset.from_dict(
            {
                "ocr_a": ["a"],
                "ocr_b": ["b"],
                "inference_info": [info],
            }
        )
        assert discover_ocr_columns(ds) == {"ocr_a": "fallback-a", "ocr_b": "unknown"}

    def test_empty_dataset_does_not_crash_on_inference_info(self):
        ds = Dataset.from_dict({"ocr_output": ["t"], "inference_info": ["{}"]}).select([])
        assert discover_ocr_columns(ds) == {"ocr_output": "ocr_output"}

    def test_heuristic_skips_non_string_and_metadata_columns(self):
        ds = Dataset.from_dict(
            {
                "ocr_model": ["zai-org/GLM-OCR"],
                "ocr_time": [1.23],
                "ocr_status": ["ok"],
                "ocr_error": [""],
                "ocr_latency": [0.5],
                "ocr_config": ["glm-ocr"],
                "markdown_len": [100],
                "ocr_output": ["real text"],
            }
        )
        assert discover_ocr_columns(ds) == {"ocr_output": "ocr_output"}
        assert _find_text_column(ds) == "ocr_output"


# ---------------------------------------------------------------------------
# _find_text_column
# ---------------------------------------------------------------------------


class TestFindTextColumn:
    def test_prefers_markdown_over_text(self):
        """BPL bug: text appears before markdown in column order, should pick markdown."""
        ds = Dataset.from_dict(
            {
                "image": [None],
                "text": ["tesseract baseline"],
                "markdown": ["model output"],
            }
        )
        assert _find_text_column(ds) == "markdown"

    def test_prefers_inference_info_column_name(self):
        """inference_info column_name should take highest priority."""
        info = json.dumps({"column_name": "markdown", "model_id": "model-a"})
        ds = Dataset.from_dict(
            {
                "image": [None],
                "text": ["baseline"],
                "markdown": ["model output"],
                "inference_info": [info],
            }
        )
        assert _find_text_column(ds) == "markdown"

    def test_inference_info_missing_column_falls_back(self):
        """If inference_info references a missing column, fall back to heuristic."""
        info = json.dumps({"column_name": "nonexistent", "model_id": "model-a"})
        ds = Dataset.from_dict(
            {
                "image": [None],
                "ocr_output": ["text"],
                "inference_info": [info],
            }
        )
        assert _find_text_column(ds) == "ocr_output"

    def test_prefers_ocr_over_text(self):
        ds = Dataset.from_dict(
            {
                "image": [None],
                "text": ["baseline"],
                "ocr_output": ["model output"],
            }
        )
        assert _find_text_column(ds) == "ocr_output"

    def test_returns_text_as_last_resort(self):
        ds = Dataset.from_dict({"image": [None], "text": ["hello"]})
        assert _find_text_column(ds) == "text"

    def test_returns_none_when_no_match(self):
        ds = Dataset.from_dict({"image": [None], "something_else": ["data"]})
        assert _find_text_column(ds) is None

    def test_inference_info_list_format(self):
        info = json.dumps([{"column_name": "markdown", "model_id": "model-a"}])
        ds = Dataset.from_dict(
            {
                "image": [None],
                "text": ["baseline"],
                "markdown": ["output"],
                "inference_info": [info],
            }
        )
        assert _find_text_column(ds) == "markdown"

    def test_inference_info_list_uses_final_appended_entry(self):
        info = json.dumps(
            [
                {"column_name": "old_ocr", "model_id": "org/old-model"},
                {"column_name": "new_ocr", "model_id": "org/new-model"},
            ]
        )
        ds = Dataset.from_dict(
            {
                "image": [None],
                "old_ocr": ["old output"],
                "new_ocr": ["new output"],
                "inference_info": [info],
            }
        )
        assert _find_text_column(ds) == "new_ocr"

    def test_inference_info_list_uses_last_entry_with_an_existing_column(self):
        info = json.dumps(
            [
                {"column_name": "old_ocr", "model_id": "org/old-model"},
                {"model_id": "org/new-model"},
            ]
        )
        ds = Dataset.from_dict(
            {
                "image": [None],
                "old_ocr": ["old output"],
                "inference_info": [info],
            }
        )
        assert _find_text_column(ds) == "old_ocr"


# ---------------------------------------------------------------------------
# discover_pr_configs
# ---------------------------------------------------------------------------


class TestDiscoverPrConfigs:
    def _make_disc(self, num, title, is_pr=True, status="open", author="repo"):
        d = MagicMock()
        d.num = num
        d.title = title
        d.is_pull_request = is_pr
        d.status = status
        d.author = author
        return d

    def test_extracts_config_from_bracket_title(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Add model output [config_a]"),
        ]
        names, revisions = discover_pr_configs("repo/id", api=api)
        assert names == ["config_a"]
        assert revisions == {"config_a": "refs/pr/1"}

    def test_skips_pr_without_brackets(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Just a normal PR"),
        ]
        names, _ = discover_pr_configs("repo/id", api=api)
        assert names == []

    def test_skips_non_pr_discussions(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Question [config_a]", is_pr=False),
        ]
        names, _ = discover_pr_configs("repo/id", api=api)
        assert names == []

    def test_skips_closed_prs(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Old PR [config_a]", status="closed"),
        ]
        names, _ = discover_pr_configs("repo/id", api=api)
        assert names == []

    def test_merge_mode(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Add [config_a]"),
        ]
        names, revisions = discover_pr_configs("repo/id", merge=True, api=api)
        assert names == ["config_a"]
        # When merging, no revisions needed (loaded from main)
        assert revisions == {}
        api.merge_pull_request.assert_called_once_with("repo/id", 1, repo_type="dataset")

    def test_multiple_prs(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Add [config_a]"),
            self._make_disc(2, "Add [config_b]"),
            self._make_disc(3, "Not a config PR"),
        ]
        names, revisions = discover_pr_configs("repo/id", api=api)
        assert names == ["config_a", "config_b"]
        assert len(revisions) == 2

    def test_duplicate_config_uses_newest_pr(self):
        # Hub lists newest first; a re-run of a failed model opens a second PR.
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(22, "Add dots.ocr results [dots-ocr]"),
            self._make_disc(5, "Add [config_b]"),
            self._make_disc(2, "Add dots.ocr results [dots-ocr]"),
        ]
        names, revisions = discover_pr_configs("repo/id", api=api)
        assert names == ["dots-ocr", "config_b"]
        assert revisions == {"dots-ocr": "refs/pr/22", "config_b": "refs/pr/5"}

    def test_duplicate_config_newest_wins_in_any_order(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(2, "Old [dots-ocr]"),
            self._make_disc(22, "New [dots-ocr]"),
        ]
        names, revisions = discover_pr_configs("repo/id", api=api)
        assert names == ["dots-ocr"]
        assert revisions == {"dots-ocr": "refs/pr/22"}

    def test_only_filters_before_merging(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Add [config_a]"),
            self._make_disc(2, "Add [config_b]"),
            self._make_disc(3, "Add [config_c]"),
        ]
        names, revisions = discover_pr_configs(
            "repo/id", merge=True, api=api, only=["config_c", "config_a"]
        )
        assert names == ["config_a", "config_c"]
        assert revisions == {}
        merged = [c.args[1] for c in api.merge_pull_request.call_args_list]
        assert merged == [1, 3]

    def test_duplicate_merge_merges_only_newest(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(22, "New [dots-ocr]"),
            self._make_disc(2, "Old [dots-ocr]"),
        ]
        discover_pr_configs("repo/id", merge=True, api=api)
        api.merge_pull_request.assert_called_once_with("repo/id", 22, repo_type="dataset")

    def test_skips_untrusted_pr_author_and_keeps_trusted_pr(self):
        api = MagicMock()
        api.whoami.side_effect = RuntimeError("unauthenticated")
        api.list_organization_members.return_value = []
        api.get_repo_discussions.return_value = [
            self._make_disc(99, "Poisoned [dots-ocr]", author="attacker"),
            self._make_disc(12, "Legit [dots-ocr]", author="repo"),
            self._make_disc(15, "Deleted user [glm-ocr]", author=None),
        ]
        names, revisions = discover_pr_configs("repo/id", merge=True, api=api)
        assert names == ["dots-ocr"]
        assert revisions == {}
        api.merge_pull_request.assert_called_once_with("repo/id", 12, repo_type="dataset")

    def test_trusts_authenticated_user_and_org_members_on_org_repo(self):
        api = MagicMock()
        api.whoami.return_value = {"name": "me"}
        api.list_organization_members.return_value = [SimpleNamespace(username="teammate")]
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Mine [cfg_a]", author="me"),
            self._make_disc(2, "Teammate [cfg_b]", author="teammate"),
            self._make_disc(3, "Stranger [cfg_c]", author="stranger"),
        ]
        names, revisions = discover_pr_configs("biglam/ocr-outputs", api=api)
        assert names == ["cfg_a", "cfg_b"]
        assert revisions == {"cfg_a": "refs/pr/1", "cfg_b": "refs/pr/2"}

    def test_explicit_allowed_authors_overrides_defaults(self):
        api = MagicMock()
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Owner [cfg_a]", author="repo"),
            self._make_disc(2, "Bot [cfg_b]", author="trusted-bot"),
        ]
        names, revisions = discover_pr_configs("repo/id", api=api, allowed_authors={"trusted-bot"})
        assert names == ["cfg_b"]
        assert revisions == {"cfg_b": "refs/pr/2"}

    def test_logs_warning_when_author_lookups_fail_non_404(self):
        api = MagicMock()
        api.whoami.side_effect = RuntimeError("token expired")
        api.list_organization_members.side_effect = HfHubHTTPError(
            "503 unavailable",
            response=SimpleNamespace(status_code=503, headers={}, request=None),
        )
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Teammate [cfg_a]", author="teammate"),
        ]
        with patch("ocr_bench.dataset.logger") as mock_logger:
            names, _ = discover_pr_configs("org/ds", api=api)
        assert names == []
        warn_events = [call.args[0] for call in mock_logger.warning.call_args_list]
        assert "pr_author_whoami_failed" in warn_events
        assert "pr_author_org_members_failed" in warn_events

    def test_user_namespace_404_on_org_members_does_not_warn(self):
        api = MagicMock()
        api.whoami.return_value = {"name": "other-user"}
        api.list_organization_members.side_effect = HfHubHTTPError(
            "404 not an org",
            response=SimpleNamespace(status_code=404, headers={}, request=None),
        )
        api.get_repo_discussions.return_value = [
            self._make_disc(1, "Stranger [cfg_a]", author="stranger"),
        ]
        with patch("ocr_bench.dataset.logger") as mock_logger:
            discover_pr_configs("alice/ds", api=api)
        warn_events = [call.args[0] for call in mock_logger.warning.call_args_list]
        assert "pr_author_org_members_failed" not in warn_events


# ---------------------------------------------------------------------------
# discover_configs (main branch)
# ---------------------------------------------------------------------------


class TestDiscoverConfigs:
    @patch("ocr_bench.dataset.get_dataset_config_names")
    def test_returns_non_default_configs(self, mock_get):
        mock_get.return_value = ["default", "model_a", "model_b"]
        result = discover_configs("repo/id")
        assert result == ["model_a", "model_b"]
        mock_get.assert_called_once_with("repo/id")

    @patch("ocr_bench.dataset.get_dataset_config_names")
    def test_returns_empty_when_only_default(self, mock_get):
        mock_get.return_value = ["default"]
        result = discover_configs("repo/id")
        assert result == []

    @pytest.mark.parametrize(
        "exc",
        [
            RepositoryNotFoundError(
                "not found", response=SimpleNamespace(status_code=404, headers={}, request=None)
            ),
            DataFilesNotFoundError("no data files"),
            EmptyDatasetError("no data files on main"),
            ValueError("no configs"),
        ],
    )
    @patch("ocr_bench.dataset.get_dataset_config_names")
    def test_returns_empty_when_repo_has_no_configs_on_main(self, mock_get, exc):
        mock_get.side_effect = exc
        assert discover_configs("repo/id") == []

    @pytest.mark.parametrize(
        "exc",
        [
            HfHubHTTPError(
                "503 service unavailable",
                response=SimpleNamespace(status_code=503, headers={}, request=None),
            ),
            GatedRepoError(
                "gated",
                response=SimpleNamespace(status_code=403, headers={}, request=None),
            ),
            OSError("network unreachable"),
        ],
    )
    @patch("ocr_bench.dataset.get_dataset_config_names")
    def test_propagates_transient_and_gated_errors(self, mock_get, exc):
        mock_get.side_effect = exc
        with pytest.raises(type(exc)):
            discover_configs("repo/id")

    @patch("ocr_bench.dataset.get_dataset_config_names")
    def test_returns_all_when_no_default(self, mock_get):
        mock_get.return_value = ["config_a", "config_b"]
        result = discover_configs("repo/id")
        assert result == ["config_a", "config_b"]


# ---------------------------------------------------------------------------
# load_config_dataset
# ---------------------------------------------------------------------------


class TestLoadConfigDataset:
    @patch("ocr_bench.dataset.load_dataset")
    def test_appended_inference_info_keeps_model_and_output_in_sync(self, mock_load):
        info = json.dumps(
            [
                {"column_name": "old_ocr", "model_id": "org/old-model"},
                {"column_name": "new_ocr", "model_id": "org/new-model"},
            ]
        )
        mock_load.return_value = Dataset.from_dict(
            {
                "image": [None, None],
                "old_ocr": ["old one", "old two"],
                "new_ocr": ["new one", "new two"],
                "inference_info": [info, info],
            }
        )

        ds, ocr_cols = load_config_dataset("repo/id", ["cfg"])

        assert ocr_cols == {"cfg": "org/new-model"}
        assert ds["cfg"] == ["new one", "new two"]

    @patch("ocr_bench.dataset.load_dataset")
    def test_incomplete_final_entry_keeps_model_and_output_in_sync(self, mock_load):
        info = json.dumps(
            [
                {"column_name": "old_ocr", "model_id": "org/old-model"},
                {"model_id": "org/new-model"},
            ]
        )
        mock_load.return_value = Dataset.from_dict(
            {
                "image": [None, None],
                "old_ocr": ["old one", "old two"],
                "inference_info": [info, info],
            }
        )

        ds, ocr_cols = load_config_dataset("repo/id", ["cfg"])

        assert ocr_cols == {"cfg": "org/old-model"}
        assert ds["cfg"] == ["old one", "old two"]

    @patch("ocr_bench.dataset.load_dataset")
    def test_merges_two_configs(self, mock_load):
        ds_a = Dataset.from_dict(
            {
                "image": [None, None],
                "markdown": ["text_a1", "text_a2"],
                "inference_info": [
                    json.dumps({"model_id": "model-a"}),
                    json.dumps({"model_id": "model-a"}),
                ],
            }
        )
        ds_b = Dataset.from_dict(
            {
                "image": [None, None],
                "markdown": ["text_b1", "text_b2"],
                "inference_info": [
                    json.dumps({"model_id": "model-b"}),
                    json.dumps({"model_id": "model-b"}),
                ],
            }
        )
        mock_load.side_effect = [ds_a, ds_b]

        ds, ocr_cols = load_config_dataset("repo/id", ["cfg_a", "cfg_b"])
        assert set(ocr_cols.keys()) == {"cfg_a", "cfg_b"}
        assert ocr_cols["cfg_a"] == "model-a"
        assert ocr_cols["cfg_b"] == "model-b"
        assert len(ds) == 2
        assert ds[0]["cfg_a"] == "text_a1"
        assert ds[0]["cfg_b"] == "text_b1"

    @patch("ocr_bench.dataset.load_dataset")
    def test_disambiguates_same_model_id_configs(self, mock_load):
        # Two configs = same model, different run settings -> must stay distinct,
        # not collapse to one leaderboard row.
        ds_a = Dataset.from_dict(
            {
                "image": [None],
                "markdown": ["a"],
                "inference_info": [json.dumps({"model_id": "numind/NuExtract3"})],
            }
        )
        ds_b = Dataset.from_dict(
            {
                "image": [None],
                "markdown": ["b"],
                "inference_info": [json.dumps({"model_id": "numind/NuExtract3"})],
            }
        )
        mock_load.side_effect = [ds_a, ds_b]

        _, ocr_cols = load_config_dataset("repo/id", ["nuextract3", "nuextract3-rep"])
        assert ocr_cols["nuextract3"] == "NuExtract3 (nuextract3)"
        assert ocr_cols["nuextract3-rep"] == "NuExtract3 (nuextract3-rep)"
        # distinct values -> downstream model set won't collapse them
        assert len(set(ocr_cols.values())) == 2

    @patch("ocr_bench.dataset.load_dataset")
    def test_duplicate_warning_is_actionable(self, mock_load):
        # The collision warning must name the repo, the duplicated model_id, and
        # the colliding config -> model_id mapping so it's diagnosable.
        import structlog

        ds_a = Dataset.from_dict(
            {
                "image": [None],
                "markdown": ["a"],
                "inference_info": [json.dumps({"model_id": "numind/NuExtract3"})],
            }
        )
        ds_b = Dataset.from_dict(
            {
                "image": [None],
                "markdown": ["b"],
                "inference_info": [json.dumps({"model_id": "numind/NuExtract3"})],
            }
        )
        mock_load.side_effect = [ds_a, ds_b]

        with structlog.testing.capture_logs() as logs:
            load_config_dataset("org/repo", ["nuextract3", "nuextract3-rep"])

        warns = [e for e in logs if e.get("event") == "duplicate_model_ids"]
        assert warns, "expected a duplicate_model_ids warning"
        w = warns[0]
        assert w["repo_id"] == "org/repo"
        assert w["model_ids"] == ["numind/NuExtract3"]
        assert w["collided_configs"] == {
            "nuextract3": "numind/NuExtract3",
            "nuextract3-rep": "numind/NuExtract3",
        }

    @patch("ocr_bench.dataset.load_dataset")
    def test_unique_model_ids_keep_bare_id(self, mock_load):
        ds_a = Dataset.from_dict(
            {
                "image": [None],
                "markdown": ["a"],
                "inference_info": [json.dumps({"model_id": "org/a"})],
            }
        )
        ds_b = Dataset.from_dict(
            {
                "image": [None],
                "markdown": ["b"],
                "inference_info": [json.dumps({"model_id": "org/b"})],
            }
        )
        mock_load.side_effect = [ds_a, ds_b]

        _, ocr_cols = load_config_dataset("repo/id", ["cfg_a", "cfg_b"])
        assert ocr_cols == {"cfg_a": "org/a", "cfg_b": "org/b"}

    @patch("ocr_bench.dataset.load_dataset")
    def test_uses_pr_revision(self, mock_load):
        ds = Dataset.from_dict({"image": [None], "markdown": ["text"]})
        mock_load.return_value = ds

        load_config_dataset("repo/id", ["cfg"], pr_revisions={"cfg": "refs/pr/1"})
        mock_load.assert_called_once_with(
            path="repo/id", name="cfg", split="train", revision="refs/pr/1"
        )

    def test_empty_configs_raises(self):
        with pytest.raises(DatasetError, match="No config names"):
            load_config_dataset("repo/id", [])

    @patch("ocr_bench.dataset.load_dataset")
    def test_zero_row_config_raises(self, mock_load):
        empty = Dataset.from_dict({"image": [None], "markdown": ["x"]}).select([])
        mock_load.return_value = empty
        with pytest.raises(DatasetError, match="has no rows"):
            load_config_dataset("repo/id", ["cfg_a"])

    @patch("ocr_bench.dataset.load_dataset")
    def test_deduplicates_config_names(self, mock_load):
        ds_a = Dataset.from_dict({"image": [None], "markdown": ["a"]})
        mock_load.return_value = ds_a
        ds, ocr_cols = load_config_dataset("repo/id", ["cfg_a", "cfg_a"])
        assert mock_load.call_count == 1
        assert list(ocr_cols) == ["cfg_a"]
        assert ds["cfg_a"] == ["a"]

    @patch("ocr_bench.dataset.load_dataset")
    def test_column_name_collision_raises(self, mock_load):
        ds_a = Dataset.from_dict({"id": ["p0"], "markdown": ["a"]})
        mock_load.return_value = ds_a
        with pytest.raises(DatasetError, match="collides with an existing column"):
            load_config_dataset("repo/id", ["id"])


# ---------------------------------------------------------------------------
# Cross-config alignment (issue #5)
# ---------------------------------------------------------------------------


def _config_ds(model_id: str, texts: list[str], **passthrough) -> Dataset:
    data = {
        "image": [None] * len(texts),
        "markdown": texts,
        "inference_info": [json.dumps({"model_id": model_id})] * len(texts),
    }
    data.update(passthrough)
    return Dataset.from_dict(data)


class TestFindAlignmentMismatch:
    def test_no_mismatch(self):
        a = Dataset.from_dict({"b_number": [1, 2, 3]})
        b = Dataset.from_dict({"b_number": [1, 2, 3]})
        assert find_alignment_mismatch(a, b, ["b_number"]) is None

    def test_mid_sequence_swap(self):
        a = Dataset.from_dict({"b_number": [1, 2, 3]})
        b = Dataset.from_dict({"b_number": [1, 3, 2]})
        assert find_alignment_mismatch(a, b, ["b_number"]) == ("b_number", 1)

    def test_length_shortfall_is_mismatch(self):
        a = Dataset.from_dict({"b_number": [1, 2, 3]})
        b = Dataset.from_dict({"b_number": [1, 2]})
        assert find_alignment_mismatch(a, b, ["b_number"]) == ("b_number", 2)

    def test_shared_keys_intersection(self):
        a = Dataset.from_dict({"b_number": [1], "id": ["x"]})
        b = Dataset.from_dict({"b_number": [1], "page_index": [0]})
        assert shared_alignment_keys(a, b) == ["b_number"]


def _png_bytes(shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), (shade, shade, shade)).save(buffer, format="PNG")
    return buffer.getvalue()


def _image_ds(shades: list[int], reencoded: bool = False) -> Dataset:
    suffix = b"x" if reencoded else b""
    images = [{"bytes": _png_bytes(shade) + suffix, "path": None} for shade in shades]
    ds = Dataset.from_dict({"markdown": ["text"] * len(shades), "image": images})
    return ds.cast_column("image", HFImage())


class TestCheckConfigAlignmentByImage:
    def _lc(self, name: str, ds: Dataset) -> LoadedConfig:
        return LoadedConfig(config=name, model_id=name, ds=ds, text_col="markdown")

    def test_same_images_same_order_is_verified(self):
        loaded = [self._lc("a", _image_ds([1, 2, 3])), self._lc("b", _image_ds([1, 2, 3]))]
        result = check_config_alignment(loaded)
        assert result.status == "ok"
        assert result.shared_keys == ["image"]

    def test_same_images_reordered_is_misaligned(self):
        loaded = [self._lc("a", _image_ds([1, 2, 3])), self._lc("b", _image_ds([1, 3, 2]))]
        result = check_config_alignment(loaded)
        assert result.status == "misaligned"
        assert result.column == "image"
        assert result.index == 1

    def test_reencoded_images_stay_unverified(self):
        loaded = [
            self._lc("a", _image_ds([1, 2, 3])),
            self._lc("b", _image_ds([1, 2, 3], reencoded=True)),
        ]
        assert check_config_alignment(loaded).status == "unverified"

    def test_duplicate_images_stay_unverified(self):
        # Identical image hashes on two rows cannot rule out a swap between them.
        loaded = [self._lc("a", _image_ds([1, 1, 2])), self._lc("b", _image_ds([1, 1, 2]))]
        assert check_config_alignment(loaded).status == "unverified"

    def test_reordered_duplicate_images_still_caught_as_misaligned(self):
        loaded = [self._lc("a", _image_ds([1, 1, 2])), self._lc("b", _image_ds([1, 2, 1]))]
        result = check_config_alignment(loaded)
        assert result.status == "misaligned"
        assert result.index == 1

    def test_empty_image_configs_stay_unverified(self):
        empty = _image_ds([1]).select([])
        loaded = [self._lc("a", empty), self._lc("b", empty)]
        assert check_config_alignment(loaded).status == "unverified"

    def test_non_default_image_column_name_is_verified(self):
        a = _image_ds([1, 2, 3]).rename_column("image", "page_image")
        b = _image_ds([1, 2, 3]).rename_column("image", "page_image")
        result = check_config_alignment([self._lc("a", a), self._lc("b", b)])
        assert result.status == "ok"
        assert result.shared_keys == ["page_image"]

        b_swapped = _image_ds([1, 3, 2]).rename_column("image", "page_image")
        mismatch = check_config_alignment([self._lc("a", a), self._lc("b", b_swapped)])
        assert mismatch.status == "misaligned"
        assert mismatch.column == "page_image"
        assert mismatch.index == 1


class TestCheckConfigAlignment:
    def _lc(self, name: str, ds: Dataset) -> LoadedConfig:
        return LoadedConfig(config=name, model_id="m", ds=ds, text_col="markdown")

    def test_single_config_is_na(self):
        result = check_config_alignment([self._lc("a", _config_ds("m", ["t"], b_number=[1]))])
        assert result.status == "n/a"

    def test_aligned_is_ok(self):
        loaded = [
            self._lc("a", _config_ds("m-a", ["a1", "a2"], b_number=[1, 2])),
            self._lc("b", _config_ds("m-b", ["b1", "b2"], b_number=[1, 2])),
        ]
        result = check_config_alignment(loaded)
        assert result.status == "ok"
        assert result.shared_keys == ["b_number"]

    def test_misaligned(self):
        loaded = [
            self._lc("a", _config_ds("m-a", ["a1", "a2", "a3"], b_number=[1, 2, 3])),
            self._lc("b", _config_ds("m-b", ["b1", "b2", "b3"], b_number=[1, 3, 2])),
        ]
        result = check_config_alignment(loaded)
        assert result.status == "misaligned"
        assert result.config == "b"
        assert result.reference_config == "a"
        assert result.index == 1
        assert result.column == "b_number"

    def test_no_shared_columns_is_unverified(self):
        loaded = [
            self._lc("a", _config_ds("m-a", ["a1", "a2"])),
            self._lc("b", _config_ds("m-b", ["b1", "b2"])),
        ]
        assert check_config_alignment(loaded).status == "unverified"

    def test_constant_shared_key_is_unverified(self):
        # A document-level identifier can match after rows are permuted, so it
        # cannot prove row-for-row alignment by itself.
        loaded = [
            self._lc("a", _config_ds("m-a", ["a1", "a2"], b_number=[7, 7])),
            self._lc("b", _config_ds("m-b", ["b2", "b1"], b_number=[7, 7])),
        ]
        assert check_config_alignment(loaded).status == "unverified"

    def test_null_shared_key_is_unverified(self):
        loaded = [
            self._lc("a", _config_ds("m-a", ["a1", "a2"], id=[None, None])),
            self._lc("b", _config_ds("m-b", ["b2", "b1"], id=[None, None])),
        ]
        assert check_config_alignment(loaded).status == "unverified"

    def test_nan_in_composite_key_does_not_falsely_make_rows_unique(self):
        # Two rows with ("b123", NaN) are identical, not unique.
        ds = _config_ds(
            "m-a", ["a1", "a2"], b_number=["b123", "b123"], page_index=[float("nan"), float("nan")]
        )
        assert not alignment_keys_identify_rows(ds, ["b_number", "page_index"])
        loaded = [self._lc("a", ds), self._lc("b", ds)]
        assert check_config_alignment(loaded).status == "unverified"

    def test_combined_keys_can_identify_rows(self):
        loaded = [
            self._lc(
                "a",
                _config_ds("m-a", ["a1", "a2"], b_number=[7, 7], page_index=[0, 1]),
            ),
            self._lc(
                "b",
                _config_ds("m-b", ["b1", "b2"], b_number=[7, 7], page_index=[0, 1]),
            ),
        ]
        assert check_config_alignment(loaded).status == "ok"

    def test_partial_when_some_configs_share_no_keys(self):
        # One sibling verifies, another shares nothing — the whole set must NOT
        # read as "ok" off the single passing config (review finding #1).
        loaded = [
            self._lc("a", _config_ds("m-a", ["a1", "a2"], b_number=[1, 2])),
            self._lc("b", _config_ds("m-b", ["b1", "b2"], b_number=[1, 2])),
            self._lc("c", _config_ds("m-c", ["c1", "c2"])),
        ]
        result = check_config_alignment(loaded)
        assert result.status == "partial"
        assert result.verified_configs == ["b"]
        assert result.unverified_configs == ["c"]

    def test_config_status_reports_per_config(self):
        loaded = [
            self._lc("a", _config_ds("m-a", ["a1", "a2"], b_number=[1, 2])),
            self._lc("b", _config_ds("m-b", ["b1", "b2"], b_number=[1, 2])),
            self._lc("c", _config_ds("m-c", ["c1", "c2"])),
        ]
        result = check_config_alignment(loaded)
        assert result.config_status("a") == "reference"
        assert result.config_status("b") == "ok"
        assert result.config_status("c") == "unverified"


class TestLoadConfigDatasetAlignment:
    @patch("ocr_bench.dataset.load_dataset")
    def test_aligned_configs_merge(self, mock_load):
        mock_load.side_effect = [
            _config_ds("m-a", ["a1", "a2"], b_number=[10, 20]),
            _config_ds("m-b", ["b1", "b2"], b_number=[10, 20]),
        ]
        ds, cols = load_config_dataset("repo/id", ["cfg_a", "cfg_b"])
        assert len(ds) == 2
        assert cols == {"cfg_a": "m-a", "cfg_b": "m-b"}
        assert ds[1]["cfg_a"] == "a2"
        assert ds[1]["cfg_b"] == "b2"

    @patch("ocr_bench.dataset.load_dataset")
    def test_misaligned_configs_raise(self, mock_load):
        # Rows 1 and 2 swapped in the second config → row-1 mismatch.
        mock_load.side_effect = [
            _config_ds("m-a", ["a1", "a2", "a3"], b_number=[10, 20, 30]),
            _config_ds("m-b", ["b1", "b2", "b3"], b_number=[10, 30, 20]),
        ]
        with pytest.raises(DatasetError, match=r"row 1"):
            load_config_dataset("repo/id", ["cfg_a", "cfg_b"])

    @patch("ocr_bench.dataset.load_dataset")
    def test_misaligned_error_names_config(self, mock_load):
        mock_load.side_effect = [
            _config_ds("m-a", ["a1", "a2"], b_number=[10, 20]),
            _config_ds("m-b", ["b1", "b2"], b_number=[10, 99]),
        ]
        with pytest.raises(DatasetError, match=r"cfg_b"):
            load_config_dataset("repo/id", ["cfg_a", "cfg_b"])

    @patch("ocr_bench.dataset.load_dataset")
    def test_no_shared_columns_warns(self, mock_load):
        import structlog

        mock_load.side_effect = [
            _config_ds("m-a", ["a1", "a2"]),
            _config_ds("m-b", ["b1", "b2"]),
        ]
        with structlog.testing.capture_logs() as logs:
            load_config_dataset("repo/id", ["cfg_a", "cfg_b"])
        assert any(e.get("event") == "alignment_unverified" for e in logs)

    @patch("ocr_bench.dataset.load_dataset")
    def test_row_count_mismatch_raises(self, mock_load):
        # Differing lengths must fail loudly, not silently truncate (review #2).
        mock_load.side_effect = [
            _config_ds("m-a", ["a1", "a2", "a3"], b_number=[10, 20, 30]),
            _config_ds("m-b", ["b1", "b2"], b_number=[10, 20]),
        ]
        with pytest.raises(DatasetError, match=r"[Rr]ow-count mismatch"):
            load_config_dataset("repo/id", ["cfg_a", "cfg_b"])

    @patch("ocr_bench.dataset.load_dataset")
    def test_partial_alignment_warns_not_raises(self, mock_load):
        import structlog

        # cfg_b shares b_number (verified); cfg_c shares nothing (unverified).
        mock_load.side_effect = [
            _config_ds("m-a", ["a1", "a2"], b_number=[10, 20]),
            _config_ds("m-b", ["b1", "b2"], b_number=[10, 20]),
            _config_ds("m-c", ["c1", "c2"]),
        ]
        with structlog.testing.capture_logs() as logs:
            _, cols = load_config_dataset("repo/id", ["cfg_a", "cfg_b", "cfg_c"])
        assert len(cols) == 3  # merge still proceeds
        warns = [e for e in logs if e.get("event") == "alignment_unverified"]
        assert warns and warns[0]["status"] == "partial"
        assert warns[0]["unverified_configs"] == ["cfg_c"]


# ---------------------------------------------------------------------------
# load_flat_dataset
# ---------------------------------------------------------------------------


class TestLoadFlatDataset:
    @patch("ocr_bench.dataset.load_dataset")
    def test_auto_discover(self, mock_load):
        info = json.dumps({"column_name": "ocr_out", "model_id": "model-x"})
        ds = Dataset.from_dict(
            {
                "image": [None],
                "ocr_out": ["text"],
                "inference_info": [info],
            }
        )
        mock_load.return_value = ds

        result_ds, ocr_cols = load_flat_dataset("repo/id")
        assert ocr_cols == {"ocr_out": "model-x"}
        assert len(result_ds) == 1

    @patch("ocr_bench.dataset.load_dataset")
    def test_explicit_columns(self, mock_load):
        ds = Dataset.from_dict({"image": [None], "my_col": ["text"]})
        mock_load.return_value = ds

        _, ocr_cols = load_flat_dataset("repo/id", columns=["my_col"])
        assert ocr_cols == {"my_col": "my_col"}

    @patch("ocr_bench.dataset.load_dataset")
    def test_invalid_column_raises(self, mock_load):
        ds = Dataset.from_dict({"image": [None], "real_col": ["text"]})
        mock_load.return_value = ds

        with pytest.raises(DatasetError, match="Column 'missing' not found"):
            load_flat_dataset("repo/id", columns=["missing"])

    @patch("ocr_bench.dataset.load_dataset")
    def test_empty_split_raises_a_clear_error(self, mock_load):
        # Before, discover_ocr_columns raised IndexError on inference_info[0].
        info = json.dumps({"column_name": "ocr_out", "model_id": "model-x"})
        empty = Dataset.from_dict({"image": [None], "ocr_out": ["t"], "inference_info": [info]})
        mock_load.return_value = empty.select([])

        with pytest.raises(DatasetError, match=r"repo/id \(split 'test'\) has no rows"):
            load_flat_dataset("repo/id", split="test")


def _hub_error(error_class, repo_id):
    response = SimpleNamespace(status_code=404, headers={}, request=None)
    return error_class(f"{repo_id} not found", response=response)


class TestRequireDatasetRepo:
    def test_existing_repo_passes(self):
        api = MagicMock()
        require_dataset_repo("user/data", api=api)
        api.repo_info.assert_called_once_with("user/data", repo_type="dataset")

    def test_missing_repo_names_the_repo_and_its_type(self):
        api = MagicMock()
        api.repo_info.side_effect = _hub_error(RepositoryNotFoundError, "user/missing")
        with pytest.raises(DatasetError) as exc_info:
            require_dataset_repo("user/missing", api=api)
        message = str(exc_info.value)
        assert "Dataset repo 'user/missing' was not found on the Hub" in message
        assert "repo type: dataset" in message
        assert "hf auth login" in message
        assert "discussions" not in message

    def test_gated_repo_error_is_not_reported_as_missing(self):
        api = MagicMock()
        api.repo_info.side_effect = _hub_error(GatedRepoError, "user/gated")
        with pytest.raises(GatedRepoError):
            require_dataset_repo("user/gated", api=api)


def test_discover_pr_configs_reports_ignored_duplicates():
    from unittest.mock import MagicMock

    def disc(num, title):
        d = MagicMock()
        d.num, d.title, d.is_pull_request, d.status, d.author = num, title, True, "open", "repo"
        return d

    api = MagicMock()
    api.get_repo_discussions.return_value = [
        disc(22, "New [dots-ocr]"),
        disc(9, "Add [nuextract3]"),
        disc(2, "Old [dots-ocr]"),
    ]
    duplicates: dict[str, list[int]] = {}
    discover_pr_configs("repo/id", api=api, duplicates=duplicates)
    assert duplicates == {"dots-ocr": [2]}


class TestDiscoverPrConfigsAgainstMain:
    """An open PR older than main's outputs for the same config is passed over."""

    @staticmethod
    def _disc(num, title):
        d = MagicMock()
        d.num, d.title, d.is_pull_request, d.status, d.author = num, title, True, "open", "repo"
        return d

    @staticmethod
    def _api(discussions, dates):
        """dates: {(path, revision): datetime}; a missing key means no such path."""
        from types import SimpleNamespace

        api = MagicMock()
        api.get_repo_discussions.return_value = discussions

        def paths_info(repo_id, paths, revision, repo_type, expand):
            date = dates.get((paths[0], revision))
            if date is None:
                return []
            return [SimpleNamespace(path=paths[0], last_commit=SimpleNamespace(date=date))]

        api.get_paths_info.side_effect = paths_info
        return api

    FEB = datetime(2026, 2, 24, tzinfo=UTC)
    JUL = datetime(2026, 7, 8, tzinfo=UTC)
    NOV = datetime(2026, 11, 3, tzinfo=UTC)

    def test_main_newer_than_pr_drops_the_pr(self):
        # A failed run's PR #2 was left open; the re-run was merged to main.
        api = self._api(
            [self._disc(9, "Add [nuextract3]"), self._disc(2, "Add [dots-ocr]")],
            {("dots-ocr", "main"): self.NOV, ("dots-ocr", "refs/pr/2"): self.FEB},
        )
        superseded: dict[str, list[int]] = {}
        names, revisions = discover_pr_configs(
            "repo/id", api=api, main_configs=["dots-ocr"], superseded=superseded
        )
        assert names == ["nuextract3"]
        assert revisions == {"nuextract3": "refs/pr/9"}
        assert superseded == {"dots-ocr": [2]}

    def test_pr_newer_than_main_is_kept(self):
        # A newer re-run in PR #16 than the glm-ocr outputs merged to main.
        api = self._api(
            [self._disc(16, "Add [glm-ocr]")],
            {("glm-ocr", "main"): self.FEB, ("glm-ocr", "refs/pr/16"): self.JUL},
        )
        superseded: dict[str, list[int]] = {}
        names, revisions = discover_pr_configs(
            "repo/id", api=api, main_configs=["glm-ocr"], superseded=superseded
        )
        assert names == ["glm-ocr"]
        assert revisions == {"glm-ocr": "refs/pr/16"}
        assert superseded == {}

    def test_config_not_on_main_is_not_checked(self):
        api = self._api([self._disc(9, "Add [nuextract3]")], {})
        names, _ = discover_pr_configs("repo/id", api=api, main_configs=["dots-ocr"])
        assert names == ["nuextract3"]
        api.get_paths_info.assert_not_called()

    def test_missing_dates_keep_the_pr(self):
        # Main declares the config but has no <config>/ folder to date.
        api = self._api([self._disc(2, "Add [dots-ocr]")], {("dots-ocr", "refs/pr/2"): self.FEB})
        names, revisions = discover_pr_configs("repo/id", api=api, main_configs=["dots-ocr"])
        assert names == ["dots-ocr"]
        assert revisions == {"dots-ocr": "refs/pr/2"}

    def test_pr_without_config_folder_is_kept(self):
        api = self._api([self._disc(2, "Add [dots-ocr]")], {("dots-ocr", "main"): self.NOV})
        names, _ = discover_pr_configs("repo/id", api=api, main_configs=["dots-ocr"])
        assert names == ["dots-ocr"]

    def test_equal_dates_keep_the_pr(self):
        api = self._api(
            [self._disc(2, "Add [dots-ocr]")],
            {("dots-ocr", "main"): self.JUL, ("dots-ocr", "refs/pr/2"): self.JUL},
        )
        names, _ = discover_pr_configs("repo/id", api=api, main_configs=["dots-ocr"])
        assert names == ["dots-ocr"]

    def test_reads_dates_from_hub_folder_objects(self):
        """get_paths_info(expand=True) returns RepoFolder objects with last_commit."""
        from huggingface_hub.hf_api import RepoFolder

        def folder(date):
            return RepoFolder(
                path="dots-ocr",
                oid="0" * 40,
                lastCommit={"id": "1" * 40, "title": "Add", "date": date},
            )

        api = MagicMock()
        api.get_repo_discussions.return_value = [self._disc(2, "Add [dots-ocr]")]
        by_revision = {
            "main": folder("2026-11-03T14:10:00.000Z"),
            "refs/pr/2": folder("2026-02-24T17:54:53.000Z"),
        }
        api.get_paths_info.side_effect = lambda repo_id, paths, revision, **kw: [
            by_revision[revision]
        ]
        superseded: dict[str, list[int]] = {}
        names, _ = discover_pr_configs(
            "repo/id", api=api, main_configs=["dots-ocr"], superseded=superseded
        )
        assert names == []
        assert superseded == {"dots-ocr": [2]}

    def test_lookup_error_keeps_the_pr(self):
        api = self._api([self._disc(2, "Add [dots-ocr]")], {})
        api.get_paths_info.side_effect = RuntimeError("Hub unavailable")
        names, _ = discover_pr_configs("repo/id", api=api, main_configs=["dots-ocr"])
        assert names == ["dots-ocr"]

    def test_superseded_pr_is_not_merged_and_has_no_duplicate_entry(self):
        api = self._api(
            [
                self._disc(5, "Rerun [dots-ocr]"),
                self._disc(3, "Add [glm-ocr]"),
                self._disc(2, "Add [dots-ocr]"),
            ],
            {("dots-ocr", "main"): self.NOV, ("dots-ocr", "refs/pr/5"): self.JUL},
        )
        duplicates: dict[str, list[int]] = {}
        superseded: dict[str, list[int]] = {}
        names, revisions = discover_pr_configs(
            "repo/id",
            merge=True,
            api=api,
            duplicates=duplicates,
            main_configs=["dots-ocr"],
            superseded=superseded,
        )
        assert names == ["glm-ocr"]
        assert revisions == {}
        api.merge_pull_request.assert_called_once_with("repo/id", 3, repo_type="dataset")
        assert superseded == {"dots-ocr": [2, 5]}
        assert duplicates == {}
