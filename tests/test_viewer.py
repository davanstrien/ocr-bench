"""Tests for the results viewer data layer."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ocr_bench.viewer import (
    ImageLoader,
    _filter_comparisons,
    _load_source_metadata,
    load_results,
)

SAMPLE_LEADERBOARD = [
    {"model": "DeepSeek-OCR", "elo": 1539, "wins": 5, "losses": 2, "ties": 1, "win_pct": 63},
    {"model": "LightOnOCR-2", "elo": 1530, "wins": 4, "losses": 3, "ties": 1, "win_pct": 50},
]

SAMPLE_COMPARISONS = [
    {
        "sample_idx": 0,
        "model_a": "DeepSeek-OCR",
        "model_b": "LightOnOCR-2",
        "winner": "A",
        "reason": "more complete",
        "agreement": "2/2",
        "text_a": "OCR text from DeepSeek",
        "text_b": "OCR text from LightOn",
        "col_a": "ocr_deepseek",
        "col_b": "ocr_lighton",
    },
    {
        "sample_idx": 1,
        "model_a": "DeepSeek-OCR",
        "model_b": "LightOnOCR-2",
        "winner": "tie",
        "reason": "similar quality",
        "agreement": "2/2",
        "text_a": "Same text A",
        "text_b": "Same text B",
        "col_a": "ocr_deepseek",
        "col_b": "ocr_lighton",
    },
    {
        "sample_idx": 2,
        "model_a": "DeepSeek-OCR",
        "model_b": "LightOnOCR-2",
        "winner": "B",
        "reason": "better formatting",
        "agreement": "1/1",
        "text_a": "Text A sample 2",
        "text_b": "Text B sample 2",
        "col_a": "ocr_deepseek",
        "col_b": "ocr_lighton",
    },
]


class TestLoadResults:
    @patch("ocr_bench.viewer._latest_revision", return_value="sha123")
    @patch("ocr_bench.viewer.load_dataset")
    def test_returns_leaderboard_and_comparisons(self, mock_load, mock_rev):
        mock_lb_ds = MagicMock()
        mock_lb_ds.__iter__ = MagicMock(return_value=iter(SAMPLE_LEADERBOARD))
        mock_comp_ds = MagicMock()
        mock_comp_ds.__iter__ = MagicMock(return_value=iter(SAMPLE_COMPARISONS))

        def side_effect(repo_id, split=None, name=None, revision=None):
            # First call has no name (default config) → leaderboard.
            if name == "comparisons":
                return mock_comp_ds
            return mock_lb_ds

        mock_load.side_effect = side_effect

        lb, comps = load_results("user/results")
        assert len(lb) == 2
        assert lb[0]["model"] == "DeepSeek-OCR"
        assert len(comps) == 3
        assert comps[0]["text_a"] == "OCR text from DeepSeek"

    @patch("ocr_bench.viewer._latest_revision", return_value="sha123")
    @patch("ocr_bench.viewer.load_dataset")
    def test_pins_every_load_to_resolved_revision(self, mock_load, mock_rev):
        """load_results resolves the latest revision once and pins every load
        to it, so a warm cache never serves stale results (issue #37)."""
        mock_ds = MagicMock()
        mock_ds.__iter__ = MagicMock(return_value=iter(SAMPLE_LEADERBOARD))
        mock_load.return_value = mock_ds

        load_results("user/results")

        mock_rev.assert_called_once_with("user/results")
        assert mock_load.call_args_list  # sanity: it did load
        for call in mock_load.call_args_list:
            assert call.kwargs.get("revision") == "sha123"


class TestLoadSourceMetadata:
    @patch("ocr_bench.viewer._latest_revision", return_value="sha456")
    @patch("ocr_bench.viewer.load_dataset")
    def test_pins_metadata_load_to_revision(self, mock_load, mock_rev):
        mock_ds = MagicMock()
        mock_ds.__len__ = MagicMock(return_value=1)
        mock_ds.__getitem__ = MagicMock(return_value={"source_dataset": "user/source"})
        mock_load.return_value = mock_ds

        meta = _load_source_metadata("user/results")

        assert meta["source_dataset"] == "user/source"
        mock_rev.assert_called_once_with("user/results")
        assert mock_load.call_args.kwargs.get("revision") == "sha456"

    @patch("ocr_bench.viewer._latest_revision", return_value="sha456")
    @patch("ocr_bench.viewer.load_dataset")
    def test_returns_latest_metadata_row(self, mock_load, mock_rev):
        rows = [
            {"source_dataset": "user/source"},
            {"source_dataset": "user/source", "source_split": "validation"},
        ]
        mock_ds = MagicMock()
        mock_ds.__len__ = MagicMock(return_value=len(rows))
        mock_ds.__getitem__ = MagicMock(side_effect=rows.__getitem__)
        mock_load.return_value = mock_ds

        meta = _load_source_metadata("user/results")

        assert meta["source_split"] == "validation"


class TestImageLoader:
    @patch("ocr_bench.viewer.load_dataset")
    def test_uses_source_split_for_probe_and_row(self, mock_load):
        probe = MagicMock()
        probe.column_names = ["image"]
        mock_load.side_effect = [probe, [{"image": "page-image"}]]

        loader = ImageLoader("user/source", source_split="validation")

        assert loader.get(3) == "page-image"
        assert mock_load.call_args_list[0].kwargs["split"] == "validation[:1]"
        assert mock_load.call_args_list[1].kwargs["split"] == "validation[3:4]"

    @patch("ocr_bench.viewer.load_dataset")
    def test_old_metadata_defaults_to_train(self, mock_load):
        probe = MagicMock()
        probe.column_names = ["image"]
        mock_load.side_effect = [probe, [{"image": "page-image"}]]

        loader = ImageLoader("user/source")

        assert loader.get(0) == "page-image"
        assert mock_load.call_args_list[0].kwargs["split"] == "train[:1]"
        assert mock_load.call_args_list[1].kwargs["split"] == "train[0:1]"

    @patch("ocr_bench.viewer.load_dataset")
    def test_skips_image_metadata_columns_and_picks_datasets_image_feature(self, mock_load):
        from datasets import Features, Image, Value

        probe = MagicMock()
        probe.column_names = ["image_id", "image_url", "image_path", "page_scan"]
        probe.features = Features(
            {
                "image_id": Value("string"),
                "image_url": Value("string"),
                "image_path": Value("string"),
                "page_scan": Image(),
            }
        )
        mock_load.side_effect = [probe, [{"page_scan": "real-pil-image"}]]

        loader = ImageLoader("user/source")
        assert loader.get(0) == "real-pil-image"

    @patch("ocr_bench.viewer.load_dataset")
    def test_returns_none_when_features_have_no_image_column(self, mock_load):
        from datasets import Features, Value

        probe = MagicMock()
        probe.column_names = ["image", "image_url"]
        probe.features = Features({"image": Value("string"), "image_url": Value("string")})
        mock_load.return_value = probe

        loader = ImageLoader("user/source")
        assert loader.get(0) is None
        # Only probed once; never fetched row 0 because no Image feature exists
        assert mock_load.call_count == 1

    @patch("ocr_bench.viewer.load_dataset")
    def test_rejects_negative_and_disallowed_indices(self, mock_load):
        loader = ImageLoader("user/source", allowed_indices={1, 3})

        assert loader.get(-1) is None
        assert loader.get(0) is None
        assert loader.get(2) is None
        # Disallowed indices must not trigger any Hub calls
        mock_load.assert_not_called()

    @patch("ocr_bench.viewer.load_dataset")
    def test_bounded_lru_cache_eviction(self, mock_load):
        probe = MagicMock()
        probe.column_names = ["image"]
        mock_load.side_effect = [
            probe,
            [{"image": "img-0"}],
            [{"image": "img-1"}],
            [{"image": "img-2"}],
            [{"image": "img-1-reloaded"}],
        ]

        loader = ImageLoader("user/source", max_cache_size=2)
        assert loader.get(0) == "img-0"
        assert loader.get(1) == "img-1"
        # Touch 0 so 1 becomes least-recently-used
        assert loader.get(0) == "img-0"
        # Loading 2 evicts 1, keeping 0 and 2 cached
        assert loader.get(2) == "img-2"
        assert loader.get(0) == "img-0"  # still cached
        assert mock_load.call_count == 4  # 1 probe + 3 row loads
        # Reloading 1 must hit load_dataset again
        assert loader.get(1) == "img-1-reloaded"
        assert mock_load.call_count == 5


class TestSharedRevisionLoading:
    @patch("ocr_bench.viewer._latest_revision")
    @patch("ocr_bench.viewer.load_dataset")
    def test_explicit_revision_skips_latest_revision_lookup(self, mock_load, mock_rev):
        mock_ds = MagicMock()
        mock_ds.__iter__ = MagicMock(return_value=iter(SAMPLE_LEADERBOARD))
        mock_ds.__len__ = MagicMock(return_value=1)
        mock_ds.__getitem__ = MagicMock(return_value={"source_dataset": "user/source"})
        mock_load.return_value = mock_ds

        load_results("user/results", revision="pinned-sha")
        _load_source_metadata("user/results", revision="pinned-sha")
        _load_source_metadata("user/results", revision=None)

        mock_rev.assert_not_called()
        assert mock_load.call_args_list[0].kwargs["revision"] == "pinned-sha"
        assert mock_load.call_args_list[-1].kwargs["revision"] is None


class TestFilterComparisons:
    def test_no_filters(self):
        filtered = _filter_comparisons(SAMPLE_COMPARISONS, "All", "All")
        assert len(filtered) == 3

    def test_filter_by_winner_a(self):
        filtered = _filter_comparisons(SAMPLE_COMPARISONS, "A", "All")
        assert len(filtered) == 1
        assert filtered[0]["winner"] == "A"

    def test_filter_by_winner_tie(self):
        filtered = _filter_comparisons(SAMPLE_COMPARISONS, "tie", "All")
        assert len(filtered) == 1
        assert filtered[0]["winner"] == "tie"

    def test_filter_by_winner_b(self):
        filtered = _filter_comparisons(SAMPLE_COMPARISONS, "B", "All")
        assert len(filtered) == 1

    def test_filter_by_model(self):
        filtered = _filter_comparisons(SAMPLE_COMPARISONS, "All", "DeepSeek-OCR")
        assert len(filtered) == 3  # DeepSeek is model_a in all

    def test_combined_filters(self):
        filtered = _filter_comparisons(SAMPLE_COMPARISONS, "A", "DeepSeek-OCR")
        assert len(filtered) == 1

    def test_no_matches(self):
        filtered = _filter_comparisons(SAMPLE_COMPARISONS, "A", "NonexistentModel")
        assert len(filtered) == 0


class TestImageLoaderUsesJudgedConfigs:
    """Images must come from a config the run judged, not any open PR."""

    def _probe(self):
        probe = MagicMock()
        probe.column_names = ["image"]
        return probe

    @patch("ocr_bench.dataset.discover_pr_configs")
    @patch("ocr_bench.viewer.load_dataset")
    def test_excluded_pr_config_is_not_used(self, mock_load, mock_discover):
        mock_discover.return_value = (["dots-ocr"], {"dots-ocr": "refs/pr/22"})
        mock_load.side_effect = [self._probe(), [{"image": "page"}]]

        loader = ImageLoader("user/source", from_prs=True, source_configs=["glm-ocr", "dots-ocr"])
        assert loader.get(4) == "page"

        assert mock_discover.call_args.kwargs["only"] == ["glm-ocr", "dots-ocr"]
        for call in mock_load.call_args_list:
            assert call.kwargs["name"] == "dots-ocr"
            assert call.kwargs["revision"] == "refs/pr/22"
        assert mock_discover.call_count == 1  # resolved once, not per image

    @patch("ocr_bench.dataset.discover_pr_configs")
    @patch("ocr_bench.viewer.load_dataset")
    def test_selected_configs_on_main_load_without_revision(self, mock_load, mock_discover):
        mock_discover.return_value = ([], {})
        mock_load.side_effect = [self._probe(), [{"image": "page"}]]

        loader = ImageLoader("user/source", from_prs=True, source_configs=["glm-ocr"])
        assert loader.get(0) == "page"

        assert mock_load.call_args_list[1].kwargs["name"] == "glm-ocr"
        assert "revision" not in mock_load.call_args_list[1].kwargs

    @patch("ocr_bench.dataset.discover_pr_configs")
    @patch("ocr_bench.viewer.load_dataset")
    def test_old_metadata_without_configs_uses_first_pr(self, mock_load, mock_discover):
        mock_discover.return_value = (["a", "b"], {"a": "refs/pr/1", "b": "refs/pr/2"})
        mock_load.side_effect = [self._probe(), [{"image": "page"}]]

        loader = ImageLoader("user/source", from_prs=True)
        assert loader.get(0) == "page"

        assert mock_discover.call_args.kwargs["only"] is None
        assert mock_load.call_args_list[1].kwargs["name"] == "a"
        assert mock_load.call_args_list[1].kwargs["revision"] == "refs/pr/1"

    @patch("ocr_bench.dataset.discover_pr_configs")
    @patch("ocr_bench.viewer.load_dataset")
    def test_recorded_revisions_skip_discovery(self, mock_load, mock_discover):
        mock_load.side_effect = [self._probe(), [{"image": "page"}]]

        loader = ImageLoader(
            "user/source",
            from_prs=True,
            source_configs=["glm-ocr", "dots-ocr"],
            source_revisions={"glm-ocr": "main", "dots-ocr": "refs/pr/22"},
        )
        assert loader.get(1) == "page"

        mock_discover.assert_not_called()
        assert mock_load.call_args_list[1].kwargs["name"] == "dots-ocr"
        assert mock_load.call_args_list[1].kwargs["revision"] == "refs/pr/22"

    @patch("ocr_bench.dataset.discover_pr_configs")
    @patch("ocr_bench.viewer.load_dataset")
    def test_all_main_selection_with_from_prs_false_uses_selected_config(
        self, mock_load, mock_discover
    ):
        # `--from-prs --configs` that found nothing in PRs records from_prs=False.
        mock_load.side_effect = [self._probe(), [{"image": "page"}]]

        loader = ImageLoader(
            "user/source",
            from_prs=False,
            source_configs=["glm-ocr"],
            source_revisions={"glm-ocr": "main"},
        )
        assert loader.get(0) == "page"

        mock_discover.assert_not_called()
        assert mock_load.call_args_list[1].kwargs["name"] == "glm-ocr"
        assert "revision" not in mock_load.call_args_list[1].kwargs

    @patch("ocr_bench.viewer.load_dataset")
    def test_configs_on_main_without_revisions_use_first_config(self, mock_load):
        mock_load.side_effect = [self._probe(), [{"image": "page"}]]

        loader = ImageLoader("user/source", source_configs=["a", "b"])
        assert loader.get(0) == "page"

        assert mock_load.call_args_list[1].kwargs["name"] == "a"
