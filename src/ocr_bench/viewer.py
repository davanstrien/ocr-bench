"""Results viewer — data loading and helpers for OCR bench results."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any

import structlog
from datasets import Image as DatasetsImage
from datasets import load_dataset

if TYPE_CHECKING:
    from PIL import Image

logger = structlog.get_logger()


class _UnsetType:
    """Sentinel distinguishing omitted ``revision`` from an explicit ``None``."""


_UNSET = _UnsetType()


def _latest_revision(repo_id: str) -> str | None:
    """Resolve the results repo's latest commit SHA.

    Pinning ``load_dataset`` to this explicit revision (rather than the bare
    ``main`` pointer) guarantees the viewer serves the just-published results
    instead of a stale cached snapshot — the freshness half of the incident in
    issue #37. Returns ``None`` if it can't be resolved, in which case callers
    fall back to ``load_dataset``'s default resolution.
    """
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(repo_id).sha
    except Exception as exc:
        logger.warning("could_not_resolve_revision", repo=repo_id, error=str(exc))
        return None


def load_results(
    repo_id: str,
    *,
    revision: str | None | _UnsetType = _UNSET,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load leaderboard and comparisons from a Hub results dataset.

    Resolves the repo's latest revision up front (unless already provided by the
    caller) and pins every load to it, so a warm cache never serves stale results.

    Returns:
        (leaderboard_rows, comparison_rows)
    """
    resolved_revision = _latest_revision(repo_id) if isinstance(revision, _UnsetType) else revision

    leaderboard_ds = load_dataset(repo_id, split="train", revision=resolved_revision)
    leaderboard_rows = [dict(row) for row in leaderboard_ds]

    try:
        comparisons_ds = load_dataset(
            repo_id, name="comparisons", split="train", revision=resolved_revision
        )
    except Exception as exc:
        logger.warning("comparisons_load_failed", repo=repo_id, error=str(exc))
        return leaderboard_rows, []
    comparison_rows = [dict(row) for row in comparisons_ds]

    return leaderboard_rows, comparison_rows


def _load_source_metadata(
    repo_id: str,
    *,
    revision: str | None | _UnsetType = _UNSET,
) -> dict[str, Any]:
    """Load the latest run metadata used to resolve source images."""
    resolved_revision = _latest_revision(repo_id) if isinstance(revision, _UnsetType) else revision
    try:
        meta_ds = load_dataset(repo_id, name="metadata", split="train", revision=resolved_revision)
        if len(meta_ds) > 0:
            return dict(meta_ds[-1])
    except Exception as exc:
        logger.warning("could_not_load_metadata", repo=repo_id, error=str(exc))
    return {}


def _detect_image_column(dataset: Any) -> str | None:
    """Detect the image column via ``datasets.Image`` feature metadata.

    Falls back to an exact ``"image"`` column name only when ``features`` cannot
    be inspected (never matches metadata columns like ``image_id`` or ``image_url``).
    """
    features = getattr(dataset, "features", None)
    if isinstance(features, Mapping):
        for col, feat in features.items():
            if isinstance(feat, DatasetsImage):
                return str(col)
        return None

    column_names = getattr(dataset, "column_names", None) or ()
    return "image" if "image" in column_names else None


class ImageLoader:
    """Lazy image loader — fetches images from source dataset by sample_idx."""

    def __init__(
        self,
        source_dataset: str,
        from_prs: bool = False,
        source_split: str = "train",
        source_configs: list[str] | None = None,
        source_revisions: dict[str, str] | None = None,
        allowed_indices: Collection[int] | None = None,
        max_cache_size: int = 64,
    ):
        self._source = source_dataset
        self._from_prs = from_prs
        self._source_split = source_split
        # The configs the run judged, from its metadata. Images must come from
        # one of these: another open PR may cover different pages.
        self._source_configs = list(source_configs or [])
        # Where the run read each config ("refs/pr/N" or "main"), if recorded.
        self._source_revisions = dict(source_revisions or {})
        self._allowed_indices: frozenset[int] | None = (
            frozenset(allowed_indices) if allowed_indices is not None else None
        )
        self._max_cache_size = max(0, max_cache_size)
        self._cache: OrderedDict[int, Any] = OrderedDict()
        self._lock = threading.Lock()
        self._image_col: str | None = None
        self._config_name: str | None = None
        self._pr_revision: str | None = None
        self._available = True
        self._init_done = False

    def _init_source(self) -> None:
        """Lazy init: discover image column and PR revision on first call."""
        with self._lock:
            if self._init_done:
                return
            self._init_done = True

            try:
                if self._source_revisions:
                    # Use the revisions the run recorded, whatever from_prs says:
                    # PRs may since have been merged, closed or superseded, and a
                    # selection read entirely from main records from_prs=False.
                    configs = self._source_configs or list(self._source_revisions)
                    for config in configs:
                        revision = self._source_revisions.get(config, "main")
                        if revision != "main":
                            self._config_name, self._pr_revision = config, revision
                            break
                    else:
                        self._config_name = configs[0] if configs else None
                elif self._from_prs:
                    # Older metadata without revisions: rediscover open PRs.
                    from ocr_bench.dataset import discover_pr_configs

                    _, revisions = discover_pr_configs(
                        self._source, only=self._source_configs or None
                    )
                    # Prefer the run's own configs, in its order; a selected config
                    # without an open PR was loaded from main.
                    for config in self._source_configs or list(revisions):
                        self._config_name = config
                        self._pr_revision = revisions.get(config)
                        if self._pr_revision:
                            break
                elif self._source_configs:
                    # Config-per-model run read from main: use one of its configs,
                    # not the repo's default config.
                    self._config_name = self._source_configs[0]

                # Probe for image column by loading 1 row and inspecting its features
                probe = load_dataset(**self._load_kwargs(f"{self._source_split}[:1]"))
                self._image_col = _detect_image_column(probe)
                if not self._image_col:
                    logger.info("no_image_column_in_source", source=self._source)
                    self._available = False
            except Exception as exc:
                logger.warning("image_loader_init_failed", source=self._source, error=str(exc))
                self._available = False

    def _load_kwargs(self, split: str) -> dict[str, Any]:
        """load_dataset arguments for the resolved config and revision."""
        kwargs: dict[str, Any] = {"path": self._source, "split": split}
        if self._config_name:
            kwargs["name"] = self._config_name
        if self._pr_revision:
            kwargs["revision"] = self._pr_revision
        return kwargs

    def get(self, sample_idx: int) -> Image.Image | None:
        """Fetch image for an evaluated sample index. Returns None if disallowed or on failure."""
        if sample_idx < 0:
            return None
        if self._allowed_indices is not None and sample_idx not in self._allowed_indices:
            return None

        self._init_source()
        if not self._available or self._image_col is None:
            return None

        with self._lock:
            if sample_idx in self._cache:
                self._cache.move_to_end(sample_idx)
                return self._cache[sample_idx]

        try:
            row = load_dataset(
                **self._load_kwargs(f"{self._source_split}[{sample_idx}:{sample_idx + 1}]")
            )
            img = row[0][self._image_col]
        except Exception as exc:
            logger.warning("image_load_failed", sample_idx=sample_idx, error=str(exc))
            return None

        if self._max_cache_size > 0:
            with self._lock:
                self._cache[sample_idx] = img
                self._cache.move_to_end(sample_idx)
                while len(self._cache) > self._max_cache_size:
                    self._cache.popitem(last=False)
        return img


def _filter_comparisons(
    comparisons: list[dict[str, Any]],
    winner_filter: str,
    model_filter: str,
) -> list[dict[str, Any]]:
    """Filter comparison rows by winner and model."""
    filtered = comparisons
    if winner_filter and winner_filter != "All":
        filtered = [c for c in filtered if c.get("winner") == winner_filter]
    if model_filter and model_filter != "All":
        filtered = [
            c
            for c in filtered
            if c.get("model_a") == model_filter or c.get("model_b") == model_filter
        ]
    return filtered
