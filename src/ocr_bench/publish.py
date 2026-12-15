"""Hub publishing — push comparisons, leaderboard, and metadata configs to HF Hub."""

from __future__ import annotations

import datetime
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import structlog
from datasets import Dataset, load_dataset
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, DatasetCard, HfApi
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from ocr_bench.dataset import DatasetError
from ocr_bench.elo import ComparisonResult, Leaderboard, ShownFirst, compute_elo
from ocr_bench.judge import DEFAULT_MIN_CHARS, MAX_IMAGE_DIM, MAX_OCR_TEXT_LENGTH
from ocr_bench.run import MODEL_REGISTRY

logger = structlog.get_logger()

# Bumped whenever text normalization, delimiter escaping, min-char filtering, or
# auto-tie rules change in a way that alters what the judge sees or which pairs
# are auto-tied. Recorded in metadata and included in evaluation_provenance_hash
# so boards judged under different preprocessing rules fail closed on resume.
PREPROCESSING_VERSION = 3


@dataclass
class EvalMetadata:
    """Metadata for an evaluation run, stored alongside results on Hub.

    The comparison counts describe this run's judge effort:

    - ``total_comparisons``: pairs actually sent to a judge (judge calls).
    - ``valid_comparisons``: judged pairs that returned a usable verdict —
      excludes judge failures and auto-ties.
    - ``auto_tied``: identical-output pairs scored as ties *without* a judge
      call. Not judge calls, so excluded from the two counts above, but they
      still enter the leaderboard as ordinary ties.

    So the comparison log powering the leaderboard is ``valid_comparisons +
    auto_tied`` for a fresh run (existing comparisons add to it on incremental
    runs).
    """

    source_dataset: str
    judge_models: list[str]
    seed: int
    max_samples: int
    total_comparisons: int
    valid_comparisons: int
    # Source dataset split used to build the comparison grid. Historical
    # metadata rows predate this field and are interpreted as ``train`` by the
    # viewer for backward compatibility.
    source_split: str = "train"
    # Exact loaded-dataset identity and selection used by the resume guard.
    source_fingerprint: str = ""
    source_column_fingerprints: dict[str, str] = field(default_factory=dict)
    source_configs: list[str] = field(default_factory=list)
    # Where each source config was read from: "refs/pr/N" or "main".
    source_revisions: dict[str, str] = field(default_factory=dict)
    source_columns: dict[str, str] = field(default_factory=dict)
    # Unified column -> original output column selected from the source config.
    source_output_columns: dict[str, str] = field(default_factory=dict)
    # One-way identities of the raw CLI judge specs. Raw endpoint specs may
    # contain credentials or private hostnames and must never be published.
    judge_spec_hashes: list[str] = field(default_factory=list)
    auto_tied: int = 0
    # Global comparison budget for the run (--max-comparisons); None = uncapped.
    # ``budget_exhausted`` records whether the run stopped because it hit the cap
    # (as opposed to converging or exhausting the samples).
    max_comparisons: int | None = None
    budget_exhausted: bool = False
    from_prs: bool = False
    # model → count of error-sentinel outputs in the judged sample. They are
    # excluded from judging (issue #46).
    failed_outputs: dict[str, int] = field(default_factory=dict)
    # Models whose every output in the judged sample is an error sentinel. They
    # remain visible in the published data but must not receive an ordinary ELO
    # or leaderboard rank.
    failed_models: list[str] = field(default_factory=list)
    # Which rows ``failed_outputs`` and ``failed_models`` are counted over.
    # ``judge`` counts over the judged sample and records "sample". A row with
    # no value was written before this field: its counts are over every row of
    # the source dataset.
    failed_outputs_scope: str = "sample"
    # model → {"sampled_pages", "ranked_pages", "sentinel_pages"}: how many pages
    # of the judged sample its rating rests on (see integrity.ModelCoverage).
    # Reporting only; not part of the resume provenance.
    model_coverage: dict[str, dict[str, int]] = field(default_factory=dict)
    # Judge prompt provenance: which criteria profile (--criteria) was used and a
    # stable hash of the exact prompt template. Two boards judged under different
    # prompts share a judge model but differ here, so they stay distinguishable.
    criteria: str = "default"
    prompt_hash: str = ""
    timestamp: str = ""
    max_ocr_text_len: int = MAX_OCR_TEXT_LENGTH
    judge_image_dim: int = MAX_IMAGE_DIM
    # "normalized" (HTML flattened before the cap) or "raw" (capped as-is).
    # Changes verdicts, so it's provenance alongside the caps.
    judge_text_mode: str = "normalized"
    min_chars: int = DEFAULT_MIN_CHARS
    preprocessing_version: int = PREPROCESSING_VERSION
    # Whether adaptive early stopping was enabled (default True) or disabled (--no-adaptive).
    adaptive: bool | None = None
    # The ocr-bench version that judged this run.
    ocr_bench_version: str = ""
    # Whether each non-identical pair was judged in both A/B presentation orders.
    # None on historical rows written before both-order judging was added.
    both_orders: bool | None = None
    # Order-bias diagnostics across the board's judged comparisons (reporting only;
    # not part of the resume provenance).
    both_order_pairs: int = 0
    order_consistency: float | None = None
    hard_flip_rate: float | None = None
    first_shown_win_rate: float | None = None
    # Explicit --reasoning-effort passed to the judge backend (None = backend default).
    reasoning_effort: str | None = None
    # Per-model count of comparisons in this run that returned no valid judge verdict.
    # Reporting only; not part of the resume provenance.
    judge_failures_by_model: dict[str, int] = field(default_factory=dict)
    # Number of judge calls in this run truncated at max_tokens (finish_reason == "length").
    # Reporting only; not part of the resume provenance.
    judge_truncated_calls: int = 0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.datetime.now(datetime.UTC).isoformat()


@dataclass
class RepoVisibility:
    """Outcome of :func:`ensure_dataset_repo` for one destination repo.

    - ``private``: whether the destination repo is private, as read back from the Hub.
    - ``created``: whether this call created it.
    - ``inherited``: whether privacy was required only because the source is
      private or gated (not because ``--private`` was passed).
    - ``public_with_restricted_source``: the destination is public although its
      source is private or gated; only possible when ``allow_public`` is set.
    """

    private: bool
    created: bool = False
    inherited: bool = False
    public_with_restricted_source: bool = False


def _is_restricted(info) -> bool:
    """Whether a repo's content is not open to everyone: private or gated."""
    return bool(getattr(info, "private", False)) or bool(getattr(info, "gated", False))


def ensure_dataset_repo(
    repo_id: str,
    *,
    private: bool,
    allow_public: bool = False,
    source_repo: str | None = None,
    create: bool = True,
    api: HfApi | None = None,
) -> RepoVisibility:
    """Create or check a dataset repo before data derived from ``source_repo`` lands in it.

    OCR outputs and judge results embed text from the source pages, and
    ``push_to_hub`` creates a missing repo with the account's default
    visibility, which is usually public. So this runs before any write.

    The destination must be private when ``private`` is set, or when the
    source is private or gated and ``allow_public`` is not set. Then:

    - A missing repo is created private.
    - An existing repo keeps its visibility; this never changes it. If it is
      public, :class:`DatasetError` is raised and nothing is written.
    - After creating, the visibility is read back, so a repo created public
      by another process at the same moment is also refused.

    Otherwise a missing repo is created with ``private=None``, which keeps an
    organization's default visibility.

    With ``create=False`` this is a read-only check: an existing repo is
    checked as above, and a missing repo is left missing (returned as not
    private, not created). Callers use it to fail before any other write,
    then call again with ``create=True`` just before the first write.
    """
    api = api or HfApi()
    source_restricted = False
    if source_repo:
        source_restricted = _is_restricted(api.repo_info(source_repo, repo_type="dataset"))
    require_private = private or (source_restricted and not allow_public)

    created = False
    try:
        info = api.repo_info(repo_id, repo_type="dataset")
    except GatedRepoError as exc:  # subclass of RepositoryNotFoundError: it exists
        raise DatasetError(
            f"Cannot check the visibility of {repo_id}: it is gated and this token "
            "has no access. Nothing was written."
        ) from exc
    except RepositoryNotFoundError:
        if not create:
            return RepoVisibility(private=False, inherited=require_private and not private)
        api.create_repo(
            repo_id,
            repo_type="dataset",
            private=True if require_private else None,
            exist_ok=True,
        )
        created = True
        info = api.repo_info(repo_id, repo_type="dataset")
        logger.info("created_dataset_repo", repo=repo_id, private=bool(info.private))

    is_private = bool(info.private)
    if require_private and not is_private:
        if private:
            reason = "--private was set"
        else:
            reason = (
                f"its source {source_repo} is private or gated, so it would publish "
                "text from those pages (pass --public to allow this)"
            )
        state = "was created public by another process" if created else "exists and is public"
        raise DatasetError(
            f"{repo_id} {state}, but {reason}. Nothing was written. Make the repo "
            "private on the Hub, or choose a different repo id."
        )
    return RepoVisibility(
        private=is_private,
        created=created,
        inherited=require_private and not private,
        public_with_restricted_source=source_restricted and not is_private,
    )


def _config_is_absent(repo_id: str, config_name: str) -> bool:
    """Return whether a failed optional-config load is a genuine first-run miss.

    A results publish replaces Hub configs. Treating every read error as "no
    history" can therefore turn a transient/schema failure into destructive
    overwrite. Only a missing repo or missing config directory is safely empty;
    if files exist, the original load failure must abort the run.
    """
    try:
        files = HfApi().list_repo_files(repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        return True
    except Exception as exc:
        raise OSError(
            f"Could not verify existing results in {repo_id}; refusing to overwrite "
            f"history after the '{config_name}' config failed to load: {exc}"
        ) from exc
    return not any(path.startswith(f"{config_name}/") for path in files)


def _stored_shown_first(value: object) -> ShownFirst:
    """The display order of a stored row; "" for a missing or unknown value."""
    if value == "A":
        return "A"
    if value == "B":
        return "B"
    return ""


def load_existing_comparisons(repo_id: str, revision: str | None = None) -> list[ComparisonResult]:
    """Load existing comparisons without failing open on uncertain read errors.

    The stored winner is already unswapped (canonical), so ``swapped=False``.
    ``shown_first`` carries the display order the judge saw; it is empty for
    rows written before it was recorded.
    Returns an empty list only when the repo/config genuinely has no comparison
    files. If files exist but loading fails, raises ``OSError`` so a later push
    cannot replace history with a partial current run.
    """
    try:
        ds = load_dataset(repo_id, name="comparisons", split="train", revision=revision)
        results = []
        for row in ds:
            results.append(
                ComparisonResult(
                    sample_idx=row["sample_idx"],
                    model_a=row["model_a"],
                    model_b=row["model_b"],
                    winner=row["winner"],
                    reason=row.get("reason", ""),
                    agreement=row.get("agreement", "1/1"),
                    swapped=False,
                    shown_first=_stored_shown_first(row.get("shown_first")),
                    text_a=row.get("text_a", ""),
                    text_b=row.get("text_b", ""),
                    col_a=row.get("col_a", ""),
                    col_b=row.get("col_b", ""),
                    truncated_a=row.get("truncated_a"),
                    truncated_b=row.get("truncated_b"),
                    provenance_hash=row.get("provenance_hash", ""),
                    judge_model=row.get("judge_model") or "",
                    finish_reason=row.get("finish_reason") or "",
                )
            )
    except Exception as exc:
        if _config_is_absent(repo_id, "comparisons"):
            logger.info("no_existing_comparisons", repo=repo_id, reason=str(exc))
            return []
        raise OSError(
            f"Existing comparisons in {repo_id} could not be loaded; refusing to "
            "overwrite Hub history"
        ) from exc

    logger.info("loaded_existing_comparisons", repo=repo_id, n=len(results))
    return results


def load_existing_metadata(repo_id: str, revision: str | None = None) -> list[dict]:
    """Load metadata, returning empty only for a genuinely absent config."""
    try:
        ds = load_dataset(repo_id, name="metadata", split="train", revision=revision)
        return [dict(row) for row in ds]
    except Exception as exc:
        if _config_is_absent(repo_id, "metadata"):
            logger.info("no_existing_metadata", repo=repo_id, reason=str(exc))
            return []
        raise OSError(
            f"Existing metadata in {repo_id} could not be loaded; refusing to overwrite Hub history"
        ) from exc


def _get_model_sizes() -> dict[str, str]:
    """Build model_id → size lookup from the model registry."""
    return {cfg.model_id: cfg.size for cfg in MODEL_REGISTRY.values()}


def evaluation_provenance_hash(
    *,
    source_dataset: str,
    source_split: str,
    source_fingerprint: str,
    source_column_fingerprints: dict[str, str],
    source_columns: dict[str, str],
    source_output_columns: dict[str, str],
    judge_specs: list[str],
    seed: int,
    max_samples: int,
    prompt_hash: str,
    judge_text_mode: str,
    max_ocr_text_len: int,
    judge_image_dim: int,
    max_tokens: int,
    min_chars: int,
    preprocessing_version: int = PREPROCESSING_VERSION,
    reasoning_effort: str | None = None,
    both_orders: bool = False,
) -> str:
    """Hash every input that determines which verdicts are safe to reuse.

    The comparison config carries this hash on every row, including mid-run
    checkpoints. That lets a killed first run resume safely before a final
    metadata row exists, while results produced before this guard fail closed.
    """
    payload: dict[str, object] = {
        "source_dataset": source_dataset,
        "source_split": source_split,
        "source_fingerprint": source_fingerprint,
        "source_column_fingerprints": source_column_fingerprints,
        "source_columns": source_columns,
        "source_output_columns": source_output_columns,
        "judge_specs": judge_specs,
        "seed": seed,
        "max_samples": max_samples,
        "prompt_hash": prompt_hash,
        "judge_text_mode": judge_text_mode,
        "max_ocr_text_len": max_ocr_text_len,
        "judge_image_dim": judge_image_dim,
        "max_tokens": max_tokens,
        "min_chars": min_chars,
        "preprocessing_version": preprocessing_version,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if both_orders:
        payload["both_orders"] = True
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def hash_judge_specs(judge_specs: list[str]) -> list[str]:
    """Return publish-safe identities for potentially sensitive judge specs."""
    return [hashlib.sha256(spec.encode()).hexdigest() for spec in judge_specs]


def build_leaderboard_rows(
    board: Leaderboard,
    failed_models: list[str] | None = None,
    failed_outputs: dict[str, int] | None = None,
) -> list[dict]:
    """Convert a Leaderboard into rows suitable for a Hub dataset.

    All-sentinel models are appended as explicit ``status="failed"`` rows
    without an ELO or rankable score. Models with a
    smaller non-zero failure count remain rankable but carry ``degraded`` status
    so every consumer, including the web viewer, can surface the caveat.
    """
    sizes = _get_model_sizes()
    failed = set(failed_models or [])
    failure_counts = failed_outputs or {}
    rows = []
    for model, elo in board.ranked:
        if model in failed:
            continue
        total = board.wins[model] + board.losses[model] + board.ties[model]
        row = {
            "model": model,
            "elo": round(elo),
            "params": sizes.get(model, ""),
            "wins": board.wins[model],
            "losses": board.losses[model],
            "ties": board.ties[model],
            "win_pct": round(board.wins[model] / total * 100) if total > 0 else 0,
            "status": "degraded" if failure_counts.get(model, 0) else "ranked",
            "failed_outputs": failure_counts.get(model, 0),
        }
        if board.elo_ci and model in board.elo_ci:
            lo, hi = board.elo_ci[model]
            row["elo_low"] = round(lo)
            row["elo_high"] = round(hi)
        rows.append(row)

    for model in sorted(failed):
        rows.append(
            {
                "model": model,
                "elo": None,
                "params": sizes.get(model, ""),
                "wins": board.wins.get(model, 0),
                "losses": board.losses.get(model, 0),
                "ties": board.ties.get(model, 0),
                "win_pct": None,
                "status": "failed",
                "failed_outputs": failure_counts.get(model, 0),
            }
        )
    return rows


def build_metadata_row(metadata: EvalMetadata) -> dict:
    """Convert EvalMetadata into a single row for a Hub dataset."""
    return {
        "source_dataset": metadata.source_dataset,
        "source_split": metadata.source_split,
        "source_fingerprint": metadata.source_fingerprint,
        "source_column_fingerprints": json.dumps(
            metadata.source_column_fingerprints, sort_keys=True
        ),
        "source_configs": json.dumps(metadata.source_configs),
        "source_revisions": json.dumps(metadata.source_revisions, sort_keys=True),
        "source_columns": json.dumps(metadata.source_columns, sort_keys=True),
        "source_output_columns": json.dumps(metadata.source_output_columns, sort_keys=True),
        "judge_models": json.dumps(metadata.judge_models),
        "judge_spec_hashes": json.dumps(metadata.judge_spec_hashes),
        "seed": metadata.seed,
        "max_samples": metadata.max_samples,
        "total_comparisons": metadata.total_comparisons,
        "valid_comparisons": metadata.valid_comparisons,
        "auto_tied": metadata.auto_tied,
        "max_comparisons": metadata.max_comparisons,
        "budget_exhausted": metadata.budget_exhausted,
        "from_prs": metadata.from_prs,
        "failed_outputs": json.dumps(metadata.failed_outputs),
        "failed_models": json.dumps(metadata.failed_models),
        "failed_outputs_scope": metadata.failed_outputs_scope,
        "model_coverage": json.dumps(metadata.model_coverage, sort_keys=True),
        "criteria": metadata.criteria,
        "prompt_hash": metadata.prompt_hash,
        "timestamp": metadata.timestamp,
        "max_ocr_text_len": metadata.max_ocr_text_len,
        "judge_image_dim": metadata.judge_image_dim,
        "judge_text_mode": metadata.judge_text_mode,
        "min_chars": metadata.min_chars,
        "preprocessing_version": metadata.preprocessing_version,
        "adaptive": metadata.adaptive,
        "both_orders": metadata.both_orders,
        "both_order_pairs": metadata.both_order_pairs,
        "order_consistency": metadata.order_consistency,
        "hard_flip_rate": metadata.hard_flip_rate,
        "first_shown_win_rate": metadata.first_shown_win_rate,
        "reasoning_effort": metadata.reasoning_effort,
        "judge_failures_by_model": json.dumps(metadata.judge_failures_by_model, sort_keys=True),
        "judge_truncated_calls": metadata.judge_truncated_calls,
        "ocr_bench_version": metadata.ocr_bench_version,
    }


def _align_metadata_rows(rows: list[dict]) -> list[dict]:
    """Give every metadata row the same keys (union), filling gaps with None.

    ``Dataset.from_list`` infers its schema from the *first* row only, so a
    newer row carrying columns that older rows lack (e.g. the budget fields
    added here) would be silently dropped whenever an older row comes first.
    Taking the union of keys keeps the append-only metadata log
    forward-compatible as new fields are introduced.
    """
    keys: dict[str, None] = {}
    for row in rows:
        keys.update(dict.fromkeys(row))
    return [{k: row.get(k) for k in keys} for row in rows]


_CHECKPOINT_README = """\
---
tags:
  - ocr-bench
  - leaderboard
configs:
  - config_name: comparisons
    data_files:
      - split: train
        path: comparisons/train-*.parquet
---

# OCR Bench Results (checkpoint in progress)

Mid-run comparisons checkpoint written by [ocr-bench](https://github.com/davanstrien/ocr-bench).
"""


def _parquet_bytes(rows: list[dict]) -> bytes:
    """Serialize row dicts into an in-memory Parquet file readable by ``datasets``."""
    buf = io.BytesIO()
    Dataset.from_list(rows).to_parquet(buf)
    return buf.getvalue()


def _list_repo_files_or_create(api: HfApi, repo_id: str) -> list[str]:
    """Return existing files in ``repo_id``, creating the dataset repo if missing."""
    try:
        return list(api.list_repo_files(repo_id, repo_type="dataset"))
    except RepositoryNotFoundError:
        api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
        return []


def _readme_has_comparisons_config(api: HfApi, repo_id: str) -> bool:
    """Return True if ``repo_id``'s README.md declares a ``comparisons`` config."""
    readme_path = api.hf_hub_download(repo_id, "README.md", repo_type="dataset")
    try:
        card = DatasetCard(Path(readme_path).read_text())
        configs = card.data.to_dict().get("configs") or []
    except Exception:
        return False
    return isinstance(configs, list) and any(
        isinstance(entry, dict) and entry.get("config_name") == "comparisons" for entry in configs
    )


def _config_operations(
    prefix: str,
    rows: list[dict],
    existing_files: list[str],
) -> list[CommitOperationAdd | CommitOperationDelete]:
    """Build atomic add/delete operations replacing a config's Parquet shard(s)."""
    target = f"{prefix}/train-00000-of-00001.parquet"
    ops: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationAdd(path_in_repo=target, path_or_fileobj=_parquet_bytes(rows))
    ]
    for path in sorted(existing_files):
        if path.startswith(f"{prefix}/") and path.endswith(".parquet") and path != target:
            ops.append(CommitOperationDelete(path_in_repo=path))
    return ops


def publish_checkpoint(
    repo_id: str,
    results: list[ComparisonResult],
    model_names: list[str],
    *,
    api: HfApi | None = None,
) -> None:
    """Push ONLY the comparisons config as a mid-run checkpoint in one commit.

    Append-only and cheap: unlike :func:`publish_results` this writes no
    leaderboard or metadata — those churn the repo and are written once at the
    final publish. On a fresh repo without a ``README.md``, writes a minimal
    config card so ``load_dataset(..., name="comparisons")`` works if the first
    run stops before final publish; existing cards are left untouched.

    ``results`` must be the *full* accumulated set (existing + new so far);
    passing the whole set each time replaces the ``comparisons/`` Parquet data
    atomically (removing any stale multi-shard files in the same commit).

    Reuses :func:`compute_elo` with bootstrapping disabled purely to build the
    canonicalised comparison rows the same way the final publish does — the
    returned ELO/CIs are discarded — so checkpointed and final comparison logs
    are identical.
    """
    board = compute_elo(results, model_names, n_bootstrap=0)
    if not board.comparison_log:
        return
    api = api or HfApi()
    existing_files = _list_repo_files_or_create(api, repo_id)
    operations = _config_operations("comparisons", board.comparison_log, existing_files)
    if "README.md" not in existing_files or not _readme_has_comparisons_config(api, repo_id):
        operations.append(
            CommitOperationAdd(
                path_in_repo="README.md",
                path_or_fileobj=_CHECKPOINT_README.encode(),
            )
        )
    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message=f"ocr-bench checkpoint: {len(board.comparison_log)} comparisons",
    )
    logger.info("published_checkpoint", repo=repo_id, n=len(board.comparison_log))


def publish_results(
    repo_id: str,
    board: Leaderboard,
    metadata: EvalMetadata,
    existing_metadata: list[dict] | None = None,
    license_id: str | None = None,
    preserved_comparisons: list[ComparisonResult] | None = None,
    *,
    api: HfApi | None = None,
) -> None:
    """Push evaluation results to Hub in a single atomic commit.

    Writes ``comparisons/``, ``data/`` (default leaderboard), ``metadata/``,
    and ``README.md`` together via :meth:`HfApi.create_commit` so a mid-publish
    failure can never leave configs out of sync, and removes any stale extra
    Parquet shards from earlier multi-shard pushes in the same commit.

    Configs:
      - (default): Leaderboard table — ``load_dataset("repo")`` returns this.
      - ``comparisons``: Full comparison history. The board log contains the
        current model grid; ``preserved_comparisons`` may carry rows for models
        intentionally excluded from this fit so a subset run cannot erase them.
      - ``metadata``: Append-only run log. New row is appended to
        ``existing_metadata``.
    """
    # Comparisons. Canonicalise preserved out-of-grid rows independently so
    # they remain durable without entering this board's ELO fit or annotations.
    comparison_rows = list(board.comparison_log)
    if preserved_comparisons:
        preserved_models = sorted(
            {
                model
                for result in preserved_comparisons
                for model in (result.model_a, result.model_b)
            }
        )
        preserved_board = compute_elo(preserved_comparisons, preserved_models, n_bootstrap=0)
        comparison_rows.extend(preserved_board.comparison_log)

    # Leaderboard — the default config.
    rows = build_leaderboard_rows(
        board,
        failed_models=metadata.failed_models,
        failed_outputs=metadata.failed_outputs,
    )

    # Metadata — append-only. Align all rows to the union of keys so a newer
    # row's columns (auto_tied, budget fields, failed_outputs) aren't dropped
    # when an older row written before those fields existed comes first.
    meta_row = build_metadata_row(metadata)
    all_meta = _align_metadata_rows((existing_metadata or []) + [meta_row])

    # README — auto-generated dataset card with leaderboard.
    readme = _build_readme(repo_id, rows, board, metadata, license_id=license_id)

    api = api or HfApi()
    existing_files = _list_repo_files_or_create(api, repo_id)

    operations: list[CommitOperationAdd | CommitOperationDelete] = []
    if comparison_rows:
        operations.extend(_config_operations("comparisons", comparison_rows, existing_files))
    if rows:
        operations.extend(_config_operations("data", rows, existing_files))
    operations.extend(_config_operations("metadata", all_meta, existing_files))
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme.encode()))

    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message="Publish ocr-bench evaluation results",
    )
    logger.info(
        "published_results",
        repo=repo_id,
        comparisons=len(comparison_rows),
        leaderboard=len(rows),
        metadata=len(all_meta),
    )


def _build_readme(
    repo_id: str,
    rows: list[dict],
    board: Leaderboard,
    metadata: EvalMetadata,
    license_id: str | None = None,
) -> str:
    """Build a dataset card README with the leaderboard table."""
    has_ci = bool(board.elo_ci)
    source_short = metadata.source_dataset.split("/")[-1]
    judges = list(metadata.judge_models)
    judge_str = ", ".join(j.split("/")[-1] for j in judges) if judges else "N/A"
    # Break the leaderboard's comparison log down by how each verdict was
    # reached: judged pairs vs identical-output auto-ties (agreement "auto").
    n_comparisons = len(board.comparison_log)
    n_auto = sum(1 for r in board.comparison_log if r.get("agreement") == "auto")
    n_judged = n_comparisons - n_auto
    if n_auto:
        comparisons_str = f"{n_judged} judged + {n_auto} auto-tied ({n_comparisons} total)"
    else:
        comparisons_str = str(n_comparisons)

    # Models that emitted error sentinels instead of transcriptions. These
    # outputs were excluded from judging, so a high count means the run failed
    # on this corpus — the card must not let it read as "ranked low" (issue #46).
    failed_outputs: dict[str, int] = {
        model: count for model, count in (metadata.failed_outputs or {}).items() if count
    }
    failed_models = set(metadata.failed_models or [])

    # The card license describes the published results DATA (which embeds
    # OCR text derived from the source dataset), not this tool — so there is
    # no correct default; it's declared per-run via --license or set on the
    # Hub repo by the publisher.
    lines = ["---"]
    if license_id:
        lines.append(f"license: {license_id}")
    lines += [
        "tags:",
        "  - ocr-bench",
        "  - leaderboard",
        "source_datasets:",
        f"  - {metadata.source_dataset}",
        "configs:",
        "  - config_name: default",
        "    data_files:",
        "      - split: train",
        "        path: data/train-*.parquet",
        "  - config_name: comparisons",
        "    data_files:",
        "      - split: train",
        "        path: comparisons/train-*.parquet",
        "  - config_name: metadata",
        "    data_files:",
        "      - split: train",
        "        path: metadata/train-*.parquet",
        "---",
        "",
        f"# OCR Bench Results: {source_short}",
        "",
        "VLM-as-judge pairwise evaluation of OCR models. "
        "Rankings depend on document type — there is no single best OCR model.",
        "",
        "## Leaderboard",
        "",
    ]

    # Table header
    if has_ci:
        lines.append("| Rank | Model | Params | ELO | 95% CI | Wins | Losses | Ties | Win% |")
        lines.append("|------|-------|--------|-----|--------|------|--------|------|------|")
    else:
        lines.append("| Rank | Model | Params | ELO | Wins | Losses | Ties | Win% |")
        lines.append("|------|-------|--------|-----|------|--------|------|------|")

    rank = 0
    for row in rows:
        # Escape pipes so arbitrary model names can't break the table
        model_name = row["model"]
        model = str(model_name).replace("|", "\\|")
        status = "failed" if model_name in failed_models else row.get("status", "ranked")
        if model_name in failed_outputs:
            model = f"{model} ⚠"
        params = row.get("params", "")

        if status == "failed":
            if has_ci:
                lines.append(f"| — | {model} | {params} | **FAILED** | — | — | — | — | — |")
            else:
                lines.append(f"| — | {model} | {params} | **FAILED** | — | — | — | — |")
            continue

        rank += 1
        elo = row["elo"]
        if has_ci and row.get("elo_low") is not None:
            ci = f"{row['elo_low']}\u2013{row['elo_high']}"
            lines.append(
                f"| {rank} | {model} | {params} | {elo} | {ci} "
                f"| {row['wins']} | {row['losses']} | {row['ties']} "
                f"| {row['win_pct']}% |"
            )
        elif has_ci:
            lines.append(
                f"| {rank} | {model} | {params} | {elo} | — "
                f"| {row['wins']} | {row['losses']} | {row['ties']} "
                f"| {row['win_pct']}% |"
            )
        else:
            lines.append(
                f"| {rank} | {model} | {params} | {elo} "
                f"| {row['wins']} | {row['losses']} | {row['ties']} "
                f"| {row['win_pct']}% |"
            )

    if failed_outputs:
        lines += [
            "",
            "## ⚠ Failed outputs",
            "",
            "The models below emitted error sentinels (e.g. `[OCR ERROR]`, "
            "`[OCR FAILED]`) instead of transcriptions on some pages of the judged "
            "sample — usually a "
            "crashed or misconfigured run, **not** poor OCR quality. Those outputs "
            "were **excluded from judging**, so a high count means the model did "
            "not produce comparable output on this corpus. Do not read a flagged "
            "model's rank as a quality signal.",
            "",
            "| Model | Excluded outputs |",
            "|-------|------------------|",
        ]
        for model, count in sorted(failed_outputs.items(), key=lambda kv: -kv[1]):
            safe_model = str(model).replace("|", "\\|")
            lines.append(f"| {safe_model} | {count} |")

    coverage = metadata.model_coverage
    if coverage:
        sampled = max(entry.get("sampled_pages", 0) for entry in coverage.values())
        short_pages = (
            f"all outputs on it are shorter than {metadata.min_chars} characters, or when "
            if metadata.min_chars > 0
            else ""
        )
        lines += [
            "",
            "## Coverage",
            "",
            f"The judged sample has {sampled} pages. Each model is ranked on the pages "
            "where it took part in at least one judged or auto-tied comparison. A page "
            "is left out for a model when its output is an error sentinel. A page is "
            f"left out for every model when {short_pages}adaptive stopping or the "
            "comparison budget ended the run first.",
            "",
            "| Model | Ranked on | Error sentinels |",
            "|-------|-----------|-----------------|",
        ]
        listed = [row["model"] for row in rows if row["model"] in coverage]
        listed += sorted(model for model in coverage if model not in listed)
        for model in listed:
            entry = coverage[model]
            safe_model = str(model).replace("|", "\\|")
            lines.append(
                f"| {safe_model} | {entry.get('ranked_pages', 0)} of "
                f"{entry.get('sampled_pages', 0)} pages | {entry.get('sentinel_pages', 0)} |"
            )

    lines += [
        "",
        "## Details",
        "",
        f"- **Source dataset**: [`{metadata.source_dataset}`]"
        f"(https://huggingface.co/datasets/{metadata.source_dataset})",
        f"- **Source split**: `{metadata.source_split}`",
        f"- **Judge**: {judge_str}",
        *(
            [
                "- **Presentation order**: both A/B orders (half-weighted)"
                if metadata.both_orders
                else "- **Presentation order**: single seeded order"
            ]
            if metadata.both_orders is not None
            else []
        ),
        *(
            [
                "- **Order-bias diagnostics**: "
                + "; ".join(
                    [
                        (
                            f"{metadata.both_order_pairs} both-order judge-pair evaluations"
                            if len(metadata.judge_models) > 1
                            else f"{metadata.both_order_pairs} both-order pairs"
                        ),
                        *(
                            [f"consistency {metadata.order_consistency:.1%}"]
                            if metadata.order_consistency is not None
                            else []
                        ),
                        *(
                            [f"hard flip rate {metadata.hard_flip_rate:.1%}"]
                            if metadata.hard_flip_rate is not None
                            else []
                        ),
                        *(
                            [f"first-shown win rate {metadata.first_shown_win_rate:.1%}"]
                            if metadata.first_shown_win_rate is not None
                            else []
                        ),
                    ]
                )
            ]
            if metadata.both_order_pairs > 0
            else (
                [f"- **First-shown win rate**: {metadata.first_shown_win_rate:.1%}"]
                if metadata.first_shown_win_rate is not None
                else []
            )
        ),
        *(
            [f"- **Judge reasoning effort**: `{metadata.reasoning_effort}`"]
            if metadata.reasoning_effort is not None
            else []
        ),
        f"- **Judge criteria**: {metadata.criteria}",
        f"- **Judge prompt hash**: `{metadata.prompt_hash or 'unrecorded'}`",
        f"- **Judge text mode**: {metadata.judge_text_mode}",
        f"- **OCR text cap**: {metadata.max_ocr_text_len} characters per output",
        f"- **Judge image cap**: {metadata.judge_image_dim}px on the longer side",
        f"- **Comparisons**: {comparisons_str}",
        "- **Method**: Regularized Bradley-Terry with page-level bootstrap 95% CIs",
        "",
        "## Configs",
        "",
        f'- `load_dataset("{repo_id}")` — leaderboard table',
        f'- `load_dataset("{repo_id}", name="comparisons")` — full pairwise comparison log',
        f'- `load_dataset("{repo_id}", name="metadata")` — evaluation run history',
        "",
        "*Generated by [ocr-bench](https://github.com/davanstrien/ocr-bench)*",
    ]

    return "\n".join(lines) + "\n"
