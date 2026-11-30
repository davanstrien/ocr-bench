"""Dataset loading — flat, config-per-model, PR-based. OCR column discovery."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import structlog
from datasets import Dataset, Image, Value, get_dataset_config_names, load_dataset
from datasets.data_files import EmptyDatasetError
from datasets.exceptions import DataFilesNotFoundError, DatasetNotFoundError
from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

logger = structlog.get_logger()


class DatasetError(Exception):
    """Raised when dataset loading or column discovery fails."""


def _hash_value(hasher: Any, value: Any) -> None:
    """Add one typed value to a hashlib-compatible digest deterministically."""
    update = hasher.update
    if isinstance(value, bytes):
        payload = b"bytes:" + value
    elif hasattr(value, "tobytes") and hasattr(value, "size"):
        # PIL images: include geometry/mode as well as pixels.
        payload = (
            f"image:{getattr(value, 'mode', '')}:{getattr(value, 'size', '')}:".encode()
            + value.tobytes()
        )
    else:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            default=repr,
        ).encode()
    update(len(payload).to_bytes(8, "big"))
    update(payload)


def _stored_image_bytes(image: dict[str, Any], column: str) -> bytes:
    """Return an undecoded image's content, reading the file for path-only images."""
    if image.get("bytes"):
        return image["bytes"]
    path = image.get("path")
    if not path or not os.path.isfile(path):
        raise DatasetError(
            f"Cannot fingerprint evaluated pages: column '{column}' has an image "
            f"with no stored bytes or readable file (path: {path!r})"
        )
    with open(path, "rb") as image_file:
        return image_file.read()


def _image_column(column_names: list[str], features: Mapping[str, Any] | None) -> str | None:
    """Return the preferred image column name, preferring actual ``datasets.Image`` features."""
    if features:
        image_columns = [col for col in column_names if isinstance(features.get(col), Image)]
    else:
        image_columns = [col for col in column_names if col == "image" or "image" in col.lower()]
    if not image_columns:
        return None
    return "image" if "image" in image_columns else image_columns[0]


def fingerprint_identity_columns(
    column_names: list[str],
    features: Mapping[str, Any] | None = None,
) -> list[str]:
    """The columns that identify a page in :func:`evaluation_input_fingerprints`.

    Stable passthrough ids when present, plus one image column. When ``features``
    is provided, only actual ``datasets.Image`` columns are considered so metadata
    columns like ``image_width`` or ``image_url`` are not hashed instead of page
    images. IDs detect reordering; image content also catches a page replaced in
    place with the same id.
    """
    identity_columns = [key for key in ALIGNMENT_KEYS if key in column_names]
    image_col = _image_column(column_names, features)
    if image_col is not None:
        identity_columns.append(image_col)
    return identity_columns


def evaluation_input_fingerprints(
    dataset: Dataset,
    ocr_columns: dict[str, str],
    indices: list[int],
) -> tuple[str, dict[str, str]]:
    """Fingerprint evaluated pages and each OCR column over the sampled rows.

    The page fingerprint includes stable passthrough identity columns when
    present and stored image bytes when available. OCR columns are fingerprinted
    independently so adding a new model does not invalidate safe comparisons
    between unchanged existing models.
    """
    identity_columns = fingerprint_identity_columns(dataset.column_names, dataset.features)
    if not identity_columns:
        raise DatasetError(
            "Cannot fingerprint evaluated pages: no stable identity or image column found"
        )

    selected = dataset.select(indices)
    # Hash stored image bytes, because decoded pixels can change with decoder versions.
    identity_rows = selected.select_columns(identity_columns)
    for column in identity_columns:
        if isinstance(identity_rows.features.get(column), Image):
            identity_rows = identity_rows.cast_column(column, Image(decode=False))
    page_digest = hashlib.sha256()
    for local_idx, source_idx in enumerate(indices):
        row = identity_rows[local_idx]
        _hash_value(page_digest, source_idx)
        for column in identity_columns:
            _hash_value(page_digest, column)
            value = row[column]
            if isinstance(identity_rows.features.get(column), Image) and isinstance(value, dict):
                value = _stored_image_bytes(value, column)
            _hash_value(page_digest, value)

    column_fingerprints: dict[str, str] = {}
    for column in ocr_columns:
        digest = hashlib.sha256()
        values = selected[column]
        for source_idx, value in zip(indices, values, strict=True):
            _hash_value(digest, source_idx)
            _hash_value(digest, value)
        column_fingerprints[column] = digest.hexdigest()

    return page_digest.hexdigest(), column_fingerprints


# ---------------------------------------------------------------------------
# Cross-config row alignment (issue #5)
# ---------------------------------------------------------------------------
#
# ``load_config_dataset`` merges one config per model by *positional* index —
# row i of config A is assumed to be the same source page as row i of config B.
# That holds only when every run used the same source dataset, ``--seed`` and
# ``--max-samples``. These passthrough columns, carried unchanged through the
# OCR scripts, let us *verify* the assumption instead of trusting it: if two
# configs disagree on a shared key, their rows are not aligned and merging them
# would score model A's page against model B's transcription of a different page.
ALIGNMENT_KEYS: tuple[str, ...] = ("b_number", "page_index", "source_row", "id")

AlignmentStatus = Literal["ok", "misaligned", "partial", "unverified", "n/a"]


@dataclass
class AlignmentResult:
    """Outcome of checking row alignment across configs.

    ``status``:
      - ``ok``: every non-reference config matched the reference on shared
        passthrough columns or on stored image bytes.
      - ``misaligned``: a shared column disagrees — ``config``/``column``/
        ``index`` locate the first mismatch against ``reference_config``.
      - ``partial``: some configs were verified against the reference but others
        had no identifying passthrough keys or comparable images, so their alignment
        is unchecked. The unchecked configs are listed in ``unverified_configs``. A single passing
        config must NOT let the whole set read as verified.
      - ``unverified``: no config could be checked against the reference with
        passthrough keys or images, so alignment is positional-only.
      - ``n/a``: fewer than two configs (nothing to compare).
    """

    status: AlignmentStatus
    reference_config: str | None = None
    config: str | None = None
    column: str | None = None
    index: int | None = None
    shared_keys: list[str] = field(default_factory=list)
    verified_configs: list[str] = field(default_factory=list)
    unverified_configs: list[str] = field(default_factory=list)

    def config_status(self, config_name: str) -> str:
        """Per-config alignment status, for the audit's per-config display."""
        if config_name == self.reference_config:
            return "reference"
        if self.status == "misaligned" and config_name == self.config:
            return "misaligned"
        if config_name in self.unverified_configs:
            return "unverified"
        if config_name in self.verified_configs:
            return "ok"
        return "n/a"

    def describe(self) -> str:
        """One-line human summary for CLI/report output."""
        if self.status == "ok":
            return f"ok (matched on {', '.join(self.shared_keys)})"
        if self.status == "partial":
            return (
                f"PARTIAL — verified {', '.join(self.verified_configs)} on "
                f"{', '.join(self.shared_keys)}; unverified (no identifying keys or images): "
                f"{', '.join(self.unverified_configs)}"
            )
        if self.status == "misaligned":
            return (
                f"MISALIGNED — '{self.config}' vs '{self.reference_config}' "
                f"at row {self.index} (column '{self.column}')"
            )
        if self.status == "unverified":
            return "unverified (no identifying shared passthrough keys — positional only)"
        return "n/a (single config)"


def shared_alignment_keys(ds_a: Dataset, ds_b: Dataset) -> list[str]:
    """Passthrough columns present in *both* datasets, in canonical order."""
    return [k for k in ALIGNMENT_KEYS if k in ds_a.column_names and k in ds_b.column_names]


def _alignment_values_equal(a: object, b: object) -> bool:
    """Equality for passthrough values, treating two NaNs as the same missing value."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _first_value_mismatch(ref: list, cur: list) -> int | None:
    """First index where two column value lists differ, or None if identical.

    A length difference counts as a mismatch at the first excess index.
    """
    n = min(len(ref), len(cur))
    for i in range(n):
        if not _alignment_values_equal(ref[i], cur[i]):
            return i
    if len(ref) != len(cur):
        return n
    return None


def _alignment_value_missing(value: object) -> bool:
    """Whether a passthrough value cannot contribute to row identity."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


_MISSING = object()


def _alignment_value_key(value: object) -> object:
    """Convert a possibly nested Arrow value into a hashable identity key."""
    if _alignment_value_missing(value):
        return _MISSING
    try:
        hash(value)
    except TypeError:
        return json.dumps(value, sort_keys=True, default=str)
    return value


def alignment_keys_identify_rows(ds: Dataset, keys: list[str]) -> bool:
    """True when the shared key tuple uniquely identifies every dataset row.

    Equal constant/null columns cannot prove positional alignment: swapping two
    pages leaves those columns unchanged. Verification therefore requires every
    row to have at least one non-missing key value and the combined key tuple to
    be unique across the config.
    """
    if not keys:
        return False
    columns = [ds[key] for key in keys]
    identities: list[tuple[object, ...]] = []
    for values in zip(*columns, strict=True):
        if all(_alignment_value_missing(value) for value in values):
            return False
        identities.append(tuple(_alignment_value_key(value) for value in values))
    return bool(identities) and len(identities) == len(set(identities))


def find_alignment_mismatch(
    ref_ds: Dataset, cur_ds: Dataset, keys: list[str]
) -> tuple[str, int] | None:
    """Return (column, row_index) of the first alignment mismatch, or None.

    Compares ``cur_ds`` against ``ref_ds`` on each shared passthrough ``key``
    using column access (no image decode).
    """
    for key in keys:
        idx = _first_value_mismatch(ref_ds[key], cur_ds[key])
        if idx is not None:
            return key, idx
    return None


# ---------------------------------------------------------------------------
# OCR column discovery
# ---------------------------------------------------------------------------


_OCR_METADATA_COLUMNS = frozenset(
    {
        "ocr_model",
        "ocr_time",
        "ocr_status",
        "ocr_error",
        "ocr_latency",
        "ocr_config",
    }
)


def _entry_model_id(entry: dict[str, Any], default: str) -> str:
    """Extract a non-empty string model label from an ``inference_info`` entry."""
    for key in ("model_id", "model_name"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default


def _is_heuristic_ocr_column(ds: Dataset, col: str) -> bool:
    """Whether ``col`` is a plausible OCR text column for heuristic discovery."""
    if col.lower() in _OCR_METADATA_COLUMNS:
        return False
    features = getattr(ds, "features", None)
    if features and col in features:
        feat = features[col]
        if not (isinstance(feat, Value) and feat.dtype in ("string", "large_string")):
            return False
    return True


def discover_ocr_columns(dataset: Dataset) -> dict[str, str]:
    """Discover OCR output columns and their model names from a dataset.

    Strategy:
      1. Parse ``inference_info`` JSON from the first row (list or single entry).
      2. Fallback: heuristic column-name matching (``markdown``, ``ocr``, ``text``),
         skipping non-string columns and common OCR metadata columns.
      3. Disambiguate duplicate model names by appending the column name.

    Returns:
        Mapping of ``column_name → model_name``.

    Raises:
        DatasetError: If no OCR columns can be found.
    """
    columns: dict[str, str] = {}

    if "inference_info" in dataset.column_names and len(dataset) > 0:
        try:
            info_raw = dataset["inference_info"][0]  # column access avoids image decode
            if info_raw:
                info = json.loads(info_raw)
                entries = info if isinstance(info, list) else [info]
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    col = entry.get("column_name")
                    if isinstance(col, str) and col and col in dataset.column_names:
                        columns[col] = _entry_model_id(entry, "unknown")
        except (json.JSONDecodeError, TypeError, KeyError, IndexError) as exc:
            logger.warning("could_not_parse_inference_info", error=str(exc))

    # Fallback: heuristic
    if not columns:
        for col in dataset.column_names:
            if not _is_heuristic_ocr_column(dataset, col):
                continue
            lower = col.lower()
            if "markdown" in lower or "ocr" in lower or col == "text":
                columns[col] = col

    if not columns:
        raise DatasetError(f"No OCR columns found. Available columns: {dataset.column_names}")

    # Disambiguate duplicates
    model_counts: dict[str, int] = {}
    for model in columns.values():
        model_counts[model] = model_counts.get(model, 0) + 1

    disambiguated: dict[str, str] = {}
    for col, model in columns.items():
        if model_counts[model] > 1:
            short = model.split("/")[-1] if "/" in model else model
            disambiguated[col] = f"{short} ({col})"
        else:
            disambiguated[col] = model

    return disambiguated


# ---------------------------------------------------------------------------
# PR-based config discovery
# ---------------------------------------------------------------------------


def require_dataset_repo(repo_id: str, api: HfApi | None = None) -> None:
    """Raise :class:`DatasetError` if the dataset repo does not exist on the Hub.

    Call this before config discovery. Otherwise the first request that fails
    for a missing repo is the PR listing, and its error names the discussions
    endpoint, not the repo. The Hub gives the same answer for a private repo
    that this token cannot read, so the message says so. A gated repo exists,
    so its error is not changed here.
    """
    api = api or HfApi()
    try:
        api.repo_info(repo_id, repo_type="dataset")
    except GatedRepoError:
        raise
    except RepositoryNotFoundError as exc:
        raise DatasetError(
            f"Dataset repo '{repo_id}' was not found on the Hub (repo type: dataset). "
            "Check the repo id. If the repo is private, log in with `hf auth login` "
            "or set HF_TOKEN, using an account that can read it."
        ) from exc


def _last_change(api: HfApi, repo_id: str, path: str, revision: str) -> datetime | None:
    """Date of the last commit that changed ``path`` at ``revision``.

    Returns None when the path does not exist at that revision or the date
    cannot be read.
    """
    try:
        infos = api.get_paths_info(
            repo_id, [path], revision=revision, repo_type="dataset", expand=True
        )
    except Exception as exc:
        logger.warning("last_change_unavailable", path=path, revision=revision, error=str(exc))
        return None
    for info in infos:
        last_commit = getattr(info, "last_commit", None)
        if last_commit is not None and last_commit.date is not None:
            return last_commit.date
    return None


def _main_is_newer(api: HfApi, repo_id: str, config: str, pr_num: int) -> bool:
    """True when main changed ``config``'s data folder after the PR did.

    Model outputs are pushed one config per folder (``<config>/train-*``), so
    the folder's last commit dates the last change on each branch. A merge
    takes the merge time, so this compares when each branch last changed,
    not when each run was made. If either date is missing, the PR is kept.
    """
    main_date = _last_change(api, repo_id, config, "main")
    if main_date is None:
        return False
    pr_date = _last_change(api, repo_id, config, f"refs/pr/{pr_num}")
    if pr_date is None:
        return False
    return main_date > pr_date


def discover_pr_configs(
    repo_id: str,
    merge: bool = False,
    api: HfApi | None = None,
    only: list[str] | None = None,
    duplicates: dict[str, list[int]] | None = None,
    main_configs: Collection[str] = (),
    superseded: dict[str, list[int]] | None = None,
    allowed_authors: Collection[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Discover dataset configs from open PRs on a Hub dataset repo.

    PR titles must end with ``[config_name]`` to be detected. When several open
    PRs carry the same config (for example a re-run of a failed model), the
    newest PR (highest number) is used and the others are reported.

    Only PRs from trusted authors are considered: when ``allowed_authors`` is
    given, only authors in that set are accepted; otherwise the repo owner, the
    authenticated user (via ``api.whoami()``), and members of the repo's
    organization (when applicable) are trusted, and PRs from other authors are
    skipped with a warning.

    A config in ``main_configs`` is also on main. If main changed that
    config's data after its newest open PR did (for example, a later re-run was
    merged and the failed PR was left open), the config is not taken from a PR
    and is not merged: it is left out of the result, so callers load it from
    main.

    Args:
        repo_id: HF dataset repo id.
        merge: If True, merge each selected PR before loading.
        api: Optional pre-configured HfApi instance.
        only: If given, keep only these config names, before any merge.
        duplicates: If given, filled with {config: [ignored older PR numbers]}
            so callers can tell the user which PRs were passed over.
        main_configs: Configs declared on main, to check against their PRs.
        superseded: If given, filled with {config: [open PR numbers]} for each
            config that changed on main after its newest open PR. Such a
            config has no ``duplicates`` entry.
        allowed_authors: Optional explicit set of trusted Hub usernames. When
            omitted, trusts the repo owner, the authenticated user, and
            organization members (when the repo belongs to an org).

    Returns:
        Tuple of (config_names, {config_name: pr_revision}), one entry per
        config, in the order the PRs were listed.
    """
    if api is None:
        api = HfApi()

    explicit_allowed = set(allowed_authors) if allowed_authors is not None else None
    owner = repo_id.split("/", 1)[0] if "/" in repo_id else ""
    resolved_extra_authors: set[str] | None = None

    def _is_trusted_author(author: object) -> bool:
        if not isinstance(author, str) or not author:
            return False
        if explicit_allowed is not None:
            return author in explicit_allowed
        if owner and author == owner:
            return True
        nonlocal resolved_extra_authors
        if resolved_extra_authors is None:
            extra: set[str] = set()
            try:
                who = api.whoami()
                if isinstance(who, dict):
                    name = who.get("name")
                    if isinstance(name, str) and name:
                        extra.add(name)
            except Exception as exc:
                logger.warning("pr_author_whoami_failed", repo_id=repo_id, error=str(exc))
            if owner:
                try:
                    for member in api.list_organization_members(owner):
                        username = getattr(member, "username", None)
                        if isinstance(username, str) and username:
                            extra.add(username)
                except Exception as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    if status == 404:
                        logger.debug("pr_author_owner_not_org", repo_id=repo_id, owner=owner)
                    else:
                        logger.warning(
                            "pr_author_org_members_failed",
                            repo_id=repo_id,
                            owner=owner,
                            error=str(exc),
                        )
            resolved_extra_authors = extra
        return author in resolved_extra_authors

    wanted = set(only) if only is not None else None
    newest: dict[str, int] = {}  # config -> highest open PR number
    older_prs: dict[str, list[int]] = {}  # config -> other open PR numbers
    order: list[str] = []

    for disc in api.get_repo_discussions(repo_id, repo_type="dataset"):
        if not disc.is_pull_request or disc.status != "open":
            continue
        title = disc.title
        if not ("[" in title and title.endswith("]")):
            continue
        config = title[title.rindex("[") + 1 : -1].strip()
        if not config or (wanted is not None and config not in wanted):
            continue
        author = getattr(disc, "author", None)
        if not _is_trusted_author(author):
            logger.warning(
                "untrusted_pr_author",
                repo_id=repo_id,
                pr=disc.num,
                author=author,
                config=config,
            )
            continue
        if config not in newest:
            order.append(config)
            newest[config] = disc.num
        else:
            older, newer = sorted((newest[config], disc.num))
            logger.warning("duplicate_pr_config", config=config, using_pr=newer, ignoring_pr=older)
            newest[config] = newer
            older_prs.setdefault(config, []).append(older)

    on_main = set(main_configs)
    stale = [c for c in order if c in on_main and _main_is_newer(api, repo_id, c, newest[c])]
    for config in stale:
        pr_numbers = sorted([newest[config], *older_prs.pop(config, [])])
        logger.warning("main_newer_than_pr", config=config, ignoring_prs=pr_numbers)
        if superseded is not None:
            superseded[config] = pr_numbers
    order = [c for c in order if c not in stale]
    if duplicates is not None:
        for config, numbers in older_prs.items():
            duplicates.setdefault(config, []).extend(numbers)

    revisions: dict[str, str] = {}
    for config in order:
        if merge:
            api.merge_pull_request(repo_id, newest[config], repo_type="dataset")
            logger.info("merged_pr", pr=newest[config], config=config)
        else:
            revisions[config] = f"refs/pr/{newest[config]}"

    return order, revisions


def discover_configs(repo_id: str) -> list[str]:
    """List non-default configs from the main branch of a Hub dataset.

    Returns:
        Config names excluding "default", or empty list if no configs exist on main.
    """
    try:
        configs = get_dataset_config_names(repo_id)
    except GatedRepoError:
        raise
    except (
        RepositoryNotFoundError,
        DataFilesNotFoundError,
        DatasetNotFoundError,
        EmptyDatasetError,
        ValueError,
    ) as exc:
        logger.info("no_configs_on_main", repo=repo_id, reason=str(exc))
        return []
    return [c for c in configs if c != "default"]


# ---------------------------------------------------------------------------
# Config-per-model loading
# ---------------------------------------------------------------------------


@dataclass
class LoadedConfig:
    """A single loaded config, ready for merging or auditing."""

    config: str
    model_id: str
    ds: Dataset
    text_col: str | None


def _load_configs(
    repo_id: str,
    config_names: list[str],
    split: str,
    pr_revisions: dict[str, str],
) -> list[LoadedConfig]:
    """Load each config separately (column access only — no image decode).

    Shared by the merge path (``load_config_dataset``) and the read-only audit,
    so both see identical text-column and model-id resolution.
    """
    loaded: list[LoadedConfig] = []
    for config in config_names:
        revision = pr_revisions.get(config)
        kwargs: dict = {"path": repo_id, "name": config, "split": split}
        if revision:
            kwargs["revision"] = revision
        ds = load_dataset(**kwargs)
        model_id, text_col = _resolve_config_output(ds, config)
        loaded.append(
            LoadedConfig(
                config=config,
                model_id=model_id,
                ds=ds,
                text_col=text_col,
            )
        )
    return loaded


def _image_fingerprints(ds: Dataset) -> list[str] | None:
    """Hash each row's stored image bytes from its ``Image`` column, or None if unavailable."""
    if not ds.features:
        return None
    col = _image_column(ds.column_names, ds.features)
    if col is None:
        return None
    undecoded = ds.select_columns([col]).cast_column(col, Image(decode=False))
    fingerprints: list[str] = []
    for row in undecoded:
        image_bytes = (row[col] or {}).get("bytes")
        if not image_bytes:
            return None
        fingerprints.append(hashlib.sha256(image_bytes).hexdigest())
    return fingerprints


def _find_image_mismatch(reference: list[str] | None, other: Dataset) -> int | None | str:
    """Compare page order using stored image bytes.

    Returns the first differing row when both configs hold the same images in a
    different order, ``None`` when the order matches and every row has a unique
    image hash, and ``"unverified"`` when the check cannot decide (missing bytes,
    empty dataset, duplicate image hashes, or re-encoded image sets).
    """
    fingerprints = _image_fingerprints(other)
    if not reference or not fingerprints or len(reference) != len(fingerprints):
        return "unverified"
    if reference == fingerprints:
        if len(set(reference)) != len(reference):
            return "unverified"
        return None
    if sorted(reference) != sorted(fingerprints):
        return "unverified"
    return next(i for i, (a, b) in enumerate(zip(reference, fingerprints, strict=True)) if a != b)


def check_config_alignment(loaded: list[LoadedConfig]) -> AlignmentResult:
    """Verify row-for-row alignment across configs.

    Shared passthrough keys are checked first. Configs they cannot verify fall
    back to comparing stored image bytes.

    The first config is the reference. Returns an :class:`AlignmentResult`; this
    function never raises, so it is reusable by the read-only audit. Callers that
    must fail hard (the merge path) inspect ``status``.
    """
    if len(loaded) < 2:
        ref_config = loaded[0].config if loaded else None
        return AlignmentResult(status="n/a", reference_config=ref_config)

    ref = loaded[0]
    used: set[str] = set()
    verified: list[str] = []
    unverified: list[str] = []
    verified_by_image = False
    reference_image_col = _image_column(ref.ds.column_names, ref.ds.features) or "image"
    reference_images: list[str] | None = None
    reference_images_loaded = False

    def check_images(lc: LoadedConfig) -> int | None | str:
        nonlocal reference_images, reference_images_loaded
        if not reference_images_loaded:
            reference_images = _image_fingerprints(ref.ds)
            reference_images_loaded = True
        return _find_image_mismatch(reference_images, lc.ds)

    for lc in loaded[1:]:
        keys = shared_alignment_keys(ref.ds, lc.ds)
        if not keys:
            # No shared passthrough column with the reference — this config's
            # alignment can't be checked. It must NOT be silently folded into an
            # overall "ok" just because a sibling config passed.
            pass
        elif (hit := find_alignment_mismatch(ref.ds, lc.ds, keys)) is not None:
            column, index = hit
            return AlignmentResult(
                status="misaligned",
                reference_config=ref.config,
                config=lc.config,
                column=column,
                index=index,
                shared_keys=keys,
                verified_configs=verified,
                unverified_configs=unverified,
            )
        elif alignment_keys_identify_rows(ref.ds, keys) and alignment_keys_identify_rows(
            lc.ds, keys
        ):
            used.update(keys)
            verified.append(lc.config)
            continue
        # Matching constant/null/repeated values do not identify rows, so a
        # permutation can pass equality while pairing different pages. Fall back
        # to the images themselves.
        image_result = check_images(lc)
        if image_result is None:
            verified_by_image = True
            verified.append(lc.config)
        elif image_result == "unverified":
            unverified.append(lc.config)
        else:
            return AlignmentResult(
                status="misaligned",
                reference_config=ref.config,
                config=lc.config,
                column=reference_image_col,
                index=int(image_result),
                shared_keys=[reference_image_col],
                verified_configs=verified,
                unverified_configs=unverified,
            )

    ordered = [k for k in ALIGNMENT_KEYS if k in used]
    if verified_by_image:
        ordered.append(reference_image_col)
    if not verified:
        # Nothing could be checked against the reference at all.
        return AlignmentResult(
            status="unverified", reference_config=ref.config, unverified_configs=unverified
        )
    if unverified:
        # Some verified, some not — an honest "partial", never a blanket "ok".
        return AlignmentResult(
            status="partial",
            reference_config=ref.config,
            shared_keys=ordered,
            verified_configs=verified,
            unverified_configs=unverified,
        )
    return AlignmentResult(
        status="ok",
        reference_config=ref.config,
        shared_keys=ordered,
        verified_configs=verified,
    )


def load_config_dataset(
    repo_id: str,
    config_names: list[str],
    split: str = "train",
    pr_revisions: dict[str, str] | None = None,
    *,
    source_output_columns: dict[str, str] | None = None,
) -> tuple[Dataset, dict[str, str]]:
    """Load multiple configs from a Hub dataset and merge into one.

    Each config becomes a column whose name is the config name and whose value
    is the OCR text selected together with its model identity from inference
    metadata, falling back to column heuristics for legacy configs.

    Before merging, row alignment is verified across configs on shared
    passthrough columns (see :data:`ALIGNMENT_KEYS`). A mismatch raises
    :class:`DatasetError`; when no passthrough columns are shared, a warning
    notes that alignment is positional-only.

    Args:
        repo_id: HF dataset repo id.
        config_names: List of config names to load.
        split: Dataset split to load.
        pr_revisions: Optional mapping of config_name → revision for PR-based loading.
        source_output_columns: Optional output mapping populated with each loaded
            config's original OCR column name, before renaming it for the merge.

    Returns:
        Tuple of (unified Dataset, {column_name: model_id}).
    """
    if not config_names:
        raise DatasetError("No config names provided")

    deduped_configs = list(dict.fromkeys(config_names))
    if len(deduped_configs) < len(config_names):
        logger.warning(
            "duplicate_config_names_ignored",
            repo_id=repo_id,
            requested=config_names,
            loaded=deduped_configs,
        )

    pr_revisions = pr_revisions or {}
    loaded = _load_configs(repo_id, deduped_configs, split, pr_revisions)

    usable: list[LoadedConfig] = []
    for lc in loaded:
        if lc.text_col is None:
            logger.warning("no_text_column_in_config", config=lc.config)
            continue
        usable.append(lc)

    if not usable:
        raise DatasetError("No configs loaded successfully")

    for lc in usable:
        if len(lc.ds) == 0:
            raise DatasetError(
                f"Dataset {repo_id} (config '{lc.config}', split '{split}') has no rows, "
                "so it has no OCR outputs."
            )

    # Every config must cover the same rows. A row-count mismatch is the silent-
    # corruption path issue #5 warns about: the positional merge would pair one
    # model's row i against another model's row i even though they are different
    # pages. Fail loudly instead of truncating the longer config.
    ref_n = len(usable[0].ds)
    for lc in usable[1:]:
        if len(lc.ds) != ref_n:
            raise DatasetError(
                f"Row-count mismatch in {repo_id}: config '{lc.config}' has "
                f"{len(lc.ds)} rows but reference config '{usable[0].config}' has "
                f"{ref_n}. Configs merge by position, so differing lengths misalign "
                f"the pages — re-run the OCR jobs at matching --max-samples (and the "
                f"same source split) so every config covers the same rows."
            )

    # Verify alignment BEFORE merging — a misalignment means we'd score one
    # model's page against another model's transcription of a different page.
    alignment = check_config_alignment(usable)
    if alignment.status == "misaligned":
        raise DatasetError(
            f"Row alignment mismatch in {repo_id}: config '{alignment.config}' "
            f"disagrees with reference config '{alignment.reference_config}' at row "
            f"{alignment.index} (passthrough column '{alignment.column}'). The configs "
            f"were not produced from the same source rows in the same order — re-run "
            f"the OCR jobs with matching --seed/--max-samples, or re-derive the configs."
        )
    if alignment.status in ("unverified", "partial"):
        # Not fatal — positional merge still proceeds — but the caller should
        # know which configs could not be alignment-checked.
        logger.warning(
            "alignment_unverified",
            repo_id=repo_id,
            status=alignment.status,
            reference=alignment.reference_config,
            unverified_configs=alignment.unverified_configs,
            note="these configs share no identifying passthrough keys with the reference; "
            "their positional alignment is unverified",
        )

    unified: Dataset | None = None
    ocr_columns: dict[str, str] = {}

    for lc in usable:
        config, text_col = lc.config, lc.text_col
        if text_col is None:  # filtered into `usable` above; narrows the type
            continue
        ocr_columns[config] = lc.model_id
        if source_output_columns is not None:
            source_output_columns[config] = text_col

        # Build unified dataset using Arrow-level ops (no per-row image decode).
        # Row counts are already verified equal above, so no truncation is needed.
        text_values = lc.ds[text_col]  # column access — no image decoding
        if unified is None:
            # First config: keep all columns except text_col, add text as config name
            drop = [text_col] if text_col != config else []
            unified = lc.ds.remove_columns(drop) if drop else lc.ds
            if config != text_col:
                if config in unified.column_names:
                    raise DatasetError(
                        f"Config name '{config}' collides with an existing column in {repo_id}."
                    )
                unified = unified.add_column(config, text_values)
        else:
            if config in unified.column_names:
                raise DatasetError(
                    f"Config name '{config}' collides with an existing column in {repo_id}."
                )
            unified = unified.add_column(config, text_values)

    if unified is None:
        raise DatasetError("No configs loaded successfully")

    # Disambiguate configs that resolve to the same model_id (mirrors the flat
    # discover_ocr_columns path). Downstream the ELO keys models by these values,
    # so two configs of the same model run with different settings (e.g.
    # `nuextract3` vs `nuextract3-rep`) would silently collapse into one
    # leaderboard row. On collision, label by config name; keep the bare
    # model_id when unique.
    model_counts: dict[str, int] = {}
    for model_id in ocr_columns.values():
        model_counts[model_id] = model_counts.get(model_id, 0) + 1
    duplicates = sorted(mid for mid, n in model_counts.items() if n > 1)
    if duplicates:
        # Capture the colliding config → model_id mapping before relabeling so
        # the warning is actionable (which configs/model_ids collided, in which
        # repo) when running multiple datasets/config sweeps.
        collided = {
            config: model_id
            for config, model_id in ocr_columns.items()
            if model_counts[model_id] > 1
        }
        for config, model_id in list(ocr_columns.items()):
            if model_counts[model_id] > 1:
                short = model_id.split("/")[-1] if "/" in model_id else model_id
                ocr_columns[config] = f"{short} ({config})"
        logger.warning(
            "duplicate_model_ids",
            repo_id=repo_id,
            model_ids=duplicates,
            collided_configs=collided,
            note="configs sharing a model_id were labelled by config name to keep them distinct",
        )

    return unified, ocr_columns


def _select_inference_info_entry(ds: Dataset) -> dict | None:
    """Choose the metadata entry that identifies this config's usable output.

    OCR scripts append entries. For list-valued metadata, choose the last entry
    whose declared output column still exists; this keeps model identity and
    output text coupled even when the newest entry is incomplete. Scalar legacy
    metadata remains usable even when it relies on text-column heuristics.
    """
    if "inference_info" not in ds.column_names or len(ds) == 0:
        return None
    try:
        info_raw = ds["inference_info"][0]  # column access avoids image decode
        if not info_raw:
            return None
        info = json.loads(info_raw)
        if isinstance(info, list):
            for entry in reversed(info):
                if not isinstance(entry, dict):
                    continue
                column_name = entry.get("column_name")
                if isinstance(column_name, str) and column_name and column_name in ds.column_names:
                    return entry
            return None
        if isinstance(info, dict):
            return info
    except (json.JSONDecodeError, TypeError, KeyError, IndexError):
        pass
    return None


def _find_text_column(ds: Dataset) -> str | None:
    """Find the likely OCR text column in a dataset.

    Priority:
      1. The last ``inference_info`` entry whose ``column_name`` exists in the
         dataset. OCR scripts append entries, and using one shared entry keeps
         the selected model identity and output column in sync.
      2. First string column matching ``markdown`` (case-insensitive).
      3. First string column matching ``ocr`` (case-insensitive), excluding
         metadata columns such as ``ocr_model`` or ``ocr_time``.
      4. String column named exactly ``text``.
    """
    info = _select_inference_info_entry(ds)
    if info is not None:
        col_name = info.get("column_name")
        if isinstance(col_name, str) and col_name and col_name in ds.column_names:
            return col_name

    return _find_text_column_by_heuristic(ds)


def _find_text_column_by_heuristic(ds: Dataset) -> str | None:
    """Find a likely output column when metadata cannot identify one."""

    # Prioritized heuristic: markdown > ocr > text
    for pattern in ["markdown", "ocr"]:
        for col in ds.column_names:
            if pattern in col.lower() and _is_heuristic_ocr_column(ds, col):
                return col
    if "text" in ds.column_names and _is_heuristic_ocr_column(ds, "text"):
        return "text"
    return None


def _resolve_config_output(ds: Dataset, config: str) -> tuple[str, str | None]:
    """Resolve a config's model label and text column as one atomic choice."""
    info = _select_inference_info_entry(ds)
    if info is not None:
        model_id = _entry_model_id(info, config)
        column_name = info.get("column_name")
        if isinstance(column_name, str) and column_name and column_name in ds.column_names:
            return model_id, column_name

        # Scalar legacy metadata often records only a model id. Preserve that
        # behavior while using the established heuristic for its sole output.
        return model_id, _find_text_column_by_heuristic(ds)

    return config, _find_text_column_by_heuristic(ds)


# ---------------------------------------------------------------------------
# Flat dataset loading
# ---------------------------------------------------------------------------


def load_flat_dataset(
    repo_id: str,
    split: str = "train",
    columns: list[str] | None = None,
) -> tuple[Dataset, dict[str, str]]:
    """Load a flat dataset from Hub and discover OCR columns.

    Args:
        repo_id: HF dataset repo id.
        split: Dataset split.
        columns: If given, use these as OCR columns (maps col→col).

    Returns:
        Tuple of (Dataset, {column_name: model_name}).

    Raises:
        DatasetError: If the split has no rows, a requested column is missing,
            or no OCR columns can be found.
    """
    ds = load_dataset(repo_id, split=split)
    if len(ds) == 0:
        raise DatasetError(
            f"Dataset {repo_id} (split '{split}') has no rows, so it has no OCR outputs."
        )

    if columns:
        # Validate columns exist
        for col in columns:
            if col not in ds.column_names:
                raise DatasetError(f"Column '{col}' not found. Available: {ds.column_names}")
        ocr_columns = {col: col for col in columns}
    else:
        ocr_columns = discover_ocr_columns(ds)

    return ds, ocr_columns
