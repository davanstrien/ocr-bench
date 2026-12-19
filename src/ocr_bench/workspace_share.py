"""Project private workspaces onto independently scored, salted public board lanes."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import sys
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, DatasetCard, HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.utils import HFValidationError, validate_repo_id

from ocr_bench import __version__
from ocr_bench.agent_io import COMMITMENT_SCHEME, SCHEMAS, PrivacyError, WorkspaceError
from ocr_bench.backends import (
    REASONING_EFFORT_CHOICES,
    has_endpoint_or_credentials,
    unsafe_model_label,
)
from ocr_bench.elo import FailurePolicy
from ocr_bench.judge import CRITERIA_PROFILES
from ocr_bench.rules import evaluate_rules
from ocr_bench.score import NormalizeMode, sample_size, score_workspace, select_pages
from ocr_bench.workspace import LocalWorkspaceStore, Row, Workspace
from ocr_bench.workspace_judge import (
    JudgeInputs,
    epoch_mismatch,
    summarize_epoch,
    validate_epoch_votes,
)

SHARE_TAG = "ocr-bench-share"
LINE_BREAKS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
MARKDOWN_SPECIAL = "\\`*_[]<>|"
MAX_LABEL_LENGTH = 64
CHUNK = 32
MIN_DISTINCT_ALNUM = 4
_BOARD = SCHEMAS["board"]
_PREFIX = {"gt": "gt", "rules": "rules", "judge": "elo"}
_ALLOWED = ("README.md", *_BOARD)


@dataclass(frozen=True)
class SharePlan:
    board_repo: str
    alias: str
    board: Row
    files: dict[str, bytes]
    # Retain only a seal of the verified bytes, never the private texts or salt.
    _verified_digests: frozenset[tuple[str, bytes]] = field(repr=False)
    plan_sha256: str = ""
    public: bool = False
    replace: bool = False


def _compute_plan_sha256(
    board: Row, files: dict[str, bytes], *, public: bool = False, replace: bool = False
) -> str:
    """Deterministic digest binding board files plus publish visibility and replacement flags."""
    stable_board = {k: v for k, v in board.items() if k != "created_at"}
    entries: dict[str, Any] = {"public": bool(public), "replace": bool(replace)}
    for name in sorted(files):
        payload = _json(stable_board) if name == "board.json" else files[name]
        entries[name] = hashlib.sha256(payload).hexdigest()
    return hashlib.sha256(_json(entries)).hexdigest()


def _share_error(message: str) -> WorkspaceError:
    return WorkspaceError(message, remediation_command="ocr-bench share --help")


def _validate_board_repo(dest: str) -> None:
    # A bare name would be created under the token's namespace, then not found again
    # under the bare name, leaving an empty repo behind. The card shows the id, so it
    # must be a valid Hub repo id; validate_repo_id lets a trailing newline through.
    try:
        validate_repo_id(dest)
        # validate_repo_id's \w also matches non-ASCII letters, which the Hub refuses.
        valid = dest.count("/") == 1 and dest == dest.strip() and dest.isascii()
    except HFValidationError:
        valid = False
    if not valid:
        raise _share_error(
            f"Give the board repo as namespace/name (for example me/board), not {dest!r}."
        )


def _check_alias(alias: str) -> str:
    alias = alias.strip()
    if not alias or len(alias) > MAX_LABEL_LENGTH or any(char in LINE_BREAKS for char in alias):
        raise _share_error(f"--alias must be 1–{MAX_LABEL_LENGTH} characters on one line.")
    return alias


def _public_criteria(criteria: str) -> str:
    """Publish only built-in criteria profile names; map anything else to ``custom``."""
    return criteria if criteria in CRITERIA_PROFILES else "custom"


def _public_reasoning_effort(value: object) -> str | None:
    """Publish only known ``--reasoning-effort`` choices; drop unexpected values."""
    return value if isinstance(value, str) and value in REASONING_EFFORT_CHOICES else None


def _md(value: object) -> str:
    """A value as plain text in a markdown table cell."""
    text = "".join(" " if char in LINE_BREAKS else char for char in str(value))
    return "".join("\\" + char if char in MARKDOWN_SPECIAL else char for char in text)


def _project(row: Row, fields: Row) -> Row:
    return {k: row[k] for k in fields}


def _privacy_error(message: str, check: str) -> PrivacyError:
    return PrivacyError(
        message,
        details={"check": check},
        hint=(
            "Inspect the dry-run inputs. Rename alias, model or slice labels that echo "
            "private identifiers, authored rule snippets, text or credentials."
        ),
    )


def _check_public_labels(labels: Iterable[str], *, models: bool = False) -> None:
    unsafe = unsafe_model_label if models else has_endpoint_or_credentials
    if any(map(unsafe, labels)):
        raise _privacy_error("Board cannot contain endpoint URLs or credentials.", "credentials")


def _judge_lane(
    workspace: Workspace,
    pages: dict[str, Row],
    epochs: list[Row],
    epoch_id: str | None,
    judge_slug: str | None,
    n_bootstrap: int,
    seed: int,
    *,
    allow_incomplete_judge: bool = False,
) -> Row:
    selected = [
        e
        for e in epochs
        if (not epoch_id or e["epoch_id"] == epoch_id)
        and (not judge_slug or e["judge_slug"] == judge_slug)
    ]
    if len(selected) != 1:
        available = [(e["epoch_id"], e["judge_slug"]) for e in epochs]
        raise WorkspaceError(
            f"Select one --epoch-id and --judge-slug; available: {available}",
            details={"epochs": available},
            remediation_command="ocr-bench share --help",
        )
    epoch = selected[0]
    split = next(iter(pages.values()))["split"]
    if epoch.get("split", split) != split:
        raise epoch_mismatch("split")
    models = epoch["judge_models"]
    _check_public_labels([*models, "".join(models)], models=True)
    _check_public_labels(
        [
            epoch["criteria"],
            epoch["reasoning_effort"] or "",
            epoch["prompt_hash"],
        ]
    )
    inputs = JudgeInputs.load(workspace, pages, sorted(epoch["output_digests"]))
    if epoch["output_digests"] != inputs.digests:
        raise epoch_mismatch("output_digests")
    raw = epoch["failure_policy"]
    try:
        policy = (
            FailurePolicy(one_sided_failure=raw)
            if raw in ("exclude", "loss")
            else FailurePolicy(**json.loads(raw))
        )
    except (ValueError, TypeError) as exc:
        raise epoch_mismatch("failure_policy") from exc
    votes = workspace.load_epoch_votes(epoch["epoch_id"], epoch["judge_slug"]).to_pylist()
    completeness = validate_epoch_votes(inputs, epoch, votes)
    if not votes and not inputs.failure_rows(policy):
        raise WorkspaceError(
            f"Judge epoch {epoch['epoch_id']!r}/{epoch['judge_slug']!r} has no votes to share.",
            hint="Run `ocr-bench judge` to record votes before sharing the judge lane.",
            remediation_command=shlex.join(
                [
                    "ocr-bench",
                    "judge",
                    workspace.store.location,
                    "--split",
                    split,
                    "--epoch-id",
                    epoch["epoch_id"],
                    "--judge-slug",
                    epoch["judge_slug"],
                    "--dry-run",
                ]
            ),
            details={
                "epoch_id": epoch["epoch_id"],
                "judge_slug": epoch["judge_slug"],
                "completed_scheduled": completeness.completed_scheduled,
                "total_scheduled": completeness.total_scheduled,
                "remaining_scheduled": completeness.remaining_scheduled,
                "auto_ties_remaining": completeness.auto_ties_remaining,
            },
        )
    if (
        completeness.requires_complete
        and not completeness.is_complete
        and not allow_incomplete_judge
    ):
        raise WorkspaceError(
            f"Judge epoch {epoch['epoch_id']!r}/{epoch['judge_slug']!r} is incomplete "
            f"({completeness.completed_scheduled}/{completeness.total_scheduled} scheduled calls "
            f"completed, {completeness.remaining_scheduled} remaining, "
            f"{completeness.auto_ties_remaining} auto-ties remaining).",
            hint="Finish judging this epoch before sharing, or pass --allow-incomplete-judge "
            "explicitly to share a partial epoch.",
            remediation_command=shlex.join(
                [
                    "ocr-bench",
                    "judge",
                    workspace.store.location,
                    "--split",
                    split,
                    "--epoch-id",
                    epoch["epoch_id"],
                    "--judge-slug",
                    epoch["judge_slug"],
                    "--dry-run",
                ]
            ),
            details={
                "epoch_id": epoch["epoch_id"],
                "judge_slug": epoch["judge_slug"],
                "completed_scheduled": completeness.completed_scheduled,
                "total_scheduled": completeness.total_scheduled,
                "remaining_scheduled": completeness.remaining_scheduled,
                "auto_ties_remaining": completeness.auto_ties_remaining,
            },
        )
    result = summarize_epoch(
        inputs,
        votes,
        policy,
        n_bootstrap=n_bootstrap,
        seed=seed,
        slice_columns=workspace.slice_columns,
    )
    has_eligible_evidence = any(
        row["status"] in ("ranked", "separated_top", "separated_bottom")
        and (
            row["rating"] is not None
            or ((row["wins"] or 0) + (row["losses"] or 0) + (row["ties"] or 0)) > 0
        )
        for row in result["overall"]
    )
    if result["unique_pairs"] == 0 or not has_eligible_evidence:
        raise WorkspaceError(
            f"Judge epoch {epoch['epoch_id']!r}/{epoch['judge_slug']!r} has no usable "
            "eligible comparisons to share.",
            hint="Record eligible judge comparisons before sharing the judge lane.",
            remediation_command=shlex.join(
                [
                    "ocr-bench",
                    "judge",
                    workspace.store.location,
                    "--split",
                    split,
                    "--epoch-id",
                    epoch["epoch_id"],
                    "--judge-slug",
                    epoch["judge_slug"],
                    "--dry-run",
                ]
            ),
        )
    result["settings"] = {
        **epoch,
        "criteria": _public_criteria(epoch["criteria"]),
        "reasoning_effort": _public_reasoning_effort(epoch["reasoning_effort"]),
        "prompt_hash": epoch["prompt_hash"]
        if re.fullmatch(r"[0-9a-fA-F]{8,64}", epoch["prompt_hash"])
        else "",
        "failure_policy": json.dumps(
            {
                "double_failure": policy.double_failure,
                "min_coverage": policy.min_coverage,
                "one_sided_failure": policy.one_sided_failure,
            },
            sort_keys=True,
        ),
        **result["order_bias"],
        "unique_pairs": result["unique_pairs"],
        "min_coverage": policy.min_coverage,
        "n_bootstrap": n_bootstrap,
        "bootstrap_unit": "document",
    }
    return result


def _slice_label(row: Row) -> str:
    return f"{row['slice_column']}={row['slice_value']}"


def _render_card(board: Row, tables: dict[str, list[Row]]) -> bytes:
    repo = board["board_repo"]
    lines = ["---", f"tags: [{SHARE_TAG}]", "configs:"]
    for name, rows in tables.items():
        if rows:
            lines.extend(
                [
                    f"- config_name: {name.removesuffix('.jsonl')}",
                    "  data_files:",
                    "  - split: train",
                    f"    path: {name}",
                ]
            )
    lines.extend(
        [
            "---",
            "",
            f"# {_md(board['alias'])}",
            "",
            f"Split **{_md(board['split'])}** · {board['n_pages']} pages · "
            f"{board['n_documents']} documents.",
            "",
            "Each lane stands alone. Coverage counts OK and empty outputs on applicable pages. "
            "Below-threshold and failed runs are ineligible. Intervals resample documents.",
            "",
        ]
    )
    labels = {
        "gt": ("Ground truth", "cer_all", "CER ↓"),
        "rules": ("Rules", "pass_rate", "Pass rate ↑"),
        "judge": ("Judge", "rating", "Elo ↑"),
    }
    for lane in board["lanes"]:
        title, metric, label = labels[lane]
        settings = board[lane + "_settings"]
        lines.extend([f"## {title}", "", f"Minimum coverage: {settings['min_coverage']:.1%}.", ""])
        if lane == "judge":
            lines.extend(
                [
                    "All-win and all-loss runs are reported separately. "
                    "A missing rating means no eligible peer comparisons remained.",
                    "",
                ]
            )
        for scope in ("overall", "slices"):
            rows = tables[f"{_PREFIX[lane]}_{scope}.jsonl"]
            if not rows:
                continue
            sliced = scope == "slices"
            columns = (["Slice"] if sliced else []) + [
                "Model",
                "Pages",
                "Coverage",
                "Status",
                label,
            ]
            if lane == "judge":
                columns.append("Wins / losses / ties")
            lines.extend(["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)])
            for row in rows:
                cells = [_slice_label(row)] if sliced else []
                cells.extend(
                    [
                        row["model_name"],
                        row["n_pages"],
                        "—" if row["coverage"] is None else f"{row['coverage']:.1%}",
                        row["status"],
                        "—" if row[metric] is None else f"{row[metric]:.5g}",
                    ]
                )
                if lane == "judge":
                    record = (row[k] for k in ("wins", "losses", "ties"))
                    cells.append(" / ".join("—" if v is None else str(v) for v in record))
                lines.append("| " + " | ".join(map(_md, cells)) + " |")
            lines.append("")
    examples = [_PREFIX[lane] + "_overall" for lane in board["lanes"]]
    lines.extend(
        [
            "## Load the board",
            "",
            "```python",
            "from datasets import load_dataset",
            *(f'{name} = load_dataset("{repo}", "{name}", split="train")' for name in examples),
            "```",
            "",
            "```sql",
            f"SELECT * FROM read_json_auto('hf://datasets/{repo}/{examples[0]}.jsonl');",
            "```",
            "",
        ]
    )
    return "\n".join(lines).encode()


def _json(row: Row) -> bytes:
    return (json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n").encode()


def _check_value(value: Any, spec: Row) -> bool:
    if value is None:
        return spec["nullable"]
    if "enum" in spec and value not in spec["enum"]:
        return False
    if "const" in spec and value != spec["const"]:
        return False
    match spec["type"]:
        case "object":
            if not isinstance(value, dict):
                return False
            if "fields" in spec:
                return _check_row(value, spec["fields"])
            return all(_check_value(item, spec["values"]) for item in value.values())
        case "list[string]":
            return isinstance(value, list) and all(
                isinstance(item, str) and ("items" not in spec or _check_value(item, spec["items"]))
                for item in value
            )
        case "float64":
            return type(value) in (int, float) and math.isfinite(value)
        case "int64":
            return type(value) is int and -(2**63) <= value < 2**63
        case "bool":
            return type(value) is bool
        case "string":
            return isinstance(value, str) and (
                "pattern" not in spec or re.fullmatch(spec["pattern"], value) is not None
            )
    return False


def _check_row(row: Row, fields: Row) -> bool:
    return (
        isinstance(row, dict)
        and row.keys() == fields.keys()
        and not {"commitment_salt", "snapshot_id", "source_fingerprint", "seed"}.intersection(
            map(str.casefold, row)
        )
        and all(_check_value(row[k], spec) for k, spec in fields.items())
    )


def _strings(value: object) -> Iterator[str]:
    """Every string in a decoded JSON value: dict keys and string leaves."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _windows(text: str) -> set[str]:
    return {text[i : i + CHUNK] for i in range(len(text) - CHUNK + 1)}


def _file_views(path: str, data: bytes) -> list[str]:
    """The texts to search in a file: its raw text plus every decoded JSON string.

    JSON escapes newlines and quotes, so a copied fragment can be absent from
    the raw text and present in a decoded value.
    """
    text = data.decode("utf-8")
    views = [text]
    if path.endswith(".jsonl"):
        for line in text.split("\n"):
            if line:
                views.extend(_strings(json.loads(line)))
    elif path.endswith(".json"):
        views.extend(_strings(json.loads(text)))
    return views


def _private_texts(workspace: Workspace, epochs: list[Row]) -> Iterable[str]:
    for manifest in workspace.output_manifests():
        yield from workspace.read_outputs(manifest["output_run_id"])["raw_text"].to_pylist()
    gt = workspace.read_gt()
    if gt is not None:
        yield from gt["gt_text"].to_pylist()
    for epoch in epochs:
        for vote in workspace.iter_shard_votes(epoch["epoch_id"], epoch["judge_slug"]):
            yield vote["reason"]


def _public_fields(board: Row, tables: dict[str, list[Row]]) -> Iterable[str]:
    """User-controlled strings, without fixed schema keys, enums or card prose."""
    yield board["alias"]
    yield board["board_repo"]
    yield board["split"]
    yield _md(board["alias"])
    yield _md(board["split"])
    yield from board["slice_columns"]
    if gt := board["gt_settings"]:
        yield gt["gt_version"]
    if judge := board["judge_settings"]:
        yield judge["epoch_id"]
        yield judge["criteria"]
        yield judge["prompt_hash"]
        yield from judge["judge_models"]
    for rows in tables.values():
        for row in rows:
            for key in ("model_name", "model_id", "slice_column", "slice_value"):
                if isinstance(value := row.get(key), str):
                    yield value
            yield _md(row["model_name"])
            if "slice_column" in row:
                yield _md(_slice_label(row))
            yield from row.get("pass_rate_by_category", {})


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _scan_identifiers(workspace: Workspace, fields: set[str], public: str) -> None:
    for page in workspace.read_pages().select(["page_id", "document_id"]).to_pylist():
        for identifier in page.values():
            value = _nfc(identifier).casefold()
            if value in fields or (len(value) >= 8 and value in public):
                raise _privacy_error(
                    "Board contains a private page or document identifier.", "page_or_document_id"
                )
    rules = workspace.read_rules()
    if rules is None:
        return
    # Include JSON escapes but not fixed keys or card prose. Rule IDs must match
    # in full: an eight-character suffix can be an ordinary public category.
    labels = fields | {json.dumps(s, ensure_ascii=False)[1:-1] for s in fields}
    content = "\0".join(labels)
    windows = {s[i : i + 8] for s in labels for i in range(len(s) - 7)}
    for rule in rules.to_pylist():
        identifier = _nfc(rule["rule_id"]).casefold()
        if identifier in content:
            raise _privacy_error("Board contains a private rule identifier.", "rule_id")
        params = json.loads(rule["params_json"])
        for text in (
            params.get("pattern"),
            params.get("before"),
            params.get("after"),
        ):
            if isinstance(text, str):
                value = _nfc(text).casefold()
                if any(value[i : i + 8] in windows for i in range(len(value) - 7)):
                    raise _privacy_error(
                        "Board contains a private authored rule fragment.", "rule_fragment"
                    )


def _scan_private_values(
    workspace: Workspace,
    files: dict[str, bytes],
    epochs: list[Row],
    board: Row,
    tables: dict[str, list[Row]],
) -> None:
    # Scan raw UTF-8 and decoded keys/values (newlines, quotes and JSON escapes included).
    views = [
        _nfc(s)
        for path, data in files.items()
        if path != "README.md"
        for s in _file_views(path, data)
    ]
    _check_public_labels(views)
    _check_public_labels(
        (
            value
            for rows in tables.values()
            for row in rows
            for key in ("model_name", "model_id")
            if isinstance(value := row.get(key), str)
        ),
        models=True,
    )
    # Include rendered labels, but do not treat fixed card prose as copied
    # identifiers or the SQL example's public dataset URI as an endpoint.
    serialized = "\0".join(views).casefold()
    fields = {_nfc(text).casefold() for text in _public_fields(board, tables)}
    _scan_identifiers(workspace, fields, serialized + "\0" + "\0".join(fields))
    card = _nfc(files["README.md"].decode())
    _check_public_labels([card.replace("read_json_auto('hf://datasets/", "")])
    views.append(card)
    public = serialized + "\0" + card.casefold()
    forbidden = [workspace.snapshot_id, workspace._config["commitment_salt"]]
    fingerprint = workspace._config.get("source_fingerprint")
    if isinstance(fingerprint, str):
        forbidden.append(fingerprint)
    store = workspace.store
    if isinstance(store, LocalWorkspaceStore):
        forbidden.append(str(store.root.resolve()))
        if len(Path(store.location).parts) > 1:
            forbidden.append(store.location)
    else:
        forbidden.append(store.location)
    if any(s and _nfc(s).casefold() in public for s in forbidden):
        raise _privacy_error(
            "Board contains a private workspace identifier or commitment secret.",
            "workspace_identity",
        )
    windows = {piece for view in views for piece in _windows(view.casefold())}
    for text in _private_texts(workspace, epochs):
        text = _nfc(text)
        folded = text.casefold()
        # Measure diversity on the original letters, even when folding expands
        # one character into several (e.g. ß → ss).
        offsets = None
        if len(folded) != len(text):
            offsets = [i for i, char in enumerate(text) for _ in char.casefold()]
        for i in range(len(folded) - CHUNK + 1):
            if folded[i : i + CHUNK] not in windows:
                continue
            piece = (
                text[i : i + CHUNK]
                if offsets is None
                else text[offsets[i] : offsets[i + CHUNK - 1] + 1]
            )
            if len({c for c in piece if c.isalnum()}) >= MIN_DISTINCT_ALNUM:
                raise _privacy_error(
                    "Board contains a private OCR, ground truth or judge reason fragment.",
                    "text_fragment",
                )


def _digests(files: dict[str, bytes]) -> frozenset[tuple[str, bytes]]:
    return frozenset((name, hashlib.sha256(data).digest()) for name, data in files.items())


def verify_workspace_share_privacy(plan: SharePlan) -> None:
    """Check exact schemas, card rendering, destination and the private-scan seal."""
    try:
        board = json.loads(plan.files["board.json"])
        if (
            not _check_row(board, _BOARD["board.json"]["fields"])
            or not board["lanes"]
            or board["board_repo"] != plan.board_repo
            or board["alias"] != plan.alias
            or board != plan.board
            or _json(board) != plan.files["board.json"]
        ):
            raise PrivacyError("Invalid board.json schema or board_repo identity.")
        for lane in _PREFIX:
            if (lane in board["lanes"]) != (board[lane + "_settings"] is not None):
                raise PrivacyError("Inconsistent board lane settings.")
        tables = {}
        for lane in board["lanes"]:
            for scope in ("overall", "slices"):
                name = f"{_PREFIX[lane]}_{scope}.jsonl"
                data = plan.files[name]
                rows = [json.loads(line) for line in data.split(b"\n") if line]
                if (
                    not all(_check_row(row, _BOARD[name]["fields"]) for row in rows)
                    or b"".join(map(_json, rows)) != data
                ):
                    raise PrivacyError(f"Invalid {name} schema or encoding.")
                tables[name] = rows
        if set(plan.files) != {"README.md", "board.json", *tables}:
            raise PrivacyError("Unexpected board files.")
        if _render_card(board, tables) != plan.files["README.md"]:
            raise PrivacyError("README.md does not match the board.")
        if _digests(plan.files) != plan._verified_digests:
            raise PrivacyError("Board bytes changed after the private text scan.")
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError, AttributeError) as exc:
        raise PrivacyError("Invalid serialized board; nothing was written.") from exc


def plan_workspace_share(
    workspace: Workspace,
    *,
    board_repo: str,
    alias: str,
    split: str | None = None,
    lanes: Sequence[str] | None = None,
    epoch_id: str | None = None,
    judge_slug: str | None = None,
    normalize: NormalizeMode = "reading",
    include_hygiene: bool = True,
    min_coverage: float = 0.90,
    n_bootstrap: int = 1000,
    seed: int = 42,
    public: bool = False,
    replace: bool = False,
    allow_incomplete_judge: bool = False,
    api: HfApi | None = None,
) -> SharePlan:
    """Plan entirely offline from workspace metadata, outputs and completed votes."""
    _validate_board_repo(board_repo)
    alias = _check_alias(alias)
    try:
        pages = select_pages(workspace, split, "share")
    except WorkspaceError as exc:
        if splits := exc.details.get("splits"):
            exc.remediation_command = shlex.join(
                [
                    "ocr-bench",
                    "share",
                    workspace.store.location,
                    board_repo,
                    "--alias",
                    alias,
                    "--split",
                    splits[0],
                    "--dry-run",
                ]
            )
        raise
    split = next(iter(pages.values()))["split"]
    epochs = workspace.epochs()
    epoch_id = epoch_id or workspace.active_epoch_id
    if lanes is None:
        lanes = []
        if workspace.read_gt() is not None:
            lanes.append("gt")
        if include_hygiene or workspace.read_rules() is not None:
            lanes.append("rules")
        if epoch_id or judge_slug:
            lanes.append("judge")
    if not lanes or set(lanes) - _PREFIX.keys() or len(set(lanes)) != len(lanes):
        raise WorkspaceError(
            f"No lanes or invalid --lanes {lanes}; choose from {list(_PREFIX)}.",
            remediation_command="ocr-bench share --help",
        )
    board = dict(
        schema_version=2,
        alias=alias,
        board_repo=board_repo,
        commitment=workspace.salted_commitment,
        commitment_scheme=COMMITMENT_SCHEME,
        split=split,
        split_policy=workspace.split_policy,
        lanes=list(lanes),
        **sample_size(pages, pages),
        slice_columns=workspace.slice_columns,
        gt_settings=None,
        rules_settings=None,
        judge_settings=None,
        ocr_bench_version=__version__,
        created_at=datetime.now(UTC).isoformat(),
    )
    tables = {}
    for lane in lanes:
        if lane == "gt":
            result = score_workspace(
                workspace,
                split=split,
                normalize=normalize,
                min_coverage=min_coverage,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            if any(isinstance(result["settings"][key], list) for key in ("gt_scope", "gt_version")):
                raise WorkspaceError("Board requires one gt_scope and gt_version per split.")
        elif lane == "rules":
            result = evaluate_rules(
                workspace,
                split=split,
                include_hygiene=include_hygiene,
                min_coverage=min_coverage,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        else:
            result = _judge_lane(
                workspace,
                pages,
                epochs,
                epoch_id,
                judge_slug,
                n_bootstrap,
                seed,
                allow_incomplete_judge=allow_incomplete_judge,
            )
        key = lane + "_settings"
        board[key] = _project(result["settings"], _BOARD["board.json"]["fields"][key]["fields"])
        for scope in ("overall", "slices"):
            name = f"{_PREFIX[lane]}_{scope}.jsonl"
            tables[name] = [_project(row, _BOARD[name]["fields"]) for row in result[scope]]
    try:
        files = {name: b"".join(map(_json, rows)) for name, rows in tables.items()}
        files["board.json"] = _json(board)
        files["README.md"] = _render_card(board, tables)
    except (ValueError, TypeError, OverflowError) as exc:
        raise PrivacyError("Board contains non-finite or invalid public values.") from exc
    _scan_private_values(workspace, files, epochs, board, tables)
    plan = SharePlan(
        board_repo,
        alias,
        board,
        files,
        _digests(files),
        plan_sha256=_compute_plan_sha256(board, files, public=public, replace=replace),
        public=bool(public),
        replace=bool(replace),
    )
    verify_workspace_share_privacy(plan)
    return plan


_DARWIN_SYSTEM_SYMLINKS = frozenset({"/tmp", "/var", "/etc"})


def _reject_symlink_ancestors(directory: Path) -> None:
    """Refuse symlinks on the target directory or any non-system ancestor component."""
    candidate = directory.absolute()
    for part in (candidate, *candidate.parents):
        if sys.platform == "darwin" and str(part) in _DARWIN_SYSTEM_SYMLINKS:
            continue
        if part.is_symlink():
            raise PrivacyError("Refusing symbolic links in board output directory path.")


def _expected_preview_files(existing_board: dict[str, Any]) -> set[str] | None:
    lanes = existing_board.get("lanes")
    if (
        not isinstance(lanes, list)
        or not lanes
        or any(not isinstance(lane, str) or lane not in _PREFIX for lane in lanes)
    ):
        return None
    expected = {"README.md", "board.json"}
    for lane in lanes:
        prefix = _PREFIX[lane]
        expected.add(f"{prefix}_overall.jsonl")
        expected.add(f"{prefix}_slices.jsonl")
    return expected


def _verify_preview_dir_ownership(directory: Path, plan: SharePlan, *, replace: bool) -> None:
    """Refuse non-empty preview directories unless verified to belong to this exact board."""
    _reject_symlink_ancestors(directory)
    if not directory.exists():
        return
    if not directory.is_dir():
        raise _share_error(f"Output path {directory} exists and is not a directory.")
    entries = list(directory.iterdir())
    for entry in entries:
        if entry.is_symlink():
            raise PrivacyError("Refusing symbolic links in board output directory.")
        try:
            st = entry.lstat()
        except OSError as exc:
            raise _share_error(f"Cannot inspect {entry}: {exc}") from exc
        if entry.is_file() and st.st_nlink > 1:
            raise PrivacyError(
                f"Refusing hard-linked file {entry.name!r} in board output directory."
            )
    if not entries:
        return
    foreign = sorted(
        entry.name for entry in entries if not entry.is_file() or entry.name not in _ALLOWED
    )
    if foreign:
        raise _share_error(
            f"Refusing to overwrite non-empty directory {directory} containing unrelated files "
            f"({foreign[:5]}). Choose a fresh or empty --output-dir."
        )
    readme_path = directory / "README.md"
    board_path = directory / "board.json"
    if not readme_path.is_file() or not board_path.is_file():
        raise _share_error(
            f"Refusing to overwrite non-empty directory {directory} that is not a complete "
            "`ocr-bench share` preview. Choose a fresh or empty --output-dir."
        )
    try:
        readme = readme_path.read_text(encoding="utf-8")
        existing_board = json.loads(board_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise _share_error(
            f"Refusing to overwrite directory {directory} with unreadable preview files. "
            "Choose a fresh or empty --output-dir."
        ) from exc
    if not _is_share_card(readme) or not isinstance(existing_board, dict):
        raise _share_error(
            f"Refusing to overwrite directory {directory} not created by `ocr-bench share`. "
            "Choose a fresh or empty --output-dir."
        )
    expected_files = _expected_preview_files(existing_board)
    present_names = {entry.name for entry in entries}
    if expected_files is None or not present_names.issubset(expected_files):
        unexpected = sorted(present_names - (expected_files or set()))
        raise _share_error(
            f"Refusing to overwrite preview in {directory}: unexpected file(s) {unexpected} "
            "not declared by existing board.json lanes. Choose a fresh or empty --output-dir."
        )
    for name in sorted(present_names):
        if name.endswith(".jsonl"):
            try:
                for line in (directory / name).read_text(encoding="utf-8").splitlines():
                    if line.strip() and not isinstance(json.loads(line), dict):
                        raise ValueError("non-object JSONL row")
            except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
                raise _share_error(
                    f"Refusing to overwrite directory {directory}: invalid lane file {name!r}."
                ) from exc
    existing_repo = existing_board.get("board_repo") or existing_board.get("repo")
    existing_alias = existing_board.get("alias")
    if (
        not isinstance(existing_repo, str)
        or existing_repo.casefold() != plan.board_repo.casefold()
        or not isinstance(existing_alias, str)
        or not existing_alias.strip()
    ):
        raise _share_error(
            f"Refusing to overwrite preview in {directory} belonging to board "
            f"{existing_repo!r}. Choose a fresh or empty --output-dir."
        )
    if existing_alias != plan.alias and not replace:
        raise _share_error(
            f"Preview directory {directory} holds alias {existing_alias!r}; pass --replace to "
            f"overwrite with {plan.alias!r}, or choose a fresh --output-dir."
        )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Replace ``path`` atomically via a fresh temp file rather than truncating in place."""
    with NamedTemporaryFile(dir=path.parent, prefix=".ocr-bench-tmp-", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            tmp.close()
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


def write_share_dry_run(plan: SharePlan, output_dir: Path, *, replace: bool = False) -> list[Path]:
    verify_workspace_share_privacy(plan)
    directory = Path(output_dir)
    _verify_preview_dir_ownership(directory, plan, replace=replace)
    directory.mkdir(parents=True, exist_ok=True)
    for name in _ALLOWED:
        path = directory / name
        if name not in plan.files and path.is_file():
            path.unlink()
    for name, data in plan.files.items():
        _atomic_write_bytes(directory / name, data)
    return [directory / name for name in plan.files]


@dataclass
class PushResult:
    repo_id: str
    created: bool
    private: bool


def _is_share_card(readme: str) -> bool:
    try:
        tags = DatasetCard(readme).data.to_dict().get("tags") or []
    except Exception:
        return False
    return isinstance(tags, list) and SHARE_TAG in tags


def _destination_files(
    api: HfApi, dest: str, alias: str, replace: bool
) -> tuple[str, list[str], bool] | None:
    """(revision, files, is_private) of an existing destination, or None when missing.

    Refuses a repo with files that share does not write, or whose card lacks the
    ``ocr-bench-share`` tag. Refuses a board of another alias unless ``replace``.
    """
    try:
        info = api.repo_info(dest, repo_type="dataset")
    except RepositoryNotFoundError:
        return None
    repo_id = getattr(info, "id", None)
    if isinstance(repo_id, str) and repo_id.casefold() != dest.casefold():
        raise _share_error(f"Expected board_repo {dest}, got {repo_id}.")
    revision = info.sha
    if not revision:
        raise _share_error(f"Could not read the current revision of {dest}.")
    is_private = bool(info.private)
    files = api.list_repo_files(dest, repo_type="dataset", revision=revision)
    content = [path for path in files if path != ".gitattributes"]
    if not content:
        return revision, files, is_private
    foreign = sorted(set(content) - set(_ALLOWED))
    readme = ""
    if "README.md" in content:
        readme = Path(
            api.hf_hub_download(dest, "README.md", repo_type="dataset", revision=revision)
        ).read_text()
    if foreign or not _is_share_card(readme):
        raise _share_error(
            f"{dest} has files that `ocr-bench share` did not write. Choose a new or empty repo."
        )
    if "board.json" in content:
        path = api.hf_hub_download(dest, "board.json", repo_type="dataset", revision=revision)
        try:
            board = json.loads(Path(path).read_text())
        except (ValueError, RecursionError) as exc:
            raise _share_error(f"Invalid board.json in {dest}.") from exc
        # Legacy boards recorded only the alias. Never override a declared identity.
        if (
            not isinstance(board, dict)
            or not isinstance(board.get("alias"), str)
            or not board["alias"].strip()
            or any(board[key] != dest for key in ("repo", "board_repo") if key in board)
        ):
            raise _share_error(f"Invalid board.json or mismatched board_repo for {dest}.")
        current = board["alias"]
        if current != alias and not replace:
            raise _share_error(
                f"{dest} holds the board of '{current}'. Pass --replace to replace it "
                f"with '{alias}', or choose another repo."
            )
    return revision, files, is_private


def push_workspace_share(
    plan: SharePlan,
    *,
    expected_plan_sha256: str,
    public: bool = False,
    replace: bool = False,
    api: HfApi | None = None,
) -> PushResult:
    """Commit verified bytes against the exact revision that passed the destination guards."""
    verify_workspace_share_privacy(plan)
    if not isinstance(expected_plan_sha256, str) or not expected_plan_sha256.strip():
        raise WorkspaceError(
            "Publishing requires expected_plan_sha256 from a reviewed preview.",
            hint="Run `ocr-bench share ... --dry-run` first and pass --confirm-plan <plan_sha256>.",
            remediation_command="ocr-bench share --help",
        )
    actual = _compute_plan_sha256(plan.board, plan.files, public=public, replace=replace)
    if (
        bool(public) != plan.public
        or bool(replace) != plan.replace
        or actual != expected_plan_sha256.strip().lower()
    ):
        raise WorkspaceError(
            "Board plan or visibility/replace flags changed since preview "
            "(--confirm-plan mismatch); nothing published.",
            hint="Run `ocr-bench share ... --dry-run` with the exact intended flags "
            "(--public/--replace), review the preview, and pass the new --confirm-plan digest.",
            remediation_command="ocr-bench share --help",
            details={
                "expected_plan_sha256": expected_plan_sha256,
                "actual_plan_sha256": actual,
            },
        )
    dest, alias, files = plan.board_repo, plan.alias, plan.files.copy()
    api = api or HfApi()
    existing = _destination_files(api, dest, alias, replace)
    created = existing is None
    if existing is None:
        api.create_repo(dest, repo_type="dataset", private=not public, exist_ok=False)
        # Check the new repo too: another writer could commit before this read.
        existing = _destination_files(api, dest, alias, replace)
        if existing is None:
            raise _share_error(f"{dest} was not found after it was created.")
    revision, present, checked_private = existing
    if not public and not checked_private:
        state = "is public after creation" if created else "exists and is public"
        raise _share_error(
            f"{dest} {state}, and --public was not passed. Nothing was written. "
            "Pass --public to write to a public board repo, or choose a private repo."
        )
    operations: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationAdd(path_in_repo=path, path_or_fileobj=data) for path, data in files.items()
    ]
    operations += [
        CommitOperationDelete(path_in_repo=path)
        for path in _ALLOWED
        if path in present and path not in files
    ]
    api.create_commit(
        dest,
        repo_type="dataset",
        operations=operations,
        commit_message=f"ocr-bench share: {alias}",
        parent_commit=revision,
    )
    is_private = bool(api.repo_info(dest, repo_type="dataset").private)
    return PushResult(repo_id=dest, created=created, private=is_private)
