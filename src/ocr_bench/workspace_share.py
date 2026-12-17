"""Project private workspaces onto independently scored, salted public board lanes."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from ocr_bench import __version__
from ocr_bench.agent_io import COMMITMENT_SCHEME, SCHEMAS, PrivacyError, WorkspaceError
from ocr_bench.elo import FailurePolicy
from ocr_bench.rules import evaluate_rules
from ocr_bench.score import NormalizeMode, sample_size, score_workspace, select_pages
from ocr_bench.share import (
    CHUNK,
    MIN_DISTINCT_ALNUM,
    SHARE_TAG,
    PushResult,
    ShareError,
    _check_alias,
    _check_dest,
    _file_views,
    _md,
    _push_board,
    _windows,
)
from ocr_bench.workspace import LocalWorkspaceStore, Row, Workspace
from ocr_bench.workspace_judge import JudgeInputs, epoch_mismatch, summarize_epoch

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


def _project(row: Row, fields: Row) -> Row:
    return {k: row[k] for k in fields}


def _judge_lane(
    workspace: Workspace,
    pages: dict[str, Row],
    epochs: list[Row],
    epoch_id: str | None,
    judge_slug: str | None,
    n_bootstrap: int,
    seed: int,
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
    if any("://" in name for name in epoch["judge_models"]):
        raise PrivacyError("Judge endpoint URLs cannot be published as model names.")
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
    result = summarize_epoch(
        inputs,
        votes,
        policy,
        n_bootstrap=n_bootstrap,
        seed=seed,
        slice_columns=workspace.slice_columns,
    )
    result["settings"] = {
        **epoch,
        **result["order_bias"],
        "unique_pairs": result["unique_pairs"],
        "min_coverage": policy.min_coverage,
        "n_bootstrap": n_bootstrap,
        "bootstrap_unit": "document",
    }
    return result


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
                cells = [f"{row['slice_column']}={row['slice_value']}"] if sliced else []
                cells.extend(
                    [
                        row["model_name"],
                        row["n_pages"],
                        f"{row['coverage']:.1%}",
                        row["status"],
                        "—" if row[metric] is None else f"{row[metric]:.5g}",
                    ]
                )
                if lane == "judge":
                    record = (row[k] for k in ("wins", "losses", "ties"))
                    cells.append(" / ".join("—" if v is None else str(v) for v in record))
                lines.append("| " + " | ".join(map(_md, cells)) + " |")
            lines.append("")
    example = _PREFIX[board["lanes"][0]] + "_overall"
    lines.extend(
        [
            "## Load the board",
            "",
            "```python",
            "from datasets import load_dataset",
            f'board = load_dataset("{repo}", "{example}", split="train")',
            "```",
            "",
            "```sql",
            f"SELECT * FROM read_json_auto('hf://datasets/{repo}/{example}.jsonl');",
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
        and all(_check_value(row[k], spec) for k, spec in fields.items())
    )


def _private_texts(workspace: Workspace, epochs: list[Row]) -> Iterable[str]:
    for manifest in workspace.output_manifests():
        yield from workspace.read_outputs(manifest["output_run_id"])["raw_text"].to_pylist()
    gt = workspace.read_gt()
    if gt is not None:
        yield from gt["gt_text"].to_pylist()
    for epoch in epochs:
        votes = workspace.load_epoch_votes(epoch["epoch_id"], epoch["judge_slug"])
        yield from votes["reason"].to_pylist()


def _scan_private_values(workspace: Workspace, files: dict[str, bytes], epochs: list[Row]) -> None:
    # Scan raw UTF-8 and decoded keys/values (newlines, quotes and JSON escapes included).
    views = [s for path, data in files.items() for s in _file_views(path, data)]
    public = "\0".join(views).casefold()
    forbidden = [
        workspace.snapshot_id,
        workspace._config["commitment_salt"],
        workspace.store.location,
    ]
    fingerprint = workspace._config.get("source_fingerprint")
    if isinstance(fingerprint, str):
        forbidden.append(fingerprint)
    if isinstance(workspace.store, LocalWorkspaceStore):
        forbidden.append(str(workspace.store.root))
    reserved = {"commitment_salt", "snapshot_id", "source_fingerprint", "seed"}
    if reserved.intersection(map(str.casefold, views)) or any(
        len(s) >= 4 and s.casefold() in public for s in forbidden
    ):
        raise PrivacyError("Board contains a private workspace identifier or commitment secret.")
    secrets = set()
    for page in workspace.read_pages().select(["page_id", "document_id"]).to_pylist():
        secrets.update(page.values())
    rules = workspace.read_rules()
    if rules is not None:
        for rule in rules.to_pylist():
            params = json.loads(rule["params_json"])
            secrets.add(rule["rule_id"])
            secrets.update(
                params[k] for k in ("pattern", "before", "after") if isinstance(params.get(k), str)
            )
    if any(len(s) >= 8 and s.casefold() in public for s in secrets):
        raise PrivacyError("Board contains a private page, document or authored rule value.")
    # Measure length and diversity before case-folding (which can merge or expand letters).
    windows = {piece.casefold() for view in views for piece in _windows(view)}
    for text in _private_texts(workspace, epochs):
        for i in range(len(text) - CHUNK + 1):
            piece = text[i : i + CHUNK]
            if (
                piece.casefold() in windows
                and len({c for c in piece if c.isalnum()}) >= MIN_DISTINCT_ALNUM
            ):
                raise PrivacyError(
                    "Board contains a private OCR, ground truth or judge reason fragment."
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
    api: HfApi | None = None,
) -> SharePlan:
    """Plan entirely offline from workspace metadata, outputs and completed votes."""
    pages = select_pages(workspace, split, "share")
    split = next(iter(pages.values()))["split"]
    try:
        _check_dest(board_repo)
        alias = _check_alias(alias)
    except ShareError as exc:
        raise WorkspaceError(str(exc), remediation_command="ocr-bench share --help") from exc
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
            result = _judge_lane(workspace, pages, epochs, epoch_id, judge_slug, n_bootstrap, seed)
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
    _scan_private_values(workspace, files, epochs)
    plan = SharePlan(board_repo, alias, board, files, _digests(files))
    verify_workspace_share_privacy(plan)
    return plan


def write_share_dry_run(plan: SharePlan, output_dir: Path) -> list[Path]:
    verify_workspace_share_privacy(plan)
    directory = Path(output_dir)
    if directory.is_symlink() or any((directory / name).is_symlink() for name in _ALLOWED):
        raise PrivacyError("Refusing symbolic links in board output directory.")
    directory.mkdir(parents=True, exist_ok=True)
    for name in _ALLOWED:
        path = directory / name
        if name not in plan.files and path.is_file():
            path.unlink()
    for name, data in plan.files.items():
        (directory / name).write_bytes(data)
    return [directory / name for name in plan.files]


def push_workspace_share(
    plan: SharePlan, *, public: bool = False, replace: bool = False, api: HfApi | None = None
) -> PushResult:
    verify_workspace_share_privacy(plan)
    try:
        return _push_board(
            plan.board_repo, plan.alias, plan.files.copy(), _ALLOWED, public, replace, api
        )
    except ShareError as exc:
        raise WorkspaceError(str(exc), remediation_command="ocr-bench share --help") from exc
