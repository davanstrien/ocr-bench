"""Machine-readable contracts shared by workspace commands and their validators."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import httpx
from rich.console import Console
from rich.table import Table
from rich.text import Text

EXIT_OK = 0
EXIT_VALIDATION_OR_GATE = 1
EXIT_RUNTIME_OR_USAGE = 2
EXIT_PARTIAL = 3


def redact_secret(obj: Any, secret: str | None) -> Any:
    """Redact values and keys, including secrets embedded in otherwise public fields."""
    if not secret:
        return obj
    if isinstance(obj, str):
        return obj.replace(secret, "[REDACTED]")
    if isinstance(obj, dict):
        return {redact_secret(k, secret): redact_secret(v, secret) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_secret(v, secret) for v in obj]
    return obj


class OcrBenchError(Exception):
    default_exit_code = EXIT_VALIDATION_OR_GATE

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        remediation_command: str | None = None,
        details: dict[str, Any] | None = None,
        exit_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.remediation_command = remediation_command
        self.details = details or {}
        self.exit_code = self.default_exit_code if exit_code is None else exit_code

    def redact(self, secret: str | None) -> None:
        self.message = redact_secret(self.message, secret)
        self.args = (self.message,)
        self.hint = redact_secret(self.hint, secret)
        self.remediation_command = redact_secret(self.remediation_command, secret)
        self.details = redact_secret(self.details, secret)


class WorkspaceError(OcrBenchError):
    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("hint", "Check the workspace path and input contracts.")
        kwargs.setdefault("remediation_command", "ocr-bench schema all --json")
        super().__init__(message, **kwargs)


class SchemaValidationError(WorkspaceError):
    pass


class DocumentSplitOverlapError(WorkspaceError):
    pass


class ShardConflictError(WorkspaceError):
    pass


class PrivacyError(WorkspaceError):
    pass


class WorkspaceNotFoundError(WorkspaceError):
    default_exit_code = EXIT_RUNTIME_OR_USAGE


@dataclass(frozen=True)
class NextStep:
    command: str
    reason: str


def emit_json_success(
    command: str,
    workspace: str | None,
    data: dict[str, Any],
    *,
    warnings: Iterable[str] = (),
    next_steps: Iterable[NextStep] = (),
    status: str = "ok",
    ok: bool = True,
) -> None:
    print(
        json.dumps(
            {
                "ok": ok and status != "partial",
                "status": status,
                "command": command,
                "workspace": workspace,
                "data": data,
                "warnings": list(warnings),
                "next_steps": [asdict(step) for step in next_steps],
            },
            allow_nan=False,
        )
    )


def emit_json_error(
    command: str,
    workspace: str | None,
    exc_or_message: OcrBenchError | str,
    *,
    error_type: str | None = None,
    hint: str | None = None,
    remediation_command: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    exc = (
        exc_or_message
        if isinstance(exc_or_message, OcrBenchError)
        else OcrBenchError(exc_or_message)
    )
    print(
        json.dumps(
            {
                "ok": False,
                "status": "error",
                "command": command,
                "workspace": workspace,
                "error": {
                    "type": error_type or type(exc).__name__,
                    "message": exc.message,
                    "hint": hint or exc.hint,
                    "remediation_command": remediation_command or exc.remediation_command,
                    "details": exc.details if details is None else details,
                },
            },
            allow_nan=False,
        )
    )


def emit_human_hints(next_steps: Iterable[NextStep]) -> None:
    for step in next_steps:
        print(f"Hint: {step.command}  # {step.reason}", file=sys.stderr)


def emit_human_success(
    command: str, data: dict, messages: Iterable[str], steps: Iterable[NextStep], status: str
) -> None:
    print(f"{command}: {status.upper()}")
    if command == "inspect":
        _print_inspect(data)
    elif command in ("score", "rules", "audit"):
        print_evaluation(command, data)
    else:
        for key, value in data.items():
            print(f"{key}: {json.dumps(value, indent=2, ensure_ascii=False)}")
    for warning in messages:
        print(f"Warning: {warning}", file=sys.stderr)
    emit_human_hints(steps)


def print_evaluation(command: str, data: dict) -> None:
    table = Table(title=Text(f"{command} — {data['split']} ({data['settings']['n_pages']} pages)"))
    table.add_column("Output run", overflow="fold")
    table.add_column("Model", overflow="fold")
    table.add_column("Status", overflow="fold")
    metrics = {
        "score": ("cer_all", "bwer"),
        "rules": ("pass_rate",),
        "audit": ("error_rate", "loop_rate"),
    }[command]
    columns = ("coverage", *metrics)
    for key in columns:
        table.add_column(key, justify="right", overflow="fold")
    for row in data["overall"]:
        table.add_row(
            Text(row["output_run_id"]),
            Text(row["model_name"]),
            row["status"],
            *(f"{row[key]:.2%}" if row[key] is not None else "—" for key in columns),
        )
    Console().print(table)
    if screen := data.get("screen"):
        for model in screen["models"]:
            peer = model["peer_agreement"]
            agreement = "—" if peer is None else f"{peer:.2%}"
            print(f"{model['name']}: {len(model['flagged'])} flagged; peer agreement {agreement}")


def _print_inspect(data: dict) -> None:
    print(f"Snapshot: {data['snapshot_id']}")
    print(
        f"{data['n_pages']} pages, {data['n_documents']} documents; "
        f"splits: {json.dumps(data['split_counts'])}"
    )
    print(
        f"GT: {data['gt_rows'] or 0} rows; rules: {data['rules_rows'] or 0}; "
        f"epochs: {len(data['epochs'])}"
    )
    for run in data["outputs"]:
        print(
            f"{run['output_run_id']}: {json.dumps(run['model_name'], ensure_ascii=False)} "
            f"({run['row_count']} pages) {json.dumps(run['status_counts'])}"
        )


def check_environment(judge_url: str | None) -> dict:
    """Report dependency versions; only probe an explicitly requested judge URL."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        deps = {name: version(name) for name in ("huggingface-hub", "pyarrow", "datasets")}
    except PackageNotFoundError as exc:
        raise WorkspaceError(
            f"Missing dependency: {exc.name}",
            exit_code=EXIT_RUNTIME_OR_USAGE,
            hint="Install ocr-bench and its dependencies.",
            remediation_command="ocr-bench doctor --json",
        ) from exc
    data = {"python": sys.version.split()[0], "dependencies": deps}
    if judge_url is not None:
        if not judge_url.strip():
            raise WorkspaceError(
                "Expected a non-empty --judge-url.", exit_code=EXIT_RUNTIME_OR_USAGE
            )
        try:
            response = httpx.head(judge_url, timeout=5.0)
            if response.status_code in (404, 405):
                response = httpx.get(judge_url.rstrip("/") + "/models", timeout=5.0)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise WorkspaceError(
                "Could not reach --judge-url.",
                hint="Check the URL and network.",
                remediation_command="ocr-bench doctor --help",
                details={"reachable": False, "usable": False},
                exit_code=EXIT_RUNTIME_OR_USAGE,
            ) from exc
        status = response.status_code
        if not 200 <= status < 300:
            raise WorkspaceError(
                f"Judge reachable but not usable (HTTP {status}).",
                details={"reachable": True, "usable": False, "judge_http_status": status},
                hint="Check the judge endpoint, credentials and service health.",
                remediation_command="ocr-bench doctor --help",
                exit_code=EXIT_RUNTIME_OR_USAGE,
            )
        data.update(judge_http_status=status, reachable=True, usable=True)
    return data


SPLIT_POLICIES = ["document-disjoint", "none"]
PRODUCER_KINDS = ["byo", "organizer"]
GT_SCOPES = ["all-text", "body-text", "diplomatic"]
OUTPUT_STATUSES = ["empty", "error", "ok", "timeout", "truncated"]
COMMITMENT_SCHEME = "sha256-salted-v1"


def _field(
    kind: str = "string",
    *,
    optional: bool = False,
    nullable: bool = False,
    enum: list[str] | None = None,
) -> dict[str, Any]:
    field = {"type": kind, "required": not optional, "nullable": nullable or optional}
    if enum is not None:
        field["enum"] = enum
    return field


def _fields(names: str, kind: str = "string", **kwargs: Any) -> dict[str, Any]:
    return {name: _field(kind, **kwargs) for name in names.split()}


_JUDGE_FIELDS = {
    **_fields("epoch_id criteria prompt_hash"),
    "judge_models": _field("list[string]"),
    **_fields("preprocessing_version max_ocr_text_len judge_image_dim", "int64"),
    "spread_image_dim": _field("int64", nullable=True),
    "reasoning_effort": _field(nullable=True),
    "both_orders": _field("bool"),
    "failure_policy": _field(),
}
_JUDGE_EXAMPLE = {
    "epoch_id": "e1",
    "judge_models": ["judge"],
    "criteria": "default",
    "prompt_hash": "abc",
    "preprocessing_version": 3,
    "max_ocr_text_len": 8000,
    "judge_image_dim": 1536,
    "spread_image_dim": None,
    "reasoning_effort": None,
    "both_orders": True,
    "failure_policy": "exclude",
}
_CREATED_AT = "2026-01-01T00:00:00Z"


def _board_rows(lane: str, slices: bool) -> dict[str, Any]:
    metrics = "coverage loop_rate truncation_rate error_rate "
    statuses = ["ranked", "below_min_coverage", "failed"]
    if lane == "gt":
        metrics += (
            "cer_all cer_all_ci_low cer_all_ci_high med_cer bwer content_recall "
            "digit_recall blank_hallucination_rate"
        )
    elif lane == "rules":
        metrics += "pass_rate pass_rate_ci_low pass_rate_ci_high"
    else:
        metrics += "rating ci_low ci_high wins losses ties"
        statuses += ["separated_top", "separated_bottom"]
    fields = {
        "model_name": _field(),
        "model_id": _field(nullable=True),
        "producer_kind": _field(enum=PRODUCER_KINDS),
        **_fields("n_pages n_documents", "int64"),
        **_fields(metrics, "float64", nullable=True),
        "status": _field(enum=statuses),
    }
    example = {
        "model_name": "demo",
        "model_id": None,
        "producer_kind": "byo",
        "n_pages": 1,
        "n_documents": 1,
        **dict.fromkeys(metrics.split(), 0.0),
        "coverage": 1.0,
        "status": "ranked",
    }
    if lane == "rules":
        fields.update(_fields("n_checks n_passed", "int64"))
        fields["pass_rate_by_category"] = {**_field("object"), "values": _field("float64")}
        example.update(n_checks=1, n_passed=0, pass_rate_by_category={"hygiene": 0.0})
    if lane == "elo":
        fields.update(_fields("rank_low rank_high", "int64", nullable=True))
        example.update(rank_low=1, rank_high=1)
    if slices:
        fields.update(slice_column=_field(), slice_value=_field(nullable=True))
        example.update(slice_column="language", slice_value="en")
    return {"fields": fields, "example": example}


SCHEMAS: dict[str, dict[str, Any]] = {
    "pages": {
        "fields": {
            **_fields("page_id document_id split image_relpath image_sha256"),
            **_fields("width height", "int64"),
            "render_dpi": _field("int64", optional=True),
            "is_blank": _field("bool", optional=True),
        },
        "slice_columns": {
            **_field("list[string]"),
            "description": "Names of nullable string columns in the pages table.",
            "value_field": _field(nullable=True),
        },
        "split_policy": _field(enum=SPLIT_POLICIES),
        "example": {
            "page_id": "p1",
            "document_id": "d1",
            "split": "public_dev",
            "image_relpath": "d1/p1.png",
            "image_sha256": "a" * 64,
            "width": 800,
            "height": 1200,
        },
    },
    "gt": {
        "fields": {
            **_fields("page_id gt_text gt_version"),
            "gt_scope": _field(enum=GT_SCOPES),
            "source_license": _field(optional=True),
        },
        "example": {
            "page_id": "p1",
            "gt_text": "Hello",
            "gt_scope": "all-text",
            "gt_version": "v1",
        },
    },
    "rules": {
        "fields": {
            **_fields("rule_id page_id"),
            "rule_type": _field(
                enum=[
                    "present",
                    "absent",
                    "order",
                    "max_occurrences",
                    "blank_expect_empty",
                    "length_range",
                ]
            ),
            **_fields("params_json category"),
            "severity": {**_field(enum=["hard", "soft"]), "default": "hard"},
        },
        "example": {
            "rule_id": "r1",
            "page_id": "p1",
            "rule_type": "present",
            "params_json": '{"pattern":"Hello"}',
            "category": "hygiene",
            "severity": "hard",
        },
    },
    "outputs": {
        "fields": {
            **_fields("page_id raw_text"),
            "status": _field(enum=OUTPUT_STATUSES),
            "finish_reason": _field(optional=True),
            "blocks_json": _field(optional=True),
            **_fields("input_tokens output_tokens", "int64", optional=True),
        },
        "example": {"page_id": "p1", "raw_text": "Hello", "status": "ok"},
        "manifest": {
            "fields": {
                **_fields("snapshot_id output_run_id model_name content_sha256 created_at"),
                **_fields("model_id model_sha recipe_url recipe_sha", nullable=True),
                "producer_kind": _field(enum=PRODUCER_KINDS),
                "row_count": _field("int64"),
                "status_counts": _field("object"),
                "extra": _field("object", optional=True),
            },
            "example": {
                "snapshot_id": "a" * 64,
                "output_run_id": "demo",
                "model_name": "demo",
                "model_id": None,
                "model_sha": None,
                "recipe_url": None,
                "recipe_sha": None,
                "producer_kind": "byo",
                "content_sha256": "b" * 64,
                "row_count": 1,
                "status_counts": {"ok": 1},
                "created_at": _CREATED_AT,
            },
        },
    },
    "votes": {
        "fields": {
            **_fields("page_id output_run_a output_run_b judge_model reason"),
            "shown_first": _field(enum=["A", "B", ""]),
            "winner": _field(enum=["A", "B", "tie"]),
            "finish_reason": _field(nullable=True),
            **_fields("truncated_a truncated_b is_auto_tie", "bool"),
        },
        "example": {
            "page_id": "p1",
            "output_run_a": "a",
            "output_run_b": "b",
            "judge_model": "judge",
            "reason": "More accurate",
            "shown_first": "A",
            "winner": "A",
            "finish_reason": "stop",
            "truncated_a": False,
            "truncated_b": False,
            "is_auto_tie": False,
        },
        "epoch": {
            "fields": {
                **_JUDGE_FIELDS,
                **_fields("snapshot_id judge_slug created_at"),
                "output_digests": _field("object"),
                "split": _field(optional=True),
                **_fields("min_chars max_tokens seed", "int64", optional=True),
                "normalize": _field("bool", optional=True),
                "judge_spec_hashes": _field("list[string]", optional=True),
            },
            "example": {
                **_JUDGE_EXAMPLE,
                "output_digests": {},
                "snapshot_id": "a" * 64,
                "judge_slug": "judge",
                "created_at": _CREATED_AT,
            },
        },
    },
    "board": {
        "board.json": {
            "fields": {
                "schema_version": {**_field("int64"), "const": 2},
                **_fields("alias board_repo split ocr_bench_version created_at"),
                "commitment": {**_field(), "pattern": "^[0-9a-f]{64}$"},
                "commitment_scheme": _field(enum=[COMMITMENT_SCHEME]),
                "split_policy": _field(enum=SPLIT_POLICIES),
                "lanes": {**_field("list[string]"), "items": _field(enum=["gt", "rules", "judge"])},
                **_fields("n_pages n_documents", "int64"),
                "slice_columns": _field("list[string]"),
                "gt_settings": {
                    **_field("object", nullable=True),
                    "fields": {
                        "gt_scope": _field(enum=GT_SCOPES),
                        **_fields("gt_version bootstrap_unit normalize normalize_version"),
                        "min_coverage": _field("float64"),
                        "n_bootstrap": _field("int64"),
                    },
                },
                "rules_settings": {
                    **_field("object", nullable=True),
                    "fields": {
                        **_fields("normalize_version bootstrap_unit"),
                        **_fields("rule_count n_bootstrap", "int64"),
                        "include_hygiene": _field("bool"),
                        "min_coverage": _field("float64"),
                    },
                },
                "judge_settings": {
                    **_field("object", nullable=True),
                    "fields": {
                        **_JUDGE_FIELDS,
                        **_fields("unique_pairs both_order_pairs", "int64"),
                        **_fields(
                            "order_consistency hard_flip_rate first_shown_win_rate",
                            "float64",
                            nullable=True,
                        ),
                        "bootstrap_unit": _field(),
                        "n_bootstrap": _field("int64"),
                        "min_coverage": _field("float64"),
                    },
                },
            },
            "example": {
                "schema_version": 2,
                "alias": "demo",
                "board_repo": "demo/board",
                "commitment": "a" * 64,
                "commitment_scheme": COMMITMENT_SCHEME,
                "split": "public_dev",
                "split_policy": "document-disjoint",
                "lanes": ["gt"],
                "n_pages": 1,
                "n_documents": 1,
                "slice_columns": [],
                "gt_settings": {
                    "gt_scope": "all-text",
                    "gt_version": "v1",
                    "normalize": "reading",
                    "normalize_version": "v1",
                    "min_coverage": 0.9,
                    "bootstrap_unit": "document",
                    "n_bootstrap": 1000,
                },
                "rules_settings": None,
                "judge_settings": None,
                "ocr_bench_version": "0.1.0",
                "created_at": _CREATED_AT,
            },
        },
        **{
            f"{lane}_{scope}.jsonl": _board_rows(lane, scope == "slices")
            for lane in ("gt", "rules", "elo")
            for scope in ("overall", "slices")
        },
    },
}
