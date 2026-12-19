"""CLI entrypoint for ocr-bench."""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import shlex
import sys
from pathlib import Path
from typing import NoReturn

import httpx
from huggingface_hub import errors as hub_errors
from openai import OpenAIError

from ocr_bench.agent_io import (
    EXIT_PARTIAL,
    EXIT_RUNTIME_OR_USAGE,
    OUTPUT_FORMATS,
    PRODUCER_KINDS,
    SCHEMAS,
    SPLIT_POLICIES,
    NextStep,
    WorkspaceError,
    check_environment,
    detect_agent_env,
    emit_human_hints,
    emit_human_success,
    emit_json_error,
    emit_json_success,
    emit_quiet_success,
    print_evaluation,
    resolve_format_from_argv,
)
from ocr_bench.backends import DEFAULT_JUDGE, DEFAULT_MAX_TOKENS, REASONING_EFFORT_CHOICES
from ocr_bench.elo import DEFAULT_FAILURE_POLICY, FailurePolicy
from ocr_bench.judge import (
    CRITERIA_PROFILES,
    DEFAULT_CRITERIA,
    DEFAULT_MIN_CHARS,
    MAX_IMAGE_DIM,
    MAX_OCR_TEXT_LENGTH,
)
from ocr_bench.workspace import BucketWorkspaceStore, Workspace, open_store, read_input


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer (>= 1), got {ivalue}")
    return ivalue


def _non_negative_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {ivalue}")
    return ivalue


def _coverage(value: str) -> float:
    threshold = float(value)
    if not 0 <= threshold <= 1:
        raise argparse.ArgumentTypeError("--min-coverage must be between 0 and 1")
    return threshold


_PRIVATE_ARGUMENT = re.compile(
    r"https?://\S+"
    r"|(?<!\S)--?(?:api[-_]?key|access[-_]?token|hf[-_]?token|token|secret|password|auth)\s+\S+"
    r"|[A-Za-z0-9_.-]*(?:token|api[-_]?key|access[-_]?token|secret|password|auth|sig)=\S+"
    r"|bearer\s+\S+"
    r"|hf_[a-z0-9]+",
    re.IGNORECASE,
)


_KNOWN_COMMANDS = frozenset(
    {
        "init",
        "add-output",
        "inspect",
        "schema",
        "doctor",
        "audit",
        "score",
        "rules",
        "judge",
        "share",
    }
)


def _positional_preview(argv: list[str]) -> tuple[str, str | None]:
    """Extract redacted command and workspace only when unambiguous (never option values)."""
    command: str | None = None
    workspace: str | None = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            break
        if arg == "--json" or arg.startswith("--format="):
            i += 1
            continue
        if arg == "--format":
            i += 2
            continue
        if arg.startswith("-"):
            # An unknown option may take a following value (e.g. --api-key SECRET);
            # stop extracting positionals rather than risking leaking an option value.
            break
        if command is None:
            command = _PRIVATE_ARGUMENT.sub("<redacted>", arg)
            if arg not in _KNOWN_COMMANDS:
                # Unknown command: next non-flag token is still safe only if no option intervened.
                pass
        elif workspace is None and command != "schema":
            workspace = _PRIVATE_ARGUMENT.sub("<redacted>", arg)
            break
        i += 1
    return command or "ocr-bench", workspace


_SENSITIVE_OPT = re.compile(
    r"^--?(?:[a-z0-9_-]*(?:api[-_]?key|access[-_]?token|hf[-_]?token|token|secret|password|auth))$",
    re.IGNORECASE,
)


def _sensitive_argv_values(argv: list[str]) -> list[str]:
    """Collect values passed via sensitive-looking CLI flags for error redaction."""
    values: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            break
        if "=" in arg:
            opt, _, val = arg.partition("=")
            if _SENSITIVE_OPT.match(opt) and val:
                values.append(val)
            i += 1
            continue
        if _SENSITIVE_OPT.match(arg) and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            values.append(argv[i + 1])
            i += 2
            continue
        i += 1
    return sorted(set(values), key=len, reverse=True)


def _redact_cli_text(text: str, sensitive_values: list[str]) -> str:
    """Redact collected sensitive option values before generic regex patterns."""
    redacted = text
    for value in sensitive_values:
        if value:
            redacted = redacted.replace(value, "<redacted>")
    return _PRIVATE_ARGUMENT.sub("<redacted>", redacted)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse can quote private values before producing a namespace.
        sensitive = _sensitive_argv_values(sys.argv[1:])
        message = _redact_cli_text(message, sensitive)
        fmt = resolve_format_from_argv(sys.argv[1:])
        if fmt not in ("json", "agent"):
            super().error(message)
        command, workspace = _positional_preview(sys.argv[1:])
        command = _redact_cli_text(command, sensitive)
        if workspace is not None:
            workspace = _redact_cli_text(workspace, sensitive)
        emit_json_error(
            command,
            workspace,
            message,
            error_type="UsageError",
            hint="Check command options and required arguments.",
            remediation_command=f"{self.prog} --help",
        )
        self.exit(EXIT_RUNTIME_OR_USAGE)


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="ocr-bench",
        description="Evaluate OCR outputs in a private Bucket or local workspace.",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Workflow: init → add-output → audit → score | rules | judge → share\n"
            "Output: plain tables for humans; single JSON envelope auto-detected for agents\n"
            "(override with --format human|agent|json|quiet or --json).\n"
            "Exit codes: 0 success; 1 validation/gate refusal; 2 runtime/usage error;\n"
            "3 partial (budget reached or unresolved judge failures)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one JSON object on stdout (alias for --format json)",
    )
    parser.add_argument(
        "--format",
        choices=OUTPUT_FORMATS,
        default=None,
        help="Output format (default: agent when an agent env var is set, else human)",
    )
    sub = parser.add_subparsers(dest="command")

    def command(name: str, summary: str, example: str) -> argparse.ArgumentParser:
        cmd_parser = sub.add_parser(
            name,
            help=summary,
            description=summary,
            epilog=f"Example: ocr-bench {name} {example} --json",
            allow_abbrev=False,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        if name != "schema":
            cmd_parser.add_argument(
                "workspace",
                nargs="?" if name == "doctor" else None,
                help="Local directory or hf://buckets/namespace/bucket[/prefix]",
            )
        cmd_parser.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Emit one JSON object on stdout (alias for --format json)",
        )
        cmd_parser.add_argument(
            "--format",
            choices=OUTPUT_FORMATS,
            default=argparse.SUPPRESS,
            help="Output format (human, agent, json, quiet)",
        )
        return cmd_parser

    init = command("init", "Create a private OCR workspace snapshot", "./work --metadata pages.csv")
    init.add_argument(
        "--metadata", required=True, type=Path, help="Page metadata (.csv or .parquet)"
    )
    init.add_argument(
        "--images-dir",
        type=Path,
        help="Copy images and derive or verify image_sha256, width and height",
    )
    init.add_argument("--gt", type=Path, help="Optional ground truth (.csv or .parquet)")
    init.add_argument("--rules", type=Path, help="Private rules (.csv, .jsonl or .parquet)")
    init.add_argument("--slice-columns", nargs="+", default=[], metavar="COL")
    init.add_argument("--split-policy", choices=SPLIT_POLICIES, default="document-disjoint")

    add = command(
        "add-output",
        "Import a model output run",
        "./work --run-id demo --model-name demo --input outputs.jsonl",
    )
    add.add_argument("--run-id", required=True)
    add.add_argument("--model-name", required=True)
    add.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Outputs (.jsonl, .csv, .parquet or a directory of Parquet shards)",
    )
    for option in ("model-id", "model-sha", "recipe-url", "recipe-sha"):
        add.add_argument("--" + option)
    add.add_argument("--producer-kind", choices=PRODUCER_KINDS, default="byo")
    add.add_argument("--page-id-col", help="Page ID (default: page_id or id)")
    add.add_argument("--text-col", help="OCR text (default: raw_text, markdown or text)")
    add.add_argument("--status-col", help="Status (default: status, inferred if absent)")

    command("inspect", "Inspect workspace metadata without reading images or OCR text", "./work")
    schema = command("schema", "Show data contracts and example rows", "pages")
    schema.add_argument("schema", nargs="?", choices=[*SCHEMAS, "all"], default="all")
    doctor = command("doctor", "Check dependencies and optional workspace health", "./work")
    doctor.add_argument("--judge-url", help="Probe judge with HEAD and /models fallback (5 s each)")

    audit = command("audit", "Check coverage and output health", "./work --screen")
    score = command("score", "Score OCR against ground truth", "./work --split public_dev")
    rules = command("rules", "Check hygiene and authored rules", "./work --split public_dev")
    judge = command("judge", "Compare outputs with a VLM", "./work --max-comparisons 20 --dry-run")
    share = command(
        "share", "Publish a scores-only board", "./work me/board --alias books --lanes gt --dry-run"
    )
    for cmd in (audit, score, rules, judge, share):
        cmd.add_argument("--split", help="Required for multi-split workspaces")
        if cmd is not share:
            cmd.add_argument("--runs", nargs="+", metavar="RUN", help="Output IDs (default: all)")
        cmd.add_argument(
            "--min-coverage",
            type=_coverage,
            default=DEFAULT_FAILURE_POLICY.min_coverage,
            help="Minimum ranked coverage (default: 0.90; judge boards use epoch policy)",
        )
        if cmd is not audit:
            cmd.add_argument(
                "--n-bootstrap",
                type=_non_negative_int,
                default=1000,
                help="Document resamples (default: 1000; 0 disables intervals)",
            )
            cmd.add_argument("--seed", type=_non_negative_int, default=42)
    for cmd in (score, share):
        cmd.add_argument("--normalize", choices=("reading", "diplomatic", "raw"), default="reading")
    hygiene = rules.add_mutually_exclusive_group()
    hygiene.add_argument("--include-hygiene", action="store_true", default=True)
    hygiene.add_argument("--no-hygiene", dest="include_hygiene", action="store_false")
    share.add_argument("--no-hygiene", dest="include_hygiene", action="store_false")
    rules.add_argument("--rules-file", type=Path, help="Override stored rules for this evaluation")
    audit.add_argument("--screen", action="store_true", help="Compare peers (needs 3+ outputs)")
    for cmd in (audit, judge):
        cmd.add_argument("--judge-text-mode", choices=("normalized", "raw"), default="normalized")
        cmd.add_argument(
            "--max-ocr-text-len",
            type=_positive_int,
            default=MAX_OCR_TEXT_LENGTH,
            help=f"Per-output judge character cap (default: {MAX_OCR_TEXT_LENGTH})",
        )
    for cmd in (judge, share):
        cmd.add_argument("--epoch-id", help="Judge epoch ID (use a fresh ID for changed settings)")
        cmd.add_argument("--judge-slug", help="Judge name within the epoch")
    judge.add_argument("--dry-run", action="store_true", help="Plan without images or spend")
    judge.add_argument(
        "--model",
        action="append",
        dest="models",
        help=f"Repeat for a jury (default: OCR_BENCH_JUDGE or {DEFAULT_JUDGE})",
    )
    judge.add_argument("--criteria", choices=sorted(CRITERIA_PROFILES), default=DEFAULT_CRITERIA)
    judge.add_argument("--reasoning-effort", choices=REASONING_EFFORT_CHOICES)
    orders = judge.add_mutually_exclusive_group()
    orders.add_argument("--both-orders", action="store_true", default=True, help="Default")
    orders.add_argument("--single-order", dest="both_orders", action="store_false")
    judge.add_argument("--one-sided-failure", choices=("loss", "exclude"), default="loss")
    budget = judge.add_mutually_exclusive_group()
    budget.add_argument(
        "--max-comparisons",
        type=_positive_int,
        help="Scheduled calls per invocation (required for live runs unless --unlimited)",
    )
    budget.add_argument(
        "--unlimited",
        action="store_true",
        help="Explicitly allow an uncapped live judge invocation",
    )
    judge.add_argument(
        "--checkpoint-every",
        type=_non_negative_int,
        default=500,
        help="Append vote shards every N calls (default: 500; 0 disables periodic writes)",
    )
    judge.add_argument("--min-chars", type=_non_negative_int, default=DEFAULT_MIN_CHARS)
    judge.add_argument("--max-tokens", type=_positive_int, default=DEFAULT_MAX_TOKENS)
    judge.add_argument("--concurrency", type=_positive_int, default=8)
    judge.add_argument("--judge-image-dim", type=_positive_int, default=MAX_IMAGE_DIM)
    judge.add_argument("--spread-image-dim", type=_positive_int, help="Pixel cap for wide pages")

    share.add_argument("dest", help="Board dataset repo (namespace/name)")
    share.add_argument("--alias", required=True, help="Public collection name")
    share.add_argument("--lanes", nargs="+", choices=("gt", "rules", "judge"))
    share.add_argument("--dry-run", action="store_true", help="Write local files; do not push")
    share.add_argument(
        "--output-dir", type=Path, help="Dry-run folder (default: ocr-bench-share-<alias>)"
    )
    share.add_argument(
        "--public",
        action="store_true",
        help="Create public or allow updates to a public board (default: private)",
    )
    share.add_argument("--replace", action="store_true", help="Allow replacing another alias")
    share.add_argument(
        "--confirm-plan",
        metavar="SHA256",
        help="Reviewed plan_sha256 from `share --dry-run` (required when publishing)",
    )
    share.add_argument(
        "--allow-incomplete-judge",
        action="store_true",
        help="Allow sharing a native judge epoch that still has unjudged scheduled calls",
    )
    return parser


def _open_workspace(args: argparse.Namespace) -> Workspace | None:
    if getattr(args, "workspace", None) is None:
        return None
    store = open_store(args.workspace)
    if args.command == "init":
        pages = read_input(
            args.metadata,
            "pages",
            slices=args.slice_columns,
            derive_images=args.images_dir is not None,
        )
        return Workspace.create(
            store,
            pages,
            images_dir=args.images_dir,
            gt=read_input(args.gt, "gt") if args.gt else None,
            rules=read_input(args.rules, "rules") if args.rules else None,
            split_policy=args.split_policy,
            slice_columns=args.slice_columns,
        )
    if (
        args.command == "doctor"
        and isinstance(store, BucketWorkspaceStore)
        and not os.getenv("HF_TOKEN")
    ):
        raise WorkspaceError(
            "HF_TOKEN missing for bucket workspace.",
            hint="Set HF_TOKEN before checking the private bucket.",
            remediation_command=f"ocr-bench doctor {shlex.quote(args.workspace)} --json",
            exit_code=EXIT_RUNTIME_OR_USAGE,
        )
    return Workspace(store)


def _workspace_result(
    args: argparse.Namespace, workspace: Workspace | None, messages: list[str]
) -> tuple[dict, list[NextStep]]:
    if args.command == "schema":
        schemas = SCHEMAS if args.schema == "all" else {args.schema: SCHEMAS[args.schema]}
        return schemas, []
    if args.command == "doctor":
        data = check_environment(args.judge_url)
        if workspace is not None:
            if isinstance(workspace.store, BucketWorkspaceStore):
                data["has_hf_token"] = True
            data["workspace"] = workspace.inspect()
        return data, []
    assert workspace is not None
    path = shlex.quote(args.workspace)
    if args.command in ("init", "inspect"):
        report = workspace.inspect()
        n_outputs = len(report["outputs"])
        gt_by_split = report.get("gt_counts_by_split") or {}
        if n_outputs == 0:
            return report, [
                NextStep(
                    f"ocr-bench add-output {path} --run-id <run-id> --model-name <model-name> "
                    "--input <path> --json",
                    "Add model OCR outputs before auditing or scoring",
                )
            ]
        splits = sorted(report["split_counts"])
        gt_splits = [s for s in splits if gt_by_split.get(s, 0) > 0]
        target_split = gt_splits[0] if gt_splits else (splits[0] if splits else None)
        target = path
        if len(splits) > 1 and target_split is not None:
            target += " --split " + shlex.quote(target_split)
        steps: list[NextStep] = []
        if n_outputs == 1:
            steps.append(
                NextStep(
                    f"ocr-bench add-output {path} --run-id <run-id> --model-name <model-name> "
                    "--input <path> --json",
                    "Add at least one more output run to audit or compare models",
                )
            )
        else:
            screen_flag = " --screen" if n_outputs >= 3 else ""
            steps.append(
                NextStep(
                    f"ocr-bench audit {target}{screen_flag} --json",
                    "Review output coverage and health across runs",
                )
            )
        if target_split is not None and gt_by_split.get(target_split, 0) > 0:
            steps.append(
                NextStep(
                    f"ocr-bench score {target} --json",
                    "Score outputs against ground truth",
                )
            )
        steps.append(
            NextStep(f"ocr-bench rules {target} --json", "Check hygiene and authored rules")
        )
        return report, steps
    if args.command == "add-output":
        columns = {
            "page_id": args.page_id_col,
            "raw_text": args.text_col,
            "status": args.status_col,
        }
        if len({source or col for col, source in columns.items()}) != len(columns):
            raise WorkspaceError(
                "Expected distinct --page-id-col, --text-col and --status-col.",
                exit_code=EXIT_RUNTIME_OR_USAGE,
                remediation_command="ocr-bench add-output --help",
            )
        rename = {source: col for col, source in columns.items() if source is not None}
        manifest = workspace.add_output(
            args.run_id,
            read_input(args.input, "outputs", rename=rename, messages=messages),
            model_name=args.model_name,
            model_id=args.model_id,
            model_sha=args.model_sha,
            recipe_url=args.recipe_url,
            recipe_sha=args.recipe_sha,
            producer_kind=args.producer_kind,
            messages=messages,
        )
        return manifest, [NextStep(f"ocr-bench inspect {path} --json", "Check workspace metadata")]
    if args.command == "judge":
        return _judge_workspace(args, workspace, messages)
    if args.command == "share":
        return _share_workspace(args, workspace)
    return _evaluate_workspace(args, workspace, messages)


def _eligible_count(data: dict, messages: list[str]) -> int:
    eligible = 0
    for row in data["overall"]:
        if row["status"] in ("below_min_coverage", "failed"):
            messages.append(
                f"{row['output_run_id']}: {row['status']} (coverage {row['coverage']:.1%})."
            )
        else:
            eligible += 1
    return eligible


def _judge_workspace(
    args: argparse.Namespace, workspace: Workspace, messages: list[str]
) -> tuple[dict, list[NextStep]]:
    from ocr_bench.workspace_judge import (
        _with_models,
        plan_workspace_judge,
        run_workspace_judge,
    )

    if not args.dry_run and args.max_comparisons is None and not args.unlimited:
        preview_argv = ["ocr-bench", "judge", args.workspace]
        if args.split:
            preview_argv.extend(["--split", args.split])
        if args.runs:
            preview_argv.extend(["--runs", *args.runs])
        if args.epoch_id:
            preview_argv.extend(["--epoch-id", args.epoch_id])
        if args.judge_slug:
            preview_argv.extend(["--judge-slug", args.judge_slug])
        preview_argv.extend(
            [
                "--criteria",
                args.criteria,
                "--both-orders" if args.both_orders else "--single-order",
                "--judge-text-mode",
                args.judge_text_mode,
                "--one-sided-failure",
                args.one_sided_failure,
                "--max-ocr-text-len",
                str(args.max_ocr_text_len),
                "--judge-image-dim",
                str(args.judge_image_dim),
                "--min-chars",
                str(args.min_chars),
                "--max-tokens",
                str(args.max_tokens),
                "--concurrency",
                str(args.concurrency),
                "--checkpoint-every",
                str(args.checkpoint_every),
                "--min-coverage",
                str(args.min_coverage),
                "--n-bootstrap",
                str(args.n_bootstrap),
                "--seed",
                str(args.seed),
            ]
        )
        if args.spread_image_dim is not None:
            preview_argv.extend(["--spread-image-dim", str(args.spread_image_dim)])
        if args.reasoning_effort is not None:
            preview_argv.extend(["--reasoning-effort", args.reasoning_effort])
        preview_argv.append("--dry-run")
        remedy = (
            _with_models(preview_argv, args.models) if args.models else shlex.join(preview_argv)
        ) + " --json"
        raise WorkspaceError(
            "Live judge runs require an explicit budget: pass --max-comparisons N or --unlimited.",
            hint="Preview calls and image disclosure with --dry-run first, then pass "
            "--max-comparisons N (or --unlimited) explicitly.",
            remediation_command=remedy,
            exit_code=EXIT_RUNTIME_OR_USAGE,
        )
    judge = plan_workspace_judge if args.dry_run else run_workspace_judge
    data = judge(
        workspace,
        split=args.split,
        runs=args.runs,
        epoch_id=args.epoch_id or "default",
        judge_slug=args.judge_slug or "default",
        judge_models=args.models,
        criteria=args.criteria,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
        both_orders=args.both_orders,
        max_tokens=args.max_tokens,
        max_ocr_text_len=args.max_ocr_text_len,
        judge_image_dim=args.judge_image_dim,
        spread_image_dim=args.spread_image_dim,
        min_chars=args.min_chars,
        concurrency=args.concurrency,
        reasoning_effort=args.reasoning_effort,
        normalize=args.judge_text_mode == "normalized",
        max_comparisons=args.max_comparisons,
        checkpoint_every=args.checkpoint_every,
        failure_policy=FailurePolicy(args.min_coverage, args.one_sided_failure),
    )
    if args.dry_run:
        if not data["eligible_for_ranking"]:
            messages.append(
                f"Only {len(data['eligible_runs'])} run(s) meet --min-coverage "
                f"({args.min_coverage:.0%}); live judge requires at least 2."
            )
            return data, [
                NextStep(
                    shlex.join(
                        ["ocr-bench", "audit", args.workspace, "--split", data["split"], "--json"]
                    ),
                    "Check coverage gaps or adjust --min-coverage before judging",
                )
            ]
        return data, [
            NextStep(data["run_command"], "Confirm image disclosure and call budget before running")
        ]
    _eligible_count(data, messages)
    if data["status"] == "partial":
        return data, [
            NextStep(
                data["resume_command"],
                "Confirm another invocation's budget before retrying remaining votes",
            )
        ]
    return data, [
        NextStep(
            shlex.join(["ocr-bench", "inspect", args.workspace, "--json"]),
            "Review the completed epoch before sharing",
        )
    ]


def _share_workspace(args: argparse.Namespace, workspace: Workspace) -> tuple[dict, list[NextStep]]:
    from ocr_bench.workspace_share import (
        plan_workspace_share,
        push_workspace_share,
        write_share_dry_run,
    )

    if args.output_dir and not args.dry_run:
        raise WorkspaceError(
            "--output-dir requires --dry-run.",
            remediation_command="ocr-bench share --help",
            exit_code=EXIT_RUNTIME_OR_USAGE,
        )
    if args.confirm_plan and args.dry_run:
        raise WorkspaceError(
            "--confirm-plan cannot be combined with --dry-run.",
            remediation_command="ocr-bench share --help",
            exit_code=EXIT_RUNTIME_OR_USAGE,
        )
    if not args.dry_run and not args.confirm_plan:
        preview_argv = [
            "ocr-bench",
            "share",
            args.workspace,
            args.dest,
            "--alias",
            args.alias,
        ]
        if args.split:
            preview_argv.extend(["--split", args.split])
        if args.lanes:
            preview_argv.extend(["--lanes", *args.lanes])
        if args.epoch_id:
            preview_argv.extend(["--epoch-id", args.epoch_id])
        if args.judge_slug:
            preview_argv.extend(["--judge-slug", args.judge_slug])
        if not args.include_hygiene:
            preview_argv.append("--no-hygiene")
        if args.allow_incomplete_judge:
            preview_argv.append("--allow-incomplete-judge")
        if args.public:
            preview_argv.append("--public")
        if args.replace:
            preview_argv.append("--replace")
        preview_argv.extend(["--dry-run", "--json"])
        raise WorkspaceError(
            "Publishing requires --confirm-plan <plan_sha256> from a reviewed --dry-run preview.",
            hint="Run --dry-run with the exact intended flags first, inspect the generated "
            "files, then re-run with --confirm-plan <plan_sha256>.",
            remediation_command=shlex.join(preview_argv),
            exit_code=EXIT_RUNTIME_OR_USAGE,
        )
    plan = plan_workspace_share(
        workspace,
        board_repo=args.dest,
        alias=args.alias,
        split=args.split,
        lanes=args.lanes,
        epoch_id=args.epoch_id,
        judge_slug=args.judge_slug,
        normalize=args.normalize,
        include_hygiene=args.include_hygiene,
        min_coverage=args.min_coverage,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        public=args.public,
        replace=args.replace,
        allow_incomplete_judge=args.allow_incomplete_judge,
    )
    data = {
        **plan.board,
        "plan_sha256": plan.plan_sha256,
        "files": sorted(plan.files),
        "public": args.public,
        "privacy_disclosure": "Only metrics, settings, models, categories and slice labels "
        "are shared. No images, OCR text, authored rules or judge reasons are sent.",
    }
    if args.dry_run:
        slug = "".join(c if c.isalnum() or c in "._-" else "-" for c in plan.alias).strip(".")
        directory = Path(args.output_dir or f"ocr-bench-share-{slug or 'board'}")
        write_share_dry_run(plan, directory, replace=args.replace)
        data["output_dir"] = str(directory)
        argv = ["ocr-bench", "share", args.workspace, args.dest, "--alias", plan.alias]
        argv.extend(["--split", plan.board["split"], "--lanes", *plan.board["lanes"]])
        for name in ("normalize", "seed", "min_coverage", "n_bootstrap"):
            argv.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])
        if plan.board["judge_settings"]:
            argv.extend(["--epoch-id", plan.board["judge_settings"]["epoch_id"]])
        if args.judge_slug:
            argv.extend(["--judge-slug", args.judge_slug])
        if not args.include_hygiene:
            argv.append("--no-hygiene")
        if args.allow_incomplete_judge:
            argv.append("--allow-incomplete-judge")
        if args.public:
            argv.append("--public")
        if args.replace:
            argv.append("--replace")
        argv.extend(["--confirm-plan", plan.plan_sha256, "--json"])
        return data, [NextStep(shlex.join(argv), "Review labels and visibility before publishing")]
    result = push_workspace_share(
        plan,
        public=args.public,
        replace=args.replace,
        expected_plan_sha256=args.confirm_plan,
    )
    data.update(created=result.created, public=not result.private)
    return data, []


def _evaluate_workspace(
    args: argparse.Namespace, workspace: Workspace, messages: list[str]
) -> tuple[dict, list[NextStep]]:
    from ocr_bench.rules import evaluate_rules
    from ocr_bench.score import audit_workspace, score_workspace

    if args.command == "audit":
        data = audit_workspace(
            workspace,
            split=args.split,
            runs=args.runs,
            min_coverage=args.min_coverage,
            screen=args.screen,
            max_ocr_text_len=args.max_ocr_text_len,
            normalize=args.judge_text_mode == "normalized",
        )
    else:
        options = dict(
            split=args.split,
            runs=args.runs,
            min_coverage=args.min_coverage,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
        if args.command == "score":
            data = score_workspace(workspace, normalize=args.normalize, **options)
        else:
            data = evaluate_rules(
                workspace,
                rules_file=args.rules_file,
                include_hygiene=args.include_hygiene,
                **options,
            )
    messages.extend(data.pop("warnings", []))
    ranked = _eligible_count(data, messages)
    path = shlex.quote(args.workspace)
    required = 2 if args.command == "audit" else 1
    if ranked < required:
        raise WorkspaceError(
            f"{args.command} requires at least {required} rankable run(s); found {ranked}.",
            hint=(
                f"Provide at least two runs with coverage >= {args.min_coverage:.2f} "
                "or adjust --min-coverage."
                if args.command == "audit"
                else "Inspect the imported runs and add outputs with sufficient coverage."
            ),
            remediation_command=f"ocr-bench inspect {path} --json",
            details={**data, "warnings": messages},
        )
    target = f"{path} --split {shlex.quote(data['split'])}"
    if args.runs:
        target += " --runs " + shlex.join(args.runs)
    has_gt = workspace.has_gt_for_split(data["split"])
    steps: list[NextStep] = []
    if args.command == "audit":
        if has_gt:
            steps.append(
                NextStep(f"ocr-bench score {target} --json", "Score outputs against ground truth")
            )
        steps.append(
            NextStep(f"ocr-bench rules {target} --json", "Check hygiene and authored rules")
        )
        if ranked >= 2:
            steps.append(
                NextStep(
                    f"ocr-bench judge {target} --dry-run --json",
                    "Preview pairwise VLM judge schedule and disclosure",
                )
            )
    elif args.command == "score":
        steps.append(
            NextStep(f"ocr-bench rules {target} --json", "Check hygiene and authored rules")
        )
        if ranked >= 2:
            steps.append(
                NextStep(
                    f"ocr-bench judge {target} --dry-run --json",
                    "Preview pairwise VLM judge schedule and disclosure",
                )
            )
    else:  # rules
        if has_gt:
            steps.append(
                NextStep(f"ocr-bench score {target} --json", "Score outputs against ground truth")
            )
        if ranked >= 2:
            steps.append(
                NextStep(
                    f"ocr-bench judge {target} --dry-run --json",
                    "Preview pairwise VLM judge schedule and disclosure",
                )
            )
        elif not steps:
            steps.append(
                NextStep(
                    f"ocr-bench inspect {path} --json",
                    "Inspect workspace before adding outputs or sharing",
                )
            )
    return data, steps


_BUCKET_ERRORS = (
    httpx.HTTPError,
    httpx.InvalidURL,
    hub_errors.HfHubHTTPError,
    getattr(hub_errors, "XetAuthorizationError", hub_errors.HfHubHTTPError),
    getattr(hub_errors, "XetRefreshTokenError", hub_errors.HfHubHTTPError),
)


def _strip_json_flag(command: str) -> str:
    """Remove trailing --json when printing human-mode hints without altering shell quoting."""
    return command.removesuffix(" --json")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    explicit_fmt = getattr(args, "format", None)
    if args.json and explicit_fmt is not None and explicit_fmt != "json":
        parser.error(f"Cannot combine --json with --format {explicit_fmt}.")
    output_format = (
        "json" if args.json else (explicit_fmt or ("agent" if detect_agent_env() else "human"))
    )
    structured = output_format in ("json", "agent")
    if args.command is None:
        if structured:
            parser.error("Expected a command.")
        parser.print_help()
        return

    path = getattr(args, "workspace", None)
    workspace = None
    messages: list[str] = []
    try:
        with (
            contextlib.redirect_stdout(sys.stderr)
            if structured or output_format == "quiet"
            else contextlib.nullcontext()
        ):
            workspace = _open_workspace(args)
            data, steps = _workspace_result(args, workspace, messages)
    except WorkspaceError as exc:
        error = exc
    except _BUCKET_ERRORS as exc:
        error = WorkspaceError(
            f"Bucket request failed ({type(exc).__name__}).",
            exit_code=EXIT_RUNTIME_OR_USAGE,
            hint="Check bucket access, authentication and network connectivity.",
            remediation_command="ocr-bench doctor --json",
        )
    except (OSError, ValueError, RuntimeError, OpenAIError) as exc:
        error = WorkspaceError(
            str(exc),
            exit_code=EXIT_RUNTIME_OR_USAGE,
            hint="Check input paths, permissions and bucket access.",
            remediation_command=f"ocr-bench {args.command} --help",
        )
    else:
        if workspace is not None:
            path, data, messages = workspace.redact([path, data, messages])
            steps = [NextStep(workspace.redact(step.command), step.reason) for step in steps]
        status = "partial" if data.get("status") == "partial" else "ok"
        if structured:
            emit_json_success(
                args.command, path, data, warnings=messages, next_steps=steps, status=status
            )
        elif output_format == "quiet":
            emit_quiet_success(args.command, data)
        else:
            human_steps = [NextStep(_strip_json_flag(step.command), step.reason) for step in steps]
            emit_human_success(args.command, data, messages, human_steps, status)
        if status == "partial":
            sys.exit(EXIT_PARTIAL)
        return
    if workspace is not None:
        workspace.redact_error(error)
        path = workspace.redact(path)
    if structured:
        emit_json_error(args.command, path, error)
    elif output_format == "quiet":
        print(f"Error: {error.message}", file=sys.stderr)
    else:
        if "overall" in error.details and args.command in ("audit", "score", "rules"):
            print_evaluation(args.command, error.details)
            sys.stdout.flush()
        print(f"Error: {error.message}", file=sys.stderr)
        if error.remediation_command:
            emit_human_hints(
                [
                    NextStep(
                        _strip_json_flag(error.remediation_command),
                        error.hint or "Review options",
                    )
                ]
            )
    sys.exit(error.exit_code)


if __name__ == "__main__":
    main()
