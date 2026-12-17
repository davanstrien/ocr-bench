"""CLI entrypoint for ocr-bench."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import httpx
import structlog
from datasets.exceptions import DatasetsError
from huggingface_hub import errors as hub_errors
from openai import OpenAIError
from rich.console import Console
from rich.table import Table
from rich.text import Text

from ocr_bench import __version__
from ocr_bench.agent_io import (
    EXIT_PARTIAL,
    EXIT_RUNTIME_OR_USAGE,
    PRODUCER_KINDS,
    SCHEMAS,
    SPLIT_POLICIES,
    NextStep,
    WorkspaceError,
    emit_human_hints,
    emit_json_error,
    emit_json_success,
)
from ocr_bench.backends import (
    DEFAULT_JUDGE,
    DEFAULT_MAX_TOKENS,
    REASONING_EFFORT_CHOICES,
    FatalJudgeError,
    JudgeBackend,
    default_judge_spec,
    parse_judge_spec,
)
from ocr_bench.dataset import (
    DatasetError,
    discover_configs,
    discover_pr_configs,
    evaluation_input_fingerprints,
    load_config_dataset,
    load_flat_dataset,
    require_dataset_repo,
)
from ocr_bench.elo import (
    DEFAULT_FAILURE_POLICY,
    VALID_WINNERS,
    ComparisonResult,
    FailurePolicy,
    Leaderboard,
    ShownFirst,
    Winner,
    _unswap_winner,
    compute_elo,
    compute_order_bias_diagnostics,
    rankings_resolved,
)
from ocr_bench.integrity import (
    SENTINEL_FLAG_RATE,
    ModelCoverage,
    audit_repo,
    compute_model_stats,
    failed_output_counts,
    model_coverage,
    suggest_text_cap,
    truncation_exposure,
)
from ocr_bench.judge import (
    CRITERIA_PROFILES,
    DEFAULT_CRITERIA,
    DEFAULT_MIN_CHARS,
    MAX_IMAGE_DIM,
    MAX_OCR_TEXT_LENGTH,
    Comparison,
    _normalize_pair,
    build_comparisons,
    display_swapped,
    judging_order,
    prompt_hash,
    sample_indices,
    validate_prompt_template,
)
from ocr_bench.publish import (
    PREPROCESSING_VERSION,
    EvalMetadata,
    ensure_dataset_repo,
    evaluation_provenance_hash,
    hash_judge_specs,
    load_existing_comparisons,
    load_existing_metadata,
    publish_checkpoint,
    publish_results,
)
from ocr_bench.screen import ScreenReport
from ocr_bench.workspace import BucketWorkspaceStore, Workspace, open_store, read_input

if TYPE_CHECKING:
    from ocr_bench.run import JobRun

logger = structlog.get_logger()
console = Console()


def _positive_int(value: str) -> int:
    """argparse type: integer >= 1 (rejects 0 and negatives)."""
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer (>= 1), got {ivalue}")
    return ivalue


def _non_negative_int(value: str) -> int:
    """argparse type: integer >= 0 (rejects negatives)."""
    ivalue = int(value)
    if ivalue < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {ivalue}")
    return ivalue


_WORKSPACE_COMMANDS = ("init", "add-output", "inspect", "schema", "doctor", "score", "rules")


def _coverage(value: str) -> float:
    threshold = float(value)
    if not 0 <= threshold <= 1:
        raise argparse.ArgumentTypeError("--min-coverage must be between 0 and 1")
    return threshold


class _AuditSplit(argparse.Action):
    """Distinguish an explicit --split train from the legacy dataset default."""

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.split = values
        namespace.explicit_split = True


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse can reject a command before it produces a Namespace.
        argv = [arg for arg in sys.argv[1:] if arg != "--json"]
        if "--json" in sys.argv and (
            sys.argv[1] == "--json"
            or (argv and argv[0] in (*_WORKSPACE_COMMANDS, "audit", "judge", "share"))
        ):
            command = argv[0] if argv else "ocr-bench"
            workspace = (
                argv[1]
                if command != "schema" and len(argv) > 1 and not argv[1].startswith("-")
                else None
            )
            emit_json_error(
                command,
                workspace,
                message,
                error_type="UsageError",
                hint="Check command options and required arguments.",
                remediation_command=f"ocr-bench {command} --help",
            )
            self.exit(EXIT_RUNTIME_OR_USAGE)
        super().error(message)


def _workspace_parsers(sub: argparse._SubParsersAction) -> None:
    def command(name: str, summary: str, example: str) -> argparse.ArgumentParser:
        parser = sub.add_parser(
            name,
            help=summary,
            description=summary,
            epilog=f"Example: ocr-bench {name} {example} --json",
            allow_abbrev=False,
        )
        if name != "schema":
            parser.add_argument(
                "workspace",
                nargs="?" if name == "doctor" else None,
                help="Local directory or hf://buckets/namespace/bucket[/prefix]",
            )
        parser.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Emit one JSON object on stdout",
        )
        return parser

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

    score = command("score", "Score OCR against ground truth", "./work --split public_dev")
    rules = command("rules", "Check hygiene and authored rules", "./work --split public_dev")
    for lane in (score, rules):
        lane.add_argument("--split", help="Required when the workspace has multiple splits")
        lane.add_argument("--runs", nargs="+", metavar="RUN", help="Output run IDs (default: all)")
        lane.add_argument(
            "--min-coverage",
            type=_coverage,
            default=DEFAULT_FAILURE_POLICY.min_coverage,
            help="Minimum ranked coverage (default: 0.90)",
        )
        lane.add_argument(
            "--n-bootstrap",
            type=_non_negative_int,
            default=1000,
            help="Document resamples (default: 1000; 0 disables intervals)",
        )
        lane.add_argument("--seed", type=_non_negative_int, default=42)
    score.add_argument("--normalize", choices=("reading", "diplomatic", "raw"), default="reading")
    rules.add_argument(
        "--rules-file", type=Path, help="Replace workspace rules (.csv, .jsonl, .parquet)"
    )
    hygiene = rules.add_mutually_exclusive_group()
    hygiene.add_argument(
        "--include-hygiene",
        action="store_true",
        default=True,
        help="Include built-in hygiene checks (default)",
    )
    hygiene.add_argument("--no-hygiene", dest="include_hygiene", action="store_false")

    command("inspect", "Inspect workspace metadata without reading images or OCR text", "./work")
    schema = command("schema", "Show data contracts and example rows", "pages")
    schema.add_argument("schema", nargs="?", choices=[*SCHEMAS, "all"], default="all")
    doctor = command("doctor", "Check dependencies and optional workspace health", "./work")
    doctor.add_argument("--judge-url", help="Probe judge with HEAD and /models fallback (5 s each)")


def _doctor(args: argparse.Namespace, workspace: Workspace | None) -> dict:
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
    if workspace is not None:
        if isinstance(workspace.store, BucketWorkspaceStore):
            data["has_hf_token"] = True
        data["workspace"] = workspace.inspect()
    if args.judge_url is not None:
        if not args.judge_url.strip():
            raise WorkspaceError(
                "Expected a non-empty --judge-url.", exit_code=EXIT_RUNTIME_OR_USAGE
            )
        try:
            response = httpx.head(args.judge_url, timeout=5.0)
            if response.status_code in (404, 405):
                response = httpx.get(args.judge_url.rstrip("/") + "/models", timeout=5.0)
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
        return _doctor(args, workspace), []
    assert workspace is not None
    path = shlex.quote(args.workspace)
    if args.command == "init":
        return workspace.inspect(), [
            NextStep(
                f"ocr-bench add-output {path} --run-id <run-id> --model-name <model-name> "
                "--input <path> --json",
                "Add model OCR outputs before auditing or scoring",
            )
        ]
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
    if args.command in ("audit", "score", "rules"):
        return _evaluate_workspace(args, workspace, messages)
    return workspace.inspect(), [
        NextStep(f"ocr-bench doctor {path} --json", "Check workspace health")
    ]


def _judge_workspace(
    args: argparse.Namespace, workspace: Workspace, messages: list[str]
) -> tuple[dict, list[NextStep]]:
    from ocr_bench.workspace_judge import plan_workspace_judge, run_workspace_judge

    if any(
        (
            args.configs,
            args.columns,
            args.from_prs,
            args.merge,
            args.criteria_file,
            args.max_samples,
            args.save_results,
            args.private,
            args.public,
            args.license,
            args.full_rejudge,
            args.no_publish,
            args.no_adaptive,
        )
    ):
        raise WorkspaceError(
            "Dataset-only options cannot be used for a workspace judge.",
            hint="Use --runs, --criteria, --split and a fresh --epoch-id for new settings.",
            remediation_command="ocr-bench judge --help",
            exit_code=EXIT_RUNTIME_OR_USAGE,
        )
    judge = plan_workspace_judge if args.dry_run else run_workspace_judge
    data = judge(
        workspace,
        split=args.split if getattr(args, "explicit_split", False) else None,
        runs=args.runs,
        epoch_id=args.epoch_id or "default",
        judge_slug=args.judge_slug or "default",
        judge_models=args.models,
        criteria=args.criteria or DEFAULT_CRITERIA,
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
        checkpoint_every=500 if args.checkpoint_every is None else args.checkpoint_every,
        failure_policy=FailurePolicy(args.min_coverage, args.one_sided_failure),
    )
    if args.dry_run:
        return data, [
            NextStep(data["run_command"], "Confirm image disclosure and call budget before running")
        ]
    eligible = 0
    for row in data["overall"]:
        if row["status"] in ("below_min_coverage", "failed"):
            messages.append(
                f"{row['output_run_id']}: {row['status']} (coverage {row['coverage']:.1%})."
            )
        else:
            eligible += 1
    if data["status"] == "partial":
        return data, [
            NextStep(
                data["resume_command"],
                "Confirm another invocation's budget before retrying remaining votes",
            )
        ]
    if eligible < 2:
        raise WorkspaceError(
            f"judge requires at least 2 runs meeting minimum coverage; found {eligible}.",
            hint="Check coverage before adding new runs and starting a new epoch.",
            remediation_command=shlex.join(
                ["ocr-bench", "audit", args.workspace, "--split", data["split"], "--json"]
            ),
            details={**data, "warnings": messages},
        )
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

    if args.slice_column or (args.output_dir and not args.dry_run):
        raise WorkspaceError(
            "Workspaces use configured slices; --output-dir requires --dry-run.",
            remediation_command="ocr-bench share --help",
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
    )
    data = {
        **plan.board,
        "files": sorted(plan.files),
        "public": args.public,
        "privacy_disclosure": "Only metrics, settings, models, categories and slice labels "
        "are shared. No images, OCR text, authored rules or judge reasons are sent.",
    }
    if args.dry_run:
        slug = "".join(c if c.isalnum() or c in "._-" else "-" for c in plan.alias).strip(".")
        directory = Path(args.output_dir or f"ocr-bench-share-{slug or 'board'}")
        write_share_dry_run(plan, directory)
        data["output_dir"] = str(directory)
        argv = [
            "ocr-bench",
            "share",
            args.workspace,
            args.dest,
            "--alias",
            plan.alias,
            "--split",
            plan.board["split"],
            "--lanes",
            *plan.board["lanes"],
            "--normalize",
            args.normalize,
            "--seed",
            str(args.seed),
            "--min-coverage",
            str(args.min_coverage),
            "--n-bootstrap",
            str(args.n_bootstrap),
            "--json",
        ]
        if plan.board["judge_settings"]:
            argv.extend(["--epoch-id", plan.board["judge_settings"]["epoch_id"]])
        if args.judge_slug:
            argv.extend(["--judge-slug", args.judge_slug])
        if not args.include_hygiene:
            argv.append("--no-hygiene")
        if args.public:
            argv.append("--public")
        if args.replace:
            argv.append("--replace")
        return data, [NextStep(shlex.join(argv), "Review labels and visibility before publishing")]
    result = push_workspace_share(plan, public=args.public, replace=args.replace)
    data.update(created=result.created, public=not result.private)
    return data, []


def _evaluate_workspace(
    args: argparse.Namespace, workspace: Workspace, messages: list[str]
) -> tuple[dict, list[NextStep]]:
    from ocr_bench.rules import evaluate_rules
    from ocr_bench.score import audit_workspace, score_workspace

    if args.command == "audit":
        if args.configs or args.columns or args.from_prs:
            raise WorkspaceError(
                "--configs, --columns and --from-prs apply only to Hub datasets.",
                hint="Select workspace outputs with --runs.",
                remediation_command="ocr-bench audit --help",
                exit_code=EXIT_RUNTIME_OR_USAGE,
            )
        data = audit_workspace(
            workspace,
            split=args.split if getattr(args, "explicit_split", False) else None,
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
    ranked = 0
    for row in data["overall"]:
        if row["status"] == "ranked":
            ranked += 1
        else:
            messages.append(
                f"{row['output_run_id']}: {row['status']} (coverage {row['coverage']:.1%})."
            )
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
    if args.command == "audit" or (args.command == "score" and ranked == 1):
        step = NextStep(f"ocr-bench rules {target} --json", "Check hygiene and authored rules")
    elif ranked == 1:
        step = NextStep(
            f"ocr-bench inspect {path} --json", "Review workspace runs and GT availability"
        )
    else:
        step = NextStep(f"ocr-bench audit {target} --screen --json", "Review output health")
    return data, [step]


def _print_evaluation(command: str, data: dict) -> None:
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
    console.print(table)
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


_BUCKET_ERRORS = (
    httpx.HTTPError,
    httpx.InvalidURL,
    hub_errors.HfHubHTTPError,
    getattr(hub_errors, "XetAuthorizationError", hub_errors.HfHubHTTPError),
    getattr(hub_errors, "XetRefreshTokenError", hub_errors.HfHubHTTPError),
)


def _cmd_workspace(args: argparse.Namespace) -> None:
    path = getattr(args, "workspace", None)
    workspace = None
    messages: list[str] = []
    try:
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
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
        if args.json:
            emit_json_success(
                args.command, path, data, warnings=messages, next_steps=steps, status=status
            )
        else:
            print(f"{args.command}: {status.upper()}")
            if args.command == "inspect":
                _print_inspect(data)
            elif args.command in ("score", "rules", "audit"):
                _print_evaluation(args.command, data)
            else:
                for key, value in data.items():
                    print(f"{key}: {json.dumps(value, indent=2, ensure_ascii=False)}")
            for warning in messages:
                print(f"Warning: {warning}", file=sys.stderr)
            emit_human_hints(steps)
        if status == "partial":
            sys.exit(EXIT_PARTIAL)
        return
    if workspace is not None:
        workspace.redact_error(error)
        path = workspace.redact(path)
    if args.json:
        emit_json_error(args.command, path, error)
    else:
        if "overall" in error.details and args.command in ("audit", "score", "rules"):
            _print_evaluation(args.command, error.details)
        print(f"Error: {error.message}", file=sys.stderr)
        if error.remediation_command:
            emit_human_hints([NextStep(error.remediation_command, error.hint or "Review options")])
    sys.exit(error.exit_code)


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Workflow: init → add-output → audit → score | judge → share\n"
            "Workspace exit codes: 0 success; 1 validation/gate refusal; "
            "2 runtime/usage error;\n3 partial, budget-stopped or unresolved failures."
        ),
        prog="ocr-bench",
        description="OCR model evaluation toolkit — VLM-as-judge with per-dataset leaderboards",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit JSON for workspace commands and audit"
    )
    sub = parser.add_subparsers(dest="command")
    _workspace_parsers(sub)

    judge = sub.add_parser(
        "judge",
        help="Run pairwise VLM judge on OCR outputs",
        epilog="Example: ocr-bench judge ./work --max-comparisons 20 --dry-run --json",
    )
    judge.add_argument(
        "--dry-run", action="store_true", help="Plan workspace votes without images or spend"
    )
    judge.add_argument("--runs", nargs="+", help="Workspace output run IDs (default: all)")
    judge.add_argument(
        "--spread-image-dim", type=_positive_int, help="Workspace image cap when width > height"
    )
    judge.add_argument("--one-sided-failure", choices=("loss", "exclude"), default="loss")

    # Dataset
    judge.add_argument(
        "dataset", metavar="target", help="Workspace directory, bucket URI or HF dataset ID"
    )
    judge.add_argument(
        "--split",
        action=_AuditSplit,
        default="train",
        help="Required for multi-split workspaces; dataset default: train",
    )
    judge.add_argument(
        "--columns",
        nargs="+",
        default=None,
        help=(
            "Judge these text columns of a flat dataset (one column per model, named "
            "after the model). Ignored with --configs; --from-prs is ignored with --columns."
        ),
    )
    judge.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help=(
            "Config-per-model: list of config names, loaded from main. With "
            "--from-prs, each is loaded from its newest open PR, or from main if "
            "it has no open PR or it changed on main after its newest open PR."
        ),
    )
    judge.add_argument(
        "--from-prs",
        action="store_true",
        help=(
            "Force PR-based config discovery (newest open PR per config). A config "
            "that changed on main after its newest open PR is loaded from main. "
            "Combine with --configs to judge only some of them."
        ),
    )
    judge.add_argument(
        "--merge",
        action="store_true",
        help="Merge PRs to main after discovery (default: load via revision)",
    )

    # Judge
    judge.add_argument(
        "--model",
        action="append",
        dest="models",
        help=f"Judge model spec (repeatable for jury). Default: {DEFAULT_JUDGE}",
    )
    judge.add_argument(
        "--reasoning-effort",
        choices=list(REASONING_EFFORT_CHOICES),
        default=None,
        help=(
            "Reasoning effort passed to the judge backend (default: backend default — "
            "disables thinking for Qwen on HF Inference Providers and HF Inference "
            "Endpoints)."
        ),
    )
    # --criteria and --criteria-file are mutually exclusive, enforced in
    # _resolve_criteria (NOT an argparse mutually-exclusive group: on Python
    # 3.13.0 such a group with a defaulted choices arg in a subparser fails to
    # detect the conflict — a real regression, fixed in 3.13.1). --criteria's
    # default is the None sentinel so "explicitly passed" is distinguishable
    # from "unset"; it resolves to DEFAULT_CRITERIA in _resolve_criteria.
    judge.add_argument(
        "--criteria",
        choices=sorted(CRITERIA_PROFILES),
        default=None,
        help=(
            "Judge criteria profile (default: default). 'table-fidelity' adds an "
            "explicit row/column cell-preservation criterion for table-dense corpora. "
            "'body-text' counts only the main text, headings, footnotes and captions "
            "towards completeness; running headers, page numbers, signature marks and "
            "catchwords are optional. historical-print adds the long-s (ſ) rule. "
            "Mutually exclusive with --criteria-file."
        ),
    )
    judge.add_argument(
        "--criteria-file",
        default=None,
        metavar="PATH",
        help=(
            "Path to a custom judge prompt template (mutually exclusive with "
            "--criteria). Must contain the {ocr_text_a} and {ocr_text_b} "
            "placeholders and no other format fields — see the 'default' profile "
            "for the expected shape. Recorded in metadata as custom:<filename>."
        ),
    )

    # Eval
    judge.add_argument(
        "--max-samples", type=_positive_int, default=None, help="Max samples to evaluate"
    )
    judge.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    judge.add_argument(
        "--max-comparisons",
        type=_positive_int,
        default=None,
        help=(
            "Cap on scheduled judge calls made this run (default: no cap; "
            "must be >= 1). Default --both-orders uses 2 calls per non-identical "
            "pair (and 2 * judges in a jury); pass --single-order for 1 call per "
            "pair. Parse retries and schema fallbacks inside a slot can add extra "
            "API requests. Adaptive stopping bounds per-pair sampling but not the "
            "total; on reaching the cap, the run stops cleanly and publishes what "
            "it has."
        ),
    )
    judge.add_argument(
        "--checkpoint-every",
        type=_non_negative_int,
        default=None,
        help=(
            "Push accumulated comparisons to the results repo every N comparisons "
            "(0 = off; default: 500, or off under --full-rejudge). Cheap "
            "append-only pushes (comparisons config only, no leaderboard/README "
            "churn) so an interrupted run resumes without re-judging. Evaluated at "
            "batch boundaries, so N is a lower bound on the comparisons between "
            "checkpoints."
        ),
    )
    judge.add_argument(
        "--min-chars",
        type=_non_negative_int,
        default=DEFAULT_MIN_CHARS,
        help=(
            "Skip a pair when both OCR outputs are shorter than this "
            f"(default: {DEFAULT_MIN_CHARS}). Set 0 to disable."
        ),
    )
    judge.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max tokens for judge response (default: {DEFAULT_MAX_TOKENS})",
    )
    judge.add_argument(
        "--max-ocr-text-len",
        type=_positive_int,
        default=MAX_OCR_TEXT_LENGTH,
        help=(
            "Per-output character cap (applied after HTML normalization) for "
            f"each OCR text in the prompt (default: {MAX_OCR_TEXT_LENGTH}). "
            "Table-dense corpora may need a larger value."
        ),
    )
    judge.add_argument(
        "--judge-image-dim",
        type=_positive_int,
        default=MAX_IMAGE_DIM,
        help=(
            "Longer-side pixel cap for the judge image "
            f"(default: {MAX_IMAGE_DIM}). Dense broadsheets may need 2048."
        ),
    )
    judge.add_argument(
        "--judge-text-mode",
        choices=["normalized", "raw"],
        default="normalized",
        help=(
            "How OCR text is prepared for the judge (default: normalized). "
            "'normalized' flattens HTML to bare content before the char cap so "
            "the cap is format-neutral (the default, because raw mode lets "
            "HTML-verbose outputs burn the cap on markup — the #45 bias). "
            "'raw' skips normalization and caps text as-is — use it to judge "
            "markup quality itself or to audit the harness's transformation."
        ),
    )

    # Output
    judge.add_argument(
        "--save-results",
        default=None,
        help="HF repo id to publish results to (default: {dataset}-results)",
    )
    judge.add_argument(
        "--no-publish",
        action="store_true",
        help="Don't publish results (default: publish to {dataset}-results)",
    )
    judge.add_argument(
        "--private",
        action="store_true",
        help=(
            "Require a private results repo: create it private, and stop before "
            "judging if it already exists as a public repo. This is automatic when "
            "the source dataset is private or gated."
        ),
    )
    judge.add_argument(
        "--public",
        action="store_true",
        help=(
            "Allow a public results repo even though the source dataset is private "
            "or gated. Without it, judging stops before writing to a public repo."
        ),
    )
    judge.add_argument(
        "--license",
        default=None,
        help=(
            "License tag for the published results dataset card, e.g. cc0-1.0 "
            "(default: none — the results embed source-derived text, so only "
            "the publisher knows the right license)"
        ),
    )
    judge.add_argument(
        "--full-rejudge",
        action="store_true",
        help="Re-judge all pairs, ignoring existing comparisons in --save-results repo",
    )
    judge.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable adaptive stopping (default: adaptive is on)",
    )
    judge_order_group = judge.add_mutually_exclusive_group()
    judge_order_group.add_argument(
        "--both-orders",
        dest="both_orders",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "Judge each non-identical pair in both A/B presentation orders and "
            "half-weight each order to cancel position bias (default)."
        ),
    )
    judge_order_group.add_argument(
        "--single-order",
        dest="both_orders",
        action="store_false",
        default=argparse.SUPPRESS,
        help=(
            "Judge each pair once in a single seeded display order instead of both "
            "orders (halves judge calls; does not cancel per-pair position bias)."
        ),
    )
    judge.set_defaults(both_orders=True)
    judge.add_argument(
        "--concurrency",
        type=_positive_int,
        default=8,
        help=(
            "Number of concurrent judge API calls (default: 8). Lower it if the "
            "provider returns 429 errors; 1 makes sequential calls."
        ),
    )

    # --- run subcommand ---
    run = sub.add_parser("run", help="Launch OCR models on a dataset via HF Jobs")
    run.add_argument(
        "input_dataset",
        nargs="?",
        help="HF dataset repo id with images (not needed with --list-models)",
    )
    run.add_argument(
        "output_repo",
        nargs="?",
        help="Output dataset repo (not needed with --list-models)",
    )
    run.add_argument(
        "--models", nargs="+", default=None, help="Model slugs to run (default: core set)"
    )
    run.add_argument(
        "--max-samples", type=_positive_int, default=None, help="Per-model sample limit"
    )
    run.add_argument("--split", default="train", help="Dataset split (default: train)")
    run.add_argument("--flavor", default=None, help="Override GPU flavor for all models")
    run.add_argument("--timeout", default="4h", help="Per-job timeout (default: 4h)")
    run.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    run.add_argument("--shuffle", action="store_true", help="Shuffle source dataset")
    run.add_argument("--list-models", action="store_true", help="Print available models and exit")
    run.add_argument(
        "--dry-run", action="store_true", help="Show what would launch without launching"
    )
    run.add_argument(
        "--private",
        action="store_true",
        help=(
            "Require a private output repo: create it private, and stop before "
            "launching if it already exists as a public repo. This is automatic when "
            "the input dataset is private or gated."
        ),
    )
    run.add_argument(
        "--public",
        action="store_true",
        help=(
            "Allow a public output repo even though the input dataset is private or "
            "gated. Without it, the run stops before writing to a public repo."
        ),
    )
    run.add_argument(
        "--no-wait", action="store_true", help="Launch and exit without polling (default: wait)"
    )

    # --- view subcommand ---
    view = sub.add_parser("view", help="Browse and validate results in a web UI")
    view.add_argument("results", help="HF dataset repo id with published results")
    view.add_argument("--port", type=int, default=7860, help="Port (default: 7860)")
    view.add_argument("--host", default="127.0.0.1", help="Host (default: 127.0.0.1)")
    view.add_argument("--output", default=None, help="Path to save annotations JSON")

    # --- publish subcommand ---
    publish = sub.add_parser("publish", help="Deploy results viewer as a Hugging Face Space")
    publish.add_argument("results", help="HF results dataset repo id to view in the Space")
    publish.add_argument("--space", default=None, help="Space repo id (default: {results}-viewer)")
    publish.add_argument("--private", action="store_true", help="Make the Space private")

    # --- share subcommand ---
    share = sub.add_parser(
        "share",
        help="Write a scores-only board from a workspace or results repo",
        epilog="Example: ocr-bench share ./work me/board --alias books --lanes gt --dry-run --json",
        description=(
            "Read a results repo written by judge (it may be private) and write "
            "ratings only to a separate dataset repo: no page text, OCR outputs or "
            "judge reasons. A missing destination is created private (--public to "
            "create it public). An existing destination keeps its visibility, and "
            "an existing public destination is refused without --public."
        ),
    )
    share.add_argument(
        "results", metavar="target", help="Workspace directory, bucket URI or judge results repo"
    )
    for command in (judge, share):
        command.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Workspace: emit one JSON object on stdout",
        )
        command.add_argument("--epoch-id", help="Workspace judge epoch ID")
        command.add_argument("--judge-slug", help="Judge name within the workspace epoch")
        command.add_argument(
            "--min-coverage",
            type=_coverage,
            default=DEFAULT_FAILURE_POLICY.min_coverage,
            help="Minimum workspace coverage (default: 0.90; judge boards use epoch policy)",
        )
        command.add_argument(
            "--n-bootstrap",
            type=_non_negative_int,
            default=1000,
            help="Workspace document resamples (default: 1000)",
        )
    share.add_argument("--split", help="Required for multi-split workspaces")
    share.add_argument(
        "--lanes", nargs="+", choices=["gt", "rules", "judge"], help="Independent workspace boards"
    )
    share.add_argument("--normalize", choices=("reading", "diplomatic", "raw"), default="reading")
    share.add_argument("--no-hygiene", action="store_false", dest="include_hygiene")
    share.add_argument("--seed", type=_non_negative_int, default=42)
    share.add_argument(
        "dest", help="Dataset repo for the board; not the results repo or the source"
    )
    share.add_argument(
        "--alias",
        required=True,
        help="Public name of the evaluation set. The source repo id is not published.",
    )
    share.add_argument(
        "--slice-column",
        default=None,
        help=(
            "Source dataset column that labels each page (for example a document "
            "type). Adds one board per label with 10 or more judged pages. The "
            "column name and its labels are published as they are. Downloads the "
            "judged source config, images included, to check the pages."
        ),
    )
    share.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the files to a local folder (--output-dir) and push nothing",
    )
    share.add_argument(
        "--output-dir",
        default=None,
        help="Folder for --dry-run only (default: ./ocr-bench-share-<alias>)",
    )
    share.add_argument(
        "--public",
        action="store_true",
        help=(
            "Create a missing destination repo public, or allow updating an "
            "existing public destination (default: create private and refuse "
            "existing public repos so you confirm before publishing)"
        ),
    )
    share.add_argument(
        "--replace",
        action="store_true",
        help="Replace a board of another alias in the destination repo",
    )

    # --- bench subcommand (run → judge → view in one shot) ---
    bench = sub.add_parser(
        "bench", help="Run → judge → view in one command (the 'just try it' path)"
    )
    bench.add_argument("input_dataset", help="HF dataset repo id with images")
    bench.add_argument("output_repo", help="Output dataset repo (OCR outputs + {repo}-results)")
    bench.add_argument(
        "--models", nargs="+", default=None, help="OCR model slugs to run (default: all core)"
    )
    bench.add_argument(
        "--judge-model",
        action="append",
        dest="judge_models",
        help=f"Judge model spec (repeatable for a jury). Default: {DEFAULT_JUDGE}",
    )
    bench.add_argument(
        "--reasoning-effort",
        choices=list(REASONING_EFFORT_CHOICES),
        default=None,
        help="Reasoning effort passed to the judge backend (see `judge --help`).",
    )
    # Mutual exclusion enforced in _resolve_criteria (see the judge parser note).
    bench.add_argument(
        "--criteria",
        choices=sorted(CRITERIA_PROFILES),
        default=None,
        help=(
            "Judge criteria profile (default: default). 'table-fidelity' adds an "
            "explicit row/column cell-preservation criterion for table-dense corpora. "
            "'body-text' counts only the main text, headings, footnotes and captions "
            "towards completeness; running headers, page numbers, signature marks and "
            "catchwords are optional. Mutually exclusive with --criteria-file."
        ),
    )
    bench.add_argument(
        "--criteria-file",
        default=None,
        metavar="PATH",
        help="Path to a custom judge prompt template (mutually exclusive with --criteria).",
    )
    bench.add_argument(
        "--max-samples",
        type=_positive_int,
        default=None,
        help="Per-model sample limit (also caps judging)",
    )
    bench.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    bench.add_argument(
        "--judge-text-mode",
        choices=["normalized", "raw"],
        default="normalized",
        help="OCR text prep for the judge (default: normalized; see `judge --help`).",
    )
    bench_order_group = bench.add_mutually_exclusive_group()
    bench_order_group.add_argument(
        "--both-orders",
        dest="both_orders",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Judge each non-identical pair in both A/B presentation orders (default).",
    )
    bench_order_group.add_argument(
        "--single-order",
        dest="both_orders",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Judge each pair once in a single seeded display order (see `judge --help`).",
    )
    bench.set_defaults(both_orders=True)
    bench.add_argument(
        "--concurrency",
        type=_positive_int,
        default=8,
        help=(
            "Number of concurrent judge API calls (default: 8). Lower it if the "
            "provider returns 429 errors; 1 makes sequential calls."
        ),
    )
    bench.add_argument(
        "--no-publish", action="store_true", help="Don't publish results (skips the viewer)"
    )
    bench.add_argument(
        "--private",
        action="store_true",
        help=(
            "Require private output and results repos; stop before launching if "
            "either already exists as a public repo. Automatic for a private or "
            "gated input dataset."
        ),
    )
    bench.add_argument(
        "--public",
        action="store_true",
        help="Allow public output and results repos even for a private or gated input dataset.",
    )
    bench.add_argument("--port", type=int, default=7860, help="Viewer port (default: 7860)")
    bench.add_argument("--host", default="127.0.0.1", help="Viewer host (default: 127.0.0.1)")

    # --- audit subcommand ---
    audit = sub.add_parser(
        "audit",
        help="Read-only health check on a workspace or Hub dataset",
        epilog="Example: ocr-bench audit ./work --split public_dev --screen --json",
    )
    audit.add_argument(
        "dataset", metavar="target", help="Workspace directory, hf://buckets/ URI or Hub dataset ID"
    )
    audit.add_argument(
        "--split",
        action=_AuditSplit,
        default="train",
        help="Required for multi-split workspaces; Hub dataset default: train",
    )
    audit.add_argument(
        "--runs", nargs="+", metavar="RUN", help="Workspace output run IDs (default: all)"
    )
    audit.add_argument(
        "--min-coverage",
        type=_coverage,
        default=DEFAULT_FAILURE_POLICY.min_coverage,
        help="Minimum ranked workspace coverage (default: 0.90)",
    )
    audit.add_argument(
        "--judge-text-mode",
        choices=["normalized", "raw"],
        default="normalized",
        help="Measure judge input after HTML normalization (default) or as raw OCR text.",
    )
    audit.add_argument(
        "--max-ocr-text-len",
        type=_positive_int,
        default=MAX_OCR_TEXT_LENGTH,
        help=(
            "Text length above which the judge truncates an output "
            f"(default: {MAX_OCR_TEXT_LENGTH}); reported as truncation exposure"
        ),
    )
    audit.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help=(
            "Audit only these configs, loaded from main. With --from-prs, each is "
            "loaded from its newest open PR, or from main if it has no open PR or it "
            "changed on main after its newest open PR, as in 'judge'."
        ),
    )
    audit.add_argument(
        "--columns",
        nargs="+",
        default=None,
        help=(
            "Audit these text columns of a flat dataset (one column per model, named "
            "after the model), as in 'judge --columns'. Ignored with --configs; "
            "--from-prs is ignored with --columns."
        ),
    )
    audit.add_argument(
        "--from-prs",
        action="store_true",
        help="Audit the configs in open PRs (newest open PR per config), as in 'judge'.",
    )
    audit.add_argument(
        "--screen",
        action="store_true",
        help=(
            "Also run free checks that compare each model's output with the other "
            "models' outputs on the same page: loops, outputs over 5x the others' "
            "length, text on pages that most models leave blank, empty output on "
            "pages where most models have text, and peer agreement. Needs 3 or more "
            "models. Use it to find weak models before a paid judge run."
        ),
    )
    audit.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "Print the report as JSON on stdout, with the flagged rows of each "
            "screen check. The exit codes do not change."
        ),
    )

    return parser


def print_leaderboard(
    board: Leaderboard,
    failed_models: list[str] | None = None,
    failed_outputs: dict[str, int] | None = None,
    *,
    coverage: dict[str, ModelCoverage] | None = None,
) -> None:
    """Print leaderboard as a Rich table, leaving failed runs unranked.

    With ``coverage``, a Pages column shows on how many pages of the judged
    sample each model is ranked (see :class:`ocr_bench.integrity.ModelCoverage`).
    """
    from ocr_bench.publish import _get_model_sizes

    sizes = _get_model_sizes()
    table = Table(title="OCR Model Leaderboard")
    table.add_column("Rank", style="bold")
    table.add_column("Model")
    table.add_column("Params", justify="right")
    has_ci = bool(board.elo_ci)
    if has_ci:
        table.add_column("ELO (95% CI)", justify="right")
    else:
        table.add_column("ELO", justify="right")
    table.add_column("Wins", justify="right")
    table.add_column("Losses", justify="right")
    table.add_column("Ties", justify="right")
    table.add_column("Win%", justify="right")
    if coverage:
        table.add_column("Pages", justify="right")

    def pages_cell(model: str) -> list[str]:
        if not coverage:
            return []
        entry = coverage.get(model)
        if entry is None:
            return ["-"]
        return [f"{entry.ranked_pages}/{entry.sampled_pages}"]

    failed = set(failed_models or [])
    rank = 0
    for model, elo in board.ranked:
        if model in failed:
            continue
        rank += 1
        pct = board.win_pct(model)
        pct_str = f"{pct:.0f}%" if pct is not None else "-"
        if has_ci and model in board.elo_ci:
            lo, hi = board.elo_ci[model]
            elo_str = f"{round(elo)} ({round(lo)}\u2013{round(hi)})"
        else:
            elo_str = str(round(elo))
        model_label = model
        if (failed_outputs or {}).get(model):
            model_label += " ⚠"
        table.add_row(
            str(rank),
            model_label,
            sizes.get(model, ""),
            elo_str,
            str(board.wins[model]),
            str(board.losses[model]),
            str(board.ties[model]),
            pct_str,
            *pages_cell(model),
        )

    for model in sorted(failed):
        table.add_row(
            "-",
            f"{model} [bold red]FAILED[/bold red]",
            sizes.get(model, ""),
            "-",
            "-",
            "-",
            "-",
            "-",
            *pages_cell(model),
        )

    console.print(table)
    if coverage:
        _print_coverage_note(coverage)


def _print_coverage_note(coverage: dict[str, ModelCoverage]) -> None:
    """Explain the Pages column, and name the models whose rank leaves out sentinel pages."""
    sampled = max(entry.sampled_pages for entry in coverage.values())
    console.print(
        f"[dim]Pages: ranked on N of the {sampled} sampled pages, the pages with at least "
        "one judged or auto-tied comparison for the model. Pages where all outputs are "
        "under --min-chars are not judged. Adaptive stopping or --max-comparisons can "
        "stop the run before every page is judged.[/dim]"
    )
    for model, entry in coverage.items():
        if entry.sentinel_pages:
            console.print(
                f"  {model}: ranked on {entry.ranked_pages} of {entry.sampled_pages} "
                f"pages; {entry.sentinel_pages} error sentinel(s) left out."
            )


def _warn_text_cap(
    ds: object,
    ocr_columns: dict[str, str],
    indices: list[int],
    max_ocr_text_len: int,
    normalize: bool,
) -> None:
    """Warn before judging when the text cap truncates over half the sampled outputs.

    The suggested cap comes from the ``audit --screen`` checks, run on the
    judged sample. This only prints; the run keeps ``max_ocr_text_len``.
    """
    exposure = truncation_exposure(ds, ocr_columns, indices, max_ocr_text_len, normalize=normalize)
    if not exposure.warn:
        return
    console.print(
        f"[yellow]⚠ Text cap:[/yellow] --max-ocr-text-len {max_ocr_text_len} truncates "
        f"{exposure.total_over_cap} of {exposure.total_outputs} outputs "
        f"({exposure.overall_rate:.0%}) in the judged sample. The judge sees the first "
        f"{max_ocr_text_len} characters of each, with a note that the output was cut."
    )
    over_half = exposure.models_over_warn_rate
    if over_half:
        listed = ", ".join(f"{model} ({exposure.rate(model):.0%})" for model in over_half)
        console.print(f"  Over half are truncated for: {listed}.")
    screen = suggest_text_cap(ds, ocr_columns, indices, max_ocr_text_len, normalize=normalize)
    if screen is None:
        console.print(
            "  No cap is suggested: the screen checks need outputs from 3 or more models. "
            "`ocr-bench audit` shows the output lengths."
        )
        return
    suggested = screen.suggested_max_ocr_text_len
    if suggested is None:
        # The screen's flags are leads: a flagged output can still be a complete
        # transcription (for example the one long output on a page where the
        # other models stopped early), so do not say that a higher cap cannot help.
        if screen.unflagged_over_cap == 0:
            console.print(
                f"  --max-ocr-text-len {max_ocr_text_len} fits every output that the "
                "`audit --screen` checks do not flag. Every output over the cap is flagged "
                "(for example as a loop, or as over 5x the others' length). Inspect them "
                "before you choose a cap: `ocr-bench audit --screen --json` lists the "
                "flagged rows."
            )
        else:
            console.print(
                f"  --max-ocr-text-len {max_ocr_text_len} fits at least 95% of outputs "
                f"that the `audit --screen` checks do not flag ({screen.unflagged_over_cap} "
                f"longer, up to {screen.longest_unflagged} characters). The rest over the "
                "cap are flagged (for example as a loop, or as over 5x the others' length). "
                "Inspect them before you choose a cap: `ocr-bench audit --screen --json` "
                "lists the flagged rows."
            )
        return
    coverage = (
        "fits every output"
        if suggested >= screen.longest_unflagged
        else "fits at least 95% of outputs"
    )
    console.print(
        f"  --max-ocr-text-len {suggested} {coverage} that the `audit --screen` "
        "checks do not flag. A higher cap makes each judge call longer. To use it, pass "
        f"it to `ocr-bench judge`; a results repo judged with another cap needs "
        f"--full-rejudge. This run keeps {max_ocr_text_len}."
    )


def _merge_auto_ties(comparisons: list[Comparison], judged: list[dict]) -> list[dict]:
    """Interleave judge outputs with pre-decided auto-ties, in original order.

    ``judged`` holds one result per comparison whose ``auto_result`` is None
    (the pairs actually sent to the judge, in order). Auto-tie comparisons slot
    their ``auto_result`` back in place, yielding a result list parallel to
    ``comparisons`` for :func:`_convert_results`.
    """
    judged_iter = iter(judged)
    return [
        comp.auto_result if comp.auto_result is not None else next(judged_iter)
        for comp in comparisons
    ]


def _trim_to_budget(
    comparisons: list[Comparison], judge_budget: int
) -> tuple[list[Comparison], bool]:
    """Cut ``comparisons`` after the last judged pair that fits ``judge_budget``.

    ``comparisons`` is in visiting order, and a budget stops the run at one
    point in that order. Every comparison up to and including the last judged
    pair that fits the budget is kept, auto-ties included. Every comparison
    after it is dropped, auto-ties included. An auto-tie costs no judge call,
    but one from a page the run did not reach would give its pair ties, and
    its two models pages, from a part of the sample where no other pair was
    judged. When no judged pair fits the budget, nothing is kept.

    A list with at most ``judge_budget`` judged pairs is returned unchanged.
    Returns the trimmed list and whether any judged pair was dropped to fit
    the budget.
    """
    judgeable = sum(c.auto_result is None for c in comparisons)
    if judgeable <= judge_budget:
        return comparisons, False
    judged_kept = 0
    keep_count = 0  # length of the leading part of the list that is kept
    for position, comp in enumerate(comparisons):
        if comp.auto_result is not None:
            continue
        if judged_kept == judge_budget:
            break
        judged_kept += 1
        keep_count = position + 1
    return comparisons[:keep_count], True


def _trim_work_to_budget(
    work_items: list[tuple[Comparison, list[JudgeBackend]]],
    judge_budget: int,
) -> tuple[list[tuple[Comparison, list[JudgeBackend]]], bool]:
    """Cut ``work_items`` after the last judge call that fits ``judge_budget``.

    Preserves the exact invariant of :func:`_trim_to_budget` for both single-judge
    and multi-judge jury runs: auto-ties (empty judge list) before the last kept
    judge call are kept, and every item after the budget is filled — trailing
    auto-ties included — is dropped.
    """
    total_calls = sum(len(target_judges) for _, target_judges in work_items)
    if total_calls <= judge_budget:
        return work_items, False
    if judge_budget <= 0:
        return [], True

    kept: list[tuple[Comparison, list[JudgeBackend]]] = []
    calls_kept = 0
    keep_len = 0
    for comp, target_judges in work_items:
        if not target_judges:
            kept.append((comp, target_judges))
            continue
        remaining = judge_budget - calls_kept
        if remaining <= 0:
            break
        if len(target_judges) <= remaining:
            kept.append((comp, target_judges))
            calls_kept += len(target_judges)
            keep_len = len(kept)
        else:
            kept.append((comp, target_judges[:remaining]))
            calls_kept += remaining
            keep_len = len(kept)
            break
    return kept[:keep_len], True


def _chunk_work_items(
    work_items: list[tuple[Comparison, list[JudgeBackend]]],
    checkpoint_every: int,
) -> list[list[tuple[Comparison, list[JudgeBackend]]]]:
    """Split ``work_items`` into chunks bounded by ``checkpoint_every`` judge calls."""
    if not checkpoint_every:
        return [work_items]
    total_calls = sum(len(target_judges) for _, target_judges in work_items)
    if checkpoint_every >= total_calls:
        return [work_items]

    chunks: list[list[tuple[Comparison, list[JudgeBackend]]]] = []
    current: list[tuple[Comparison, list[JudgeBackend]]] = []
    current_calls = 0
    for item in work_items:
        item_calls = len(item[1])
        if current and current_calls + item_calls > checkpoint_every:
            chunks.append(current)
            current = []
            current_calls = 0
        current.append(item)
        current_calls += item_calls
        if current_calls >= checkpoint_every:
            chunks.append(current)
            current = []
            current_calls = 0
    if current:
        chunks.append(current)
    return chunks


def _unique_pair_count(results: list[ComparisonResult]) -> int:
    """Count distinct ``(sample_idx, canonical_pair)`` pairs across vote rows."""
    return len({(r.sample_idx, _normalize_pair(r.model_a, r.model_b)) for r in results})


def _shown_first(comp: Comparison) -> ShownFirst:
    """Which model's output the judge saw first: "A" (model_a), "B" (model_b), or ""."""
    if comp.auto_result is not None:
        # An auto-tie never reached a judge, so it has no display order.
        return ""
    return "B" if comp.swapped else "A"


def _convert_results(
    comparisons: list[Comparison],
    aggregated: list[dict],
    *,
    provenance_hashes: dict[tuple[str, str], str] | None = None,
) -> list[ComparisonResult]:
    """Convert judged comparisons + aggregated outputs into ComparisonResult list."""
    results: list[ComparisonResult] = []
    for comp, result in zip(comparisons, aggregated, strict=True):
        # Skip failures: empty dict (single judge or full jury failed) or legacy 0/0.
        if not result or result.get("agreement") == "0/0" or not result.get("winner"):
            continue
        results.append(
            ComparisonResult(
                sample_idx=comp.sample_idx,
                model_a=comp.model_a,
                model_b=comp.model_b,
                winner=result["winner"],
                reason=result.get("reason", ""),
                agreement=result.get("agreement", "1/1"),
                swapped=comp.swapped,
                shown_first=_shown_first(comp),
                text_a=comp.text_a,
                text_b=comp.text_b,
                col_a=comp.col_a,
                col_b=comp.col_b,
                truncated_a=comp.truncated_a,
                truncated_b=comp.truncated_b,
                provenance_hash=(provenance_hashes or {}).get(
                    tuple(sorted((comp.col_a, comp.col_b))), ""
                ),
                judge_model=result.get("judge_model", ""),
                finish_reason=result.get("finish_reason", ""),
            )
        )
    return results


def _resolve_results_repo(dataset: str, save_results: str | None, no_publish: bool) -> str | None:
    """Derive the results repo id. Returns None if publishing is disabled."""
    if no_publish:
        return None
    if save_results:
        return save_results
    return f"{dataset}-results"


def _check_visibility_flags(args: argparse.Namespace) -> None:
    """Reject --private together with --public before anything runs."""
    if getattr(args, "private", False) and getattr(args, "public", False):
        raise DatasetError("--private and --public cannot be used together.")


def _prepare_destination(
    repo_id: str,
    *,
    private: bool,
    allow_public: bool,
    source_repo: str,
    label: str,
    create: bool = True,
) -> None:
    """Create or check ``repo_id`` before data derived from ``source_repo`` is written.

    Raises :class:`DatasetError` (via :func:`ensure_dataset_repo`) when the
    repo must be private and is public. ``create=False`` only checks an
    existing repo and prints nothing, for an early check before other writes.
    """
    visibility = ensure_dataset_repo(
        repo_id,
        private=private,
        allow_public=allow_public,
        source_repo=source_repo,
        create=create,
    )
    if not create:
        return
    if visibility.created:
        kind = "private" if visibility.private else "new"
        reason = (
            f" because [bold]{source_repo}[/bold] is private or gated"
            if visibility.inherited
            else ""
        )
        console.print(f"Created {kind} {label} repo [bold]{repo_id}[/bold]{reason}.")
    if visibility.public_with_restricted_source:
        console.print(
            f"[bold yellow]Warning:[/bold yellow] {label} repo [bold]{repo_id}[/bold] is "
            f"public although its source [bold]{source_repo}[/bold] is private or gated "
            f"(--public). The {label} will include text from the source pages."
        )


def _string_list(value: object) -> list[str] | None:
    """Decode a metadata list stored as a list or a JSON string; None if malformed."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list):
        return None
    strings = [v for v in value if isinstance(v, str) and v]
    if len(strings) != len(value):
        return None
    return strings


# Printed when a run finds that the stored comparisons need no more judging.
_ALREADY_MEETS_STOPPING_RULE = (
    "[green]Existing comparisons already meet the adaptive stopping criteria.[/green]"
)
_HOW_TO_JUDGE_MORE = (
    " To judge more pages anyway, run with [bold]--no-adaptive[/bold] (add "
    "[bold]--max-comparisons N[/bold] to judge N more comparisons)."
)


def _previous_judge_hint(existing_meta_rows: list[dict], requested_models: list[str] | None) -> str:
    """Name the earlier judge when a resume may have failed because the default judge changed.

    Returns an empty string unless the user relied on the default judge and the
    repo's latest metadata row (its last completed run) records a different
    judge or jury. Exact flags are suggested only when the recorded names hash
    to the recorded judge specs, i.e. the names are the specs that were passed;
    endpoint judges are recorded under a model name or URL digest instead.
    """
    if requested_models or not existing_meta_rows:
        return ""
    row = existing_meta_rows[-1]
    names = _string_list(row.get("judge_models"))
    if not names or names == [DEFAULT_JUDGE]:
        return ""
    hint = (
        f"\nThe last completed run in this repo used {', '.join(names)}; the default "
        f"judge is now {DEFAULT_JUDGE}. If the other settings match, "
    )
    if _string_list(row.get("judge_spec_hashes")) == hash_judge_specs(names):
        flags = " ".join(f"--model {name}" for name in names)
        bench_flags = " ".join(f"--judge-model {name}" for name in names)
        return hint + (
            f"passing [bold]{flags}[/bold] (with `ocr-bench bench`: "
            f"[bold]{bench_flags}[/bold]) may let you continue that board."
        )
    return hint + (
        "passing the same judge spec(s) as that run (`--model`, or `--judge-model` "
        "with `ocr-bench bench`) may let you continue that board."
    )


def _previous_order_mode_hint(existing_meta_rows: list[dict], both_orders: bool) -> str:
    """Explain when a resume failed because single-order vs both-order mode differs."""
    if not existing_meta_rows:
        return ""
    prev_meta = existing_meta_rows[-1]
    if prev_meta.get("preprocessing_version") != PREPROCESSING_VERSION:
        return ""
    prev_both_orders = bool(prev_meta.get("both_orders"))
    if prev_both_orders == both_orders:
        return ""
    if both_orders:
        return (
            "\nThe last completed run in this repo used single-order judging; "
            "both-order judging is now the default. Pass [bold]--single-order[/bold] "
            "to continue that board, or [bold]--full-rejudge[/bold] to re-judge in "
            "both orders."
        )
    return (
        "\nThe last completed run in this repo used both-order judging. Remove "
        "[bold]--single-order[/bold] (or pass [bold]--both-orders[/bold]) to "
        "continue that board, or use [bold]--full-rejudge[/bold]."
    )


def _refresh_viewer_space(results_repo: str) -> None:
    """Keep the deployed ``{results}-viewer`` Space in sync after a judge run.

    Two layers of the issue #37 fix:

    - **Layer 0 (wiring-drift detector):** if the Space's ``REPOS`` variable is
      set but points at a *different* dataset than the one just published,
      restarting would faithfully reload the wrong data (the actual root cause
      of the Britannica incident). Warn loudly and skip.
    - **Layer 2 (freshness):** otherwise factory-reboot the Space so it reloads
      the just-published results instead of a stale in-memory snapshot.

    Wrapped so a Space hiccup (missing Space, transient Hub error) never fails
    an otherwise-successful judge run.
    """
    space_id = f"{results_repo}-viewer"
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        if not api.repo_exists(space_id, repo_type="space"):
            logger.info("no_viewer_space", space=space_id)
            return

        variables = api.get_space_variables(space_id)
        repos_var = variables.get("REPOS")
        wired_repo = repos_var.value if repos_var is not None else None

        if wired_repo and wired_repo != results_repo:
            console.print(
                f"\n[bold red]WARNING: viewer wiring drift[/bold red] — Space "
                f"[bold]{space_id}[/bold] has REPOS=[yellow]{wired_repo}[/yellow] but "
                f"results were just published to [yellow]{results_repo}[/yellow].\n"
                f"The Space is wired to a different dataset; restarting it would "
                f"reload the wrong results. [bold]Skipping restart[/bold] — fix the "
                f"Space's REPOS variable to re-sync."
            )
            logger.warning(
                "viewer_space_wiring_drift",
                space=space_id,
                wired_repo=wired_repo,
                published_repo=results_repo,
            )
            return

        api.restart_space(space_id, factory_reboot=True)
        console.print(f"Restarted viewer Space [bold]{space_id}[/bold] to load fresh results.")
        logger.info("restarted_viewer_space", space=space_id)
    except Exception as exc:
        logger.warning("viewer_space_refresh_failed", space=space_id, error=str(exc))


def _checkpoint(
    results_repo: str | None,
    results: list[ComparisonResult],
    model_names: list[str],
) -> bool:
    """Push a comparisons-only checkpoint, swallowing any failure.

    Returns True when the push succeeded so callers only advance
    ``last_checkpoint`` on durable writes.
    """
    if not results_repo:
        return False
    try:
        publish_checkpoint(results_repo, results, model_names)
        console.print(f"  [dim]Checkpoint: pushed {len(results)} comparisons[/dim]")
        return True
    except Exception as exc:
        logger.warning("checkpoint_failed", error=str(exc))
        console.print(f"  [yellow]Checkpoint failed (continuing): {exc}[/yellow]")
        return False


def _unresolved_adjacent_pairs(board: Leaderboard) -> list[str]:
    """Adjacent ranked pairs whose 95% CIs still overlap or lack enough pages."""
    unresolved: list[str] = []
    for (higher_model, _), (lower_model, _) in pairwise(board.ranked):
        higher_ci = board.elo_ci.get(higher_model)
        lower_ci = board.elo_ci.get(lower_model)
        resolved = (
            board.has_enough_pages_to_resolve(higher_model)
            and board.has_enough_pages_to_resolve(lower_model)
            and higher_ci is not None
            and lower_ci is not None
            and lower_ci[1] < higher_ci[0]
        )
        if not resolved:
            unresolved.append(f"{higher_model} vs {lower_model}")
    return unresolved


def _validate_unique_judge_names(judge_names: list[str]) -> None:
    """Reject duplicate judge model names in a jury before running paid work."""
    if len(set(judge_names)) != len(judge_names):
        repeated = sorted({name for name in judge_names if judge_names.count(name) > 1})
        raise DatasetError(
            f"Duplicate judge model name(s) in jury: {', '.join(repeated)}. "
            "Each judge in a jury must have a distinct model name."
        )


def _refresh_jury_agreements(
    results: list[ComparisonResult],
    votes_by_order: dict[tuple[tuple[str, str], int, str], dict[str, str]],
    n_judges: int,
    both_orders: bool,
    seed: int,
) -> None:
    """Refresh per-row jury agreement strings from the latest combined order votes."""
    if n_judges <= 1:
        return
    for r in results:
        if r.agreement == "auto" or not r.judge_model:
            continue
        p0, p1 = _normalize_pair(r.model_a, r.model_b)
        if not both_orders:
            first_model = p1 if display_swapped(seed, r.sample_idx, p0, p1) else p0
        elif r.shown_first == "A":
            first_model = r.model_a
        elif r.shown_first == "B":
            first_model = r.model_b
        else:
            continue
        order_votes = votes_by_order.get(((p0, p1), r.sample_idx, first_model))
        if not order_votes:
            continue
        verdict = order_votes.get(r.judge_model)
        if verdict is None:
            continue
        matching = sum(1 for v in order_votes.values() if v == verdict)
        r.agreement = f"{matching}/{n_judges}"


def _resolve_criteria(args: argparse.Namespace) -> tuple[str, str, str]:
    """Resolve (criteria_name, prompt_template, prompt_hash) from the CLI args.

    Enforces that ``--criteria`` and ``--criteria-file`` are mutually exclusive
    (``--criteria`` defaults to ``None``, so an explicit value is distinguishable
    from unset — this exclusivity is enforced here rather than via an argparse
    group, which is unreliable on Python 3.13.0). ``--criteria-file`` loads and
    validates a custom prompt template, named ``custom:<filename>``; its hash is
    computed exactly as for a built-in profile, so provenance and the mixing
    guard treat custom and built-in rubrics identically. Otherwise the named
    built-in profile (or the default when unset) is used. Raises ``DatasetError``
    on a conflict, or an unreadable/invalid custom file (clean CLI error).
    """
    criteria = getattr(args, "criteria", None)
    criteria_file = getattr(args, "criteria_file", None)
    if criteria_file and criteria is not None:
        raise DatasetError("--criteria and --criteria-file are mutually exclusive; pass only one")
    if criteria_file:
        try:
            template = Path(criteria_file).read_text(encoding="utf-8")
        except OSError as exc:
            raise DatasetError(f"could not read --criteria-file '{criteria_file}': {exc}") from exc
        try:
            validate_prompt_template(template)
        except ValueError as exc:
            raise DatasetError(f"invalid --criteria-file '{criteria_file}': {exc}") from exc
        return f"custom:{Path(criteria_file).name}", template, prompt_hash(template)
    name = criteria or DEFAULT_CRITERIA
    template = CRITERIA_PROFILES[name]
    return name, template, prompt_hash(template)


def _print_passed_over_prs(
    dataset: str,
    duplicate_prs: dict[str, list[int]],
    superseded_prs: dict[str, list[int]],
    loaded_pr_revisions: dict[str, str],
    merge: bool,
) -> None:
    """Tell the user which open PRs discovery did not use, and why."""
    discussions = f"https://huggingface.co/datasets/{dataset}/discussions"
    for config, older in sorted(duplicate_prs.items()):
        used = loaded_pr_revisions.get(config, "a merged PR").replace("refs/pr/", "#")
        ignored = ", ".join(f"#{n}" for n in sorted(older))
        console.print(
            f"[yellow]Note:[/yellow] {config} has several open PRs; using the newest "
            f"({used}) and ignoring {ignored}. Close stale ones at {discussions}"
        )
    for config, numbers in sorted(superseded_prs.items()):
        ignored = ", ".join(f"#{n}" for n in numbers)
        not_merged = " and not merging the PR" if merge else ""
        console.print(
            f"[yellow]Note:[/yellow] {config} changed on main after its open PR "
            f"({ignored}); using main{not_merged}. To use the PR instead, merge it. "
            f"Close stale PRs at {discussions}"
        )


def cmd_judge(args: argparse.Namespace) -> None:
    """Orchestrate: load → compare → judge → elo → print → publish."""
    # --- Resolve flags ---
    adaptive = not args.no_adaptive
    both_orders = args.both_orders
    merge = args.merge
    results_repo = _resolve_results_repo(args.dataset, args.save_results, args.no_publish)
    from_prs = False  # track for metadata
    max_comparisons = args.max_comparisons  # global budget; None = uncapped
    normalize = args.judge_text_mode == "normalized"
    if not normalize:
        console.print(
            "[yellow]judge-text-mode=raw:[/yellow] OCR text is capped WITHOUT HTML "
            "normalization, so HTML-verbose outputs (tables) burn the char cap on "
            "markup and get truncated mid-content while compact formats fit whole — "
            "the #45 format bias. 'normalized' is the default for exactly this "
            "reason; use raw only to judge markup quality or audit the transformation."
        )

    # Judge criteria profile: the prompt template every comparison is built with,
    # plus a stable hash of it recorded in the results metadata for provenance.
    # A built-in profile (--criteria) or a validated custom file (--criteria-file).
    criteria, prompt_template, criteria_prompt_hash = _resolve_criteria(args)

    # Resolve checkpoint cadence (args.checkpoint_every: None = unspecified).
    #
    # Checkpointing REPLACES the results repo's comparisons config with the full
    # accumulated set (existing + new). Under --full-rejudge, existing is empty,
    # so a checkpoint would overwrite the previously-complete published
    # comparisons with only THIS run's partial set — and a death between the
    # first checkpoint and the final publish would leave that partial set as the
    # published state. So default checkpointing OFF under --full-rejudge. If the
    # user explicitly opted in (N > 0), honor it but warn loudly about the risk.
    if args.checkpoint_every is None:
        if args.full_rejudge:
            checkpoint_every = 0
            logger.info("checkpoint_disabled_full_rejudge")
            console.print(
                "[dim]Checkpointing off under --full-rejudge (a mid-run checkpoint "
                "would replace the complete published comparisons with this run's "
                "partial set). Pass --checkpoint-every N to override.[/dim]"
            )
        else:
            checkpoint_every = 500
    else:
        checkpoint_every = args.checkpoint_every  # 0 = off
        if args.full_rejudge and checkpoint_every > 0:
            console.print(
                "[bold red]WARNING[/bold red]: --checkpoint-every with "
                "--full-rejudge — checkpoints REPLACE the published comparisons "
                "config with this run's partial set. If the run dies before the "
                "final publish, the previously-complete comparisons are lost."
            )
            logger.warning(
                "checkpoint_full_rejudge_clobber_risk", checkpoint_every=checkpoint_every
            )

    _check_visibility_flags(args)
    # A missing source repo stops here with a plain message, before the
    # results-repo check and PR discovery make their own Hub requests.
    require_dataset_repo(args.dataset)
    if results_repo:
        console.print(f"Results will be published to [bold]{results_repo}[/bold]")
        # Read-only check first: an existing results repo that must be private
        # but is public stops the run before anything is written, including
        # the PR merges that --merge performs during discovery. A missing repo
        # is created after the source has loaded (see below).
        _prepare_destination(
            results_repo,
            private=args.private,
            allow_public=args.public,
            source_repo=args.dataset,
            label="results",
            create=False,
        )
    elif args.private or args.public:
        console.print("[dim]--private/--public have no effect with --no-publish.[/dim]")

    # --- Load dataset (cascading auto-detection) ---
    source_configs: list[str] = []
    source_output_columns: dict[str, str] = {}
    # config -> PR revision actually loaded (absent = main), for metadata.
    loaded_pr_revisions: dict[str, str] = {}
    # config -> older open PR numbers passed over for the newest one.
    duplicate_prs: dict[str, list[int]] = {}
    # config -> open PR numbers passed over because main changed after them.
    superseded_prs: dict[str, list[int]] = {}
    if args.configs and args.from_prs:
        # Explicit configs, taken from open PRs where one exists (newest PR
        # per config) and from main otherwise.
        config_names = list(args.configs)
        found, pr_revisions = discover_pr_configs(
            args.dataset,
            merge=merge,
            only=config_names,
            duplicates=duplicate_prs,
            main_configs=discover_configs(args.dataset),
            superseded=superseded_prs,
        )
        from_prs = bool(found)
        on_main = [c for c in config_names if c not in found]
        from_pr_text = ", ".join(
            f"{c} ({pr_revisions[c].replace('refs/pr/', '#')})" if c in pr_revisions else c
            for c in found
        )
        console.print(
            f"Selected {len(config_names)} configs: [bold]{len(found)} from PRs[/bold]"
            + (f" ({from_pr_text})" if found else "")
            + (f", [bold]{len(on_main)} from main[/bold] {on_main}" if on_main else "")
        )
        if not merge:
            loaded_pr_revisions = dict(pr_revisions)
        source_configs = list(config_names)
        ds, ocr_columns = load_config_dataset(
            args.dataset,
            config_names,
            split=args.split,
            pr_revisions=pr_revisions if not merge else None,
            source_output_columns=source_output_columns,
        )
    elif args.configs:
        # Explicit configs — use them directly
        config_names = args.configs
        source_configs = list(config_names)
        ds, ocr_columns = load_config_dataset(
            args.dataset,
            config_names,
            split=args.split,
            source_output_columns=source_output_columns,
        )
    elif args.columns:
        # Explicit columns — flat loading
        ds, ocr_columns = load_flat_dataset(args.dataset, split=args.split, columns=args.columns)
    elif args.from_prs:
        # Forced PR discovery. A config that changed on main after its newest
        # open PR is still judged, from main.
        pr_configs, pr_revisions = discover_pr_configs(
            args.dataset,
            merge=merge,
            duplicates=duplicate_prs,
            main_configs=discover_configs(args.dataset),
            superseded=superseded_prs,
        )
        config_names = pr_configs + list(superseded_prs)
        if not config_names:
            raise DatasetError("No configs found in open PRs")
        from_prs = bool(pr_configs)
        if not merge:
            loaded_pr_revisions = dict(pr_revisions)
        source_configs = list(config_names)
        from_main = f", {len(superseded_prs)} from main: {list(superseded_prs)}"
        console.print(
            f"Discovered {len(pr_configs)} configs from PRs: {pr_configs}"
            + (from_main if superseded_prs else "")
        )
        ds, ocr_columns = load_config_dataset(
            args.dataset,
            config_names,
            split=args.split,
            pr_revisions=pr_revisions if not merge else None,
            source_output_columns=source_output_columns,
        )
    else:
        # Auto-detect: PRs + main branch configs combined, fall back to flat
        main_configs = discover_configs(args.dataset)
        pr_configs, pr_revisions = discover_pr_configs(
            args.dataset,
            merge=merge,
            duplicates=duplicate_prs,
            main_configs=main_configs,
            superseded=superseded_prs,
        )
        if merge:
            # The merges can add or remove configs on main: read them again.
            main_configs = discover_configs(args.dataset)
        else:
            loaded_pr_revisions = dict(pr_revisions)

        # Combine: PR configs + main configs not already in PRs
        config_names = list(pr_configs)
        for mc in main_configs:
            if mc not in pr_configs:
                config_names.append(mc)

        if config_names:
            source_configs = list(config_names)
            if pr_configs:
                from_prs = True
                console.print(f"Auto-detected {len(pr_configs)} configs from PRs: {pr_configs}")
            if main_configs:
                main_only = [c for c in main_configs if c not in pr_configs]
                if main_only:
                    console.print(f"Auto-detected {len(main_only)} configs on main: {main_only}")
            ds, ocr_columns = load_config_dataset(
                args.dataset,
                config_names,
                split=args.split,
                pr_revisions=pr_revisions if pr_configs else None,
                source_output_columns=source_output_columns,
            )
        else:
            # No configs anywhere — fall back to flat loading
            ds, ocr_columns = load_flat_dataset(args.dataset, split=args.split)

    if not source_configs:
        source_output_columns = {column: column for column in ocr_columns}
    source_revisions = {c: loaded_pr_revisions.get(c, "main") for c in source_configs}
    _print_passed_over_prs(
        args.dataset, duplicate_prs, superseded_prs, loaded_pr_revisions, merge=merge
    )

    console.print(f"Loaded {len(ds)} samples with {len(ocr_columns)} models:")
    for col, model in ocr_columns.items():
        console.print(f"  {col} → {model}")

    # The judged sample: the sentinel counts, the text-cap warning, the
    # fingerprints and the coverage report use it in this order. judge visits
    # it in judging_order (below).
    judged_sample = sample_indices(len(ds), args.max_samples, args.seed)

    # --- Input integrity: sentinel outputs (issue #46) ---
    # Error sentinels (e.g. "[OCR ERROR]") are excluded from judging by
    # build_comparisons; here we count them per model for the metadata + card
    # and warn loudly when a model's run largely failed on this corpus. The
    # counts are over the judged sample, the only rows that can be judged, so
    # they agree with the coverage report. An output on a row outside the
    # sample does not change a model's status.
    model_stats = compute_model_stats(
        ds,
        ocr_columns,
        max_ocr_text_len=args.max_ocr_text_len,
        normalize=normalize,
        indices=judged_sample,
    )
    failed_outputs = failed_output_counts(model_stats)
    # A model whose every sampled output is a sentinel has no comparable OCR
    # output to judge. Keep it visible as FAILED, but never assign it an
    # arbitrary disconnected ELO/rank.
    # Partial failures remain rankable on their successful outputs with a
    # degraded warning, while the audit still blocks rates over its threshold.
    failed_models = sorted(
        stat.model for stat in model_stats if stat.n_rows > 0 and stat.n_sentinel == stat.n_rows
    )
    for stat in model_stats:
        if stat.sentinel_rate > SENTINEL_FLAG_RATE:
            if stat.model in failed_models:
                consequence = "this run is marked FAILED and receives no leaderboard rank"
            else:
                consequence = "its rank uses successful outputs only and is marked degraded"
            console.print(
                f"[yellow]⚠ {stat.model}: {stat.n_sentinel}/{stat.n_rows} outputs in the "
                f"judged sample are error sentinels ({stat.sentinel_rate:.0%}) — excluded "
                f"from judging; {consequence}.[/yellow]"
            )
        elif stat.n_sentinel:
            # Under the warning rate, but its rank still rests on fewer pages.
            console.print(
                f"Note: {stat.model}: {stat.n_sentinel}/{stat.n_rows} outputs in the judged "
                f"sample are error sentinels ({stat.sentinel_rate:.1%}). They are excluded "
                "from judging, so its rank leaves out those pages."
            )

    _warn_text_cap(ds, ocr_columns, judged_sample, args.max_ocr_text_len, normalize)

    model_names = sorted(set(ocr_columns.values()) - set(failed_models))
    current_models = set(model_names)

    model_specs = args.models or [default_judge_spec()]
    judges = [
        parse_judge_spec(
            spec,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            reasoning_effort=args.reasoning_effort,
        )
        for spec in model_specs
    ]
    is_jury = len(judges) > 1
    judge_names = [judge.name for judge in judges]
    _validate_unique_judge_names(judge_names)
    judge_spec_hashes = hash_judge_specs(model_specs)
    requested_max_samples = len(judged_sample)
    source_fingerprint = ""
    source_column_fingerprints: dict[str, str] = {}
    pair_provenance_hashes: dict[tuple[str, str], str] = {}
    if results_repo:
        source_fingerprint, source_column_fingerprints = evaluation_input_fingerprints(
            ds, ocr_columns, judged_sample
        )
        from itertools import combinations as _provenance_pairs

        for col_a, col_b in _provenance_pairs(ocr_columns, 2):
            pair = (min(col_a, col_b), max(col_a, col_b))
            pair_provenance_hashes[pair] = evaluation_provenance_hash(
                source_dataset=args.dataset,
                source_split=args.split,
                source_fingerprint=source_fingerprint,
                source_column_fingerprints={
                    column: source_column_fingerprints[column] for column in pair
                },
                source_columns={column: ocr_columns[column] for column in pair},
                source_output_columns={column: source_output_columns[column] for column in pair},
                judge_specs=model_specs,
                seed=args.seed,
                max_samples=requested_max_samples,
                prompt_hash=criteria_prompt_hash,
                judge_text_mode=args.judge_text_mode,
                max_ocr_text_len=args.max_ocr_text_len,
                judge_image_dim=args.judge_image_dim,
                max_tokens=args.max_tokens,
                min_chars=args.min_chars,
                reasoning_effort=args.reasoning_effort,
                both_orders=both_orders,
            )

    # Create or check the results repo after the source has loaded (a bad
    # dataset id leaves no empty repo) and before any judge call or checkpoint
    # (push_to_hub would otherwise create a missing repo with the account's
    # default visibility, usually public).
    if results_repo:
        _prepare_destination(
            results_repo,
            private=args.private,
            allow_public=args.public,
            source_repo=args.dataset,
            label="results",
        )

    # --- Incremental: load existing comparisons ---
    existing_results: list[ComparisonResult] = []
    # Comparisons outside this invocation's rankable model set (subset/retired
    # configs or currently failed models) are excluded from the current ELO fit
    # but preserved on Hub. A rerun must never erase judged history.
    preserved_out_of_grid_results: list[ComparisonResult] = []
    existing_meta_rows: list[dict] = []
    # Maps (canonical_pair, sample_idx, first_model) -> {judge_name: canonical_verdict}
    # for already-judged vote rows, so resume skips completed individual votes/orders
    # and tops up only missing orders or missing judges in a jury.
    existing_votes_by_order: dict[tuple[tuple[str, str], int, str], dict[str, str]] = {}
    # Maps (p0, p1, sample_idx) -> set of completed first_model names (or "" for
    # auto-ties) passed to build_comparisons.
    skip_orders: dict[tuple[str, str, int], set[str]] = {}
    # Pages that already have partial votes (missing jury judges or reverse order)
    # so adaptive stopping does not halt before later batches repair them.
    incomplete_stored_pages: set[int] = set()
    all_judge_name_set = set(judge_names)

    if results_repo and not args.full_rejudge:
        # Resume path. Existing comparisons include any pushed by a checkpoint
        # (see --checkpoint-every), so a killed run relaunched WITHOUT
        # --full-rejudge picks up where it left off instead of re-judging.
        #
        # The skip is (pair, sample_idx)-level: a pair judged on only some
        # samples before the kill is TOPPED UP on the samples it hasn't been
        # judged on yet, rather than being dropped wholesale. This matters for
        # adaptive runs, where a checkpoint can persist a pair at (say) 3/50
        # samples — a pair-level skip would freeze it there forever.
        # --full-rejudge forces a clean re-run (ignores all existing).
        existing_results = load_existing_comparisons(results_repo)
        # Comparisons outside the rankable current grid cannot enter this ELO
        # fit, but remain part of the durable Hub history and are re-published
        # alongside current-grid rows.
        preserved_out_of_grid_results = [
            result
            for result in existing_results
            if result.model_a not in current_models or result.model_b not in current_models
        ]
        existing_results = [
            result
            for result in existing_results
            if result.model_a in current_models and result.model_b in current_models
        ]

        # The metadata config is an append-only run history.
        existing_meta_rows = load_existing_metadata(results_repo)

        if preserved_out_of_grid_results:
            console.print(
                f"[yellow]Preserving {len(preserved_out_of_grid_results)} historical "
                "comparison(s) outside the rankable current model set; "
                "they are excluded from this ELO fit.[/yellow]"
            )
            logger.info(
                "preserving_out_of_grid_comparisons",
                repo=results_repo,
                n=len(preserved_out_of_grid_results),
            )

        if existing_results or preserved_out_of_grid_results:
            # Every existing row (both in-grid and preserved out-of-grid) must
            # carry provenance so incompatible runs are never silently mixed.
            all_existing = existing_results + preserved_out_of_grid_results
            if any(not result.provenance_hash for result in all_existing):
                console.print(
                    f"[red]Error:[/red] existing comparisons in "
                    f"[bold]{results_repo}[/bold] lack resume provenance. They were "
                    "written by an older ocr-bench version (or an incomplete unsafe "
                    "checkpoint), so their sample indices cannot be verified against "
                    "the current source. Use [bold]--full-rejudge[/bold] once to "
                    "replace them with provenance-stamped results."
                )
                sys.exit(1)
            mismatched = []
            for result in existing_results:
                pair = (
                    min(result.col_a, result.col_b),
                    max(result.col_a, result.col_b),
                )
                expected = pair_provenance_hashes.get(pair)
                if expected is None or result.provenance_hash != expected:
                    mismatched.append(result)
            if mismatched:
                recorded = ", ".join(sorted({result.provenance_hash[:12] for result in mismatched}))
                console.print(
                    f"[red]Error:[/red] resume provenance mismatch for "
                    f"[bold]{results_repo}[/bold] — existing comparison hash(es) "
                    f"{recorded}. The "
                    "source repo/config/split/fingerprint, judge or jury, sampling, "
                    "prompt, presentation order, or preprocessing changed. Re-run with "
                    "the original settings, or use [bold]--full-rejudge[/bold]."
                    + _previous_order_mode_hint(existing_meta_rows, both_orders)
                    + _previous_judge_hint(existing_meta_rows, args.models)
                )
                sys.exit(1)
            if preserved_out_of_grid_results and not existing_results:
                # No in-grid pair hash could be checked directly; verify the
                # stored run metadata matches this invocation's invariant settings
                # so disjoint model subsets cannot silently mix incompatible runs.
                latest_meta = existing_meta_rows[-1] if existing_meta_rows else None
                meta_ok = False
                if latest_meta is not None:
                    raw_hashes = latest_meta.get("judge_spec_hashes")
                    try:
                        stored_hashes = (
                            json.loads(raw_hashes) if isinstance(raw_hashes, str) else raw_hashes
                        )
                    except json.JSONDecodeError:
                        stored_hashes = None
                    meta_ok = (
                        latest_meta.get("source_dataset") == args.dataset
                        and latest_meta.get("source_split") == args.split
                        and latest_meta.get("source_fingerprint") == source_fingerprint
                        and stored_hashes == judge_spec_hashes
                        and latest_meta.get("prompt_hash") == criteria_prompt_hash
                        and latest_meta.get("judge_text_mode") == args.judge_text_mode
                        and latest_meta.get("max_ocr_text_len") == args.max_ocr_text_len
                        and latest_meta.get("judge_image_dim") == args.judge_image_dim
                        and latest_meta.get("min_chars") == args.min_chars
                        and latest_meta.get("preprocessing_version") == PREPROCESSING_VERSION
                        and latest_meta.get("reasoning_effort") == args.reasoning_effort
                        and bool(latest_meta.get("both_orders")) == both_orders
                        and latest_meta.get("seed") == args.seed
                        and latest_meta.get("max_samples") == requested_max_samples
                    )
                if not meta_ok:
                    console.print(
                        f"[red]Error:[/red] resume provenance mismatch for preserved "
                        f"comparisons in [bold]{results_repo}[/bold]. The source, judge, "
                        "sampling, prompt, presentation order, or preprocessing does not "
                        "match the existing repo metadata. Use a separate "
                        "[bold]--save-results[/bold] repo or [bold]--full-rejudge[/bold]."
                        + _previous_order_mode_hint(existing_meta_rows, both_orders)
                        + _previous_judge_hint(existing_meta_rows, args.models)
                    )
                    sys.exit(1)

            if existing_results:
                existing_model_pairs: set[tuple[str, str]] = set()
                for r in existing_results:
                    p0, p1 = _normalize_pair(r.model_a, r.model_b)
                    existing_model_pairs.add((p0, p1))
                    if r.agreement == "auto":
                        skip_orders.setdefault((p0, p1, r.sample_idx), set()).add("")
                        continue
                    winner = _unswap_winner(r.winner, r.swapped)
                    if winner == "A":
                        canonical_verdict = r.model_a
                    elif winner == "B":
                        canonical_verdict = r.model_b
                    else:
                        canonical_verdict = "tie"
                    if not both_orders:
                        # Single-order mode needs one vote per (pair, sample, judge)
                        # regardless of which display order an existing row recorded.
                        first_model = p1 if display_swapped(args.seed, r.sample_idx, p0, p1) else p0
                    elif r.shown_first == "A":
                        first_model = r.model_a
                    elif r.shown_first == "B":
                        first_model = r.model_b
                    else:
                        # Legacy row without shown_first cannot be mapped to one order
                        # in both-order mode; provenance checks reject mixed repos.
                        continue
                    covered_judges = [r.judge_model] if r.judge_model else judge_names
                    order_votes = existing_votes_by_order.setdefault(
                        ((p0, p1), r.sample_idx, first_model), {}
                    )
                    for jname in covered_judges:
                        order_votes[jname] = canonical_verdict

                for (
                    (p0, p1),
                    sample_idx,
                    first_model,
                ), order_votes in existing_votes_by_order.items():
                    if all_judge_name_set.issubset(order_votes):
                        skip_orders.setdefault((p0, p1, sample_idx), set()).add(first_model)

                # Populate incomplete_stored_pages for adaptive-resume guard.
                for (
                    _pair,
                    sample_idx,
                    _first_model,
                ), order_votes in existing_votes_by_order.items():
                    if not all_judge_name_set.issubset(order_votes):
                        incomplete_stored_pages.add(sample_idx)
                if both_orders:
                    for (p0, p1), sample_idx in {
                        (pair, sidx) for pair, sidx, _ in existing_votes_by_order
                    }:
                        pair_done = skip_orders.get((p0, p1, sample_idx), set())
                        if "" not in pair_done and (p0 not in pair_done or p1 not in pair_done):
                            incomplete_stored_pages.add(sample_idx)

                console.print(
                    f"\nIncremental mode: {len(existing_results)} reusable existing "
                    f"comparisons across {len(existing_model_pairs)} model pairs — skipping "
                    "already-judged votes, topping up the rest."
                )
                no_display_order = sum(
                    1 for r in existing_results if r.agreement != "auto" and not r.shown_first
                )
                if no_display_order:
                    console.print(
                        f"[yellow]Note:[/yellow] {no_display_order} of them have no recorded "
                        "display order: an earlier ocr-bench version judged them. If that "
                        "run was adaptive or was resumed, a pair of models could be shown the "
                        "same way round on most of its pages. They are kept as they are; "
                        "[bold]--full-rejudge[/bold] judges them again."
                    )
            else:
                console.print(
                    "\nNo existing comparisons match the current model grid; "
                    "starting its judge run while preserving out-of-grid history."
                )
        else:
            console.print("\nNo existing comparisons found — full judge run.")

    publication_model_names = sorted(
        current_models
        | {
            model
            for result in preserved_out_of_grid_results
            for model in (result.model_a, result.model_b)
        }
    )

    console.print(f"Judge criteria: [bold]{criteria}[/bold] (prompt {criteria_prompt_hash})")
    logger.info("judge_criteria", criteria=criteria, prompt_hash=criteria_prompt_hash)

    truncated_judge_calls = 0
    per_model_judge_failures: dict[str, int] = {}

    def _judge_work(
        sub_work: list[tuple[Comparison, list[JudgeBackend]]],
    ) -> tuple[list[ComparisonResult], int, int]:
        """Run missing judge calls on ``sub_work``, emitting one row per judge vote.

        Returns ``(results, attempted_judge_calls, auto_tie_count)``. Auto-ties
        never reach a judge and emit a single row with ``agreement="auto"``,
        ``shown_first=""``, ``judge_model=""``, and ``finish_reason=""``.
        """
        nonlocal truncated_judge_calls

        # Batch calls per judge backend to preserve concurrency inside judge.judge().
        comps_by_judge: dict[int, list[tuple[int, Comparison]]] = {}
        judge_id_to_idx = {id(j): idx for idx, j in enumerate(judges)}
        for work_idx, (comp, target_judges) in enumerate(sub_work):
            if comp.auto_result is not None:
                continue
            for judge in target_judges:
                j_idx = judge_id_to_idx[id(judge)]
                comps_by_judge.setdefault(j_idx, []).append((work_idx, comp))

        outputs_by_slot: dict[tuple[int, int], dict] = {}
        fatal_exc: FatalJudgeError | None = None
        for j_idx, indexed_comps in comps_by_judge.items():
            judge = judges[j_idx]
            try:
                judge_outputs = judge.judge([comp for _, comp in indexed_comps])
            except FatalJudgeError as exc:
                fatal_exc = exc
                break
            for (work_idx, _), out in zip(indexed_comps, judge_outputs, strict=True):
                if out.get("finish_reason") == "length":
                    truncated_judge_calls += 1
                outputs_by_slot[(work_idx, j_idx)] = out

        emitted: list[ComparisonResult] = []
        attempted_calls = 0
        auto_count = 0

        for work_idx, (comp, target_judges) in enumerate(sub_work):
            prov_hash = pair_provenance_hashes.get(tuple(sorted((comp.col_a, comp.col_b))), "")
            if comp.auto_result is not None:
                if fatal_exc is not None:
                    continue
                auto_count += 1
                auto_winner: Winner = "tie"
                raw_auto_winner = comp.auto_result["winner"]
                if raw_auto_winner == "A":
                    auto_winner = "A"
                elif raw_auto_winner == "B":
                    auto_winner = "B"
                emitted.append(
                    ComparisonResult(
                        sample_idx=comp.sample_idx,
                        model_a=comp.model_a,
                        model_b=comp.model_b,
                        winner=auto_winner,
                        reason=comp.auto_result.get("reason", ""),
                        agreement=comp.auto_result.get("agreement", "auto"),
                        swapped=False,
                        shown_first="",
                        text_a=comp.text_a,
                        text_b=comp.text_b,
                        col_a=comp.col_a,
                        col_b=comp.col_b,
                        truncated_a=comp.truncated_a,
                        truncated_b=comp.truncated_b,
                        provenance_hash=prov_hash,
                        judge_model="",
                        finish_reason="",
                    )
                )
                p0, p1 = _normalize_pair(comp.model_a, comp.model_b)
                skip_orders.setdefault((p0, p1, comp.sample_idx), set()).add("")
                continue

            if fatal_exc is None:
                attempted_calls += len(target_judges)
            p0, p1 = _normalize_pair(comp.model_a, comp.model_b)
            first_model = comp.model_b if comp.swapped else comp.model_a
            order_key = ((p0, p1), comp.sample_idx, first_model)
            combined_votes = dict(existing_votes_by_order.get(order_key, {}))

            valid_slots: list[tuple[JudgeBackend, dict, str]] = []
            for judge in target_judges:
                j_idx = judge_id_to_idx[id(judge)]
                if fatal_exc is not None and (work_idx, j_idx) not in outputs_by_slot:
                    continue
                out = outputs_by_slot.get((work_idx, j_idx), {})
                raw_winner = out.get("winner", "")
                if not out or out.get("agreement") == "0/0" or raw_winner not in VALID_WINNERS:
                    per_model_judge_failures[comp.model_a] = (
                        per_model_judge_failures.get(comp.model_a, 0) + 1
                    )
                    per_model_judge_failures[comp.model_b] = (
                        per_model_judge_failures.get(comp.model_b, 0) + 1
                    )
                    continue
                unswapped = _unswap_winner(raw_winner, comp.swapped)
                if unswapped == "A":
                    canonical_verdict = comp.model_a
                elif unswapped == "B":
                    canonical_verdict = comp.model_b
                else:
                    canonical_verdict = "tie"
                combined_votes[judge.name] = canonical_verdict
                valid_slots.append((judge, out, canonical_verdict))

            vote_counts = Counter(combined_votes.values())
            for judge, out, canonical_verdict in valid_slots:
                agreement = f"{vote_counts[canonical_verdict]}/{len(judges)}" if is_jury else "1/1"
                emitted.append(
                    ComparisonResult(
                        sample_idx=comp.sample_idx,
                        model_a=comp.model_a,
                        model_b=comp.model_b,
                        winner=out["winner"],
                        reason=out.get("reason", ""),
                        agreement=agreement,
                        swapped=comp.swapped,
                        shown_first=_shown_first(comp),
                        text_a=comp.text_a,
                        text_b=comp.text_b,
                        col_a=comp.col_a,
                        col_b=comp.col_b,
                        truncated_a=comp.truncated_a,
                        truncated_b=comp.truncated_b,
                        provenance_hash=prov_hash,
                        judge_model=judge.name,
                        finish_reason=out.get("finish_reason", ""),
                    )
                )
                existing_votes_by_order.setdefault(order_key, {})[judge.name] = canonical_verdict
                if all_judge_name_set.issubset(existing_votes_by_order[order_key]):
                    skip_orders.setdefault((p0, p1, comp.sample_idx), set()).add(first_model)

        if fatal_exc is not None:
            new_results.extend(emitted)
            raise fatal_exc

        return emitted, attempted_calls, auto_count

    # Set when the run stops because it hit --max-comparisons with unjudged
    # pairs still remaining (vs converging or finishing all samples).
    budget_exhausted = False

    # --- Unified balanced page-batch judging loop ---
    # Visit the sample in a seeded random order so a budget or convergence stop
    # leaves a random subset of pages rather than the end of a sorted dataset.
    all_indices = judging_order(judged_sample, args.seed)
    n_pairs = len(model_names) * (len(model_names) - 1) // 2
    batch_samples = 5 if adaptive else max(5, args.concurrency)
    min_before_check = max(3 * n_pairs, 20)
    already_converged = False

    if is_jury:
        console.print(f"\nJury mode: {len(judges)} judges")
    if adaptive:
        console.print(
            f"\n[bold]Adaptive mode[/bold]: {len(all_indices)} samples, "
            f"{n_pairs} pairs, batch size {batch_samples}, "
            f"checking after {min_before_check} comparisons"
        )
    else:
        for judge in judges:
            console.print(f"\nRunning judge: {judge.name}")
    if max_comparisons is not None:
        console.print(f"Budget: stop after {max_comparisons} judge calls")

    new_results: list[ComparisonResult] = []
    total_comparisons = 0  # judge calls attempted this run (auto-ties excluded)
    last_checkpoint = 0
    n_auto_total = 0

    stored_pages = {result.sample_idx for result in existing_results}
    n_existing_pairs = _unique_pair_count(existing_results)
    looked_at_stored_results = not adaptive
    # Auto-tie-only batches encountered after total_comparisons hits
    # max_comparisons. Held back until the rest of the sample is checked:
    # discarded if any later batch has a judgeable pair (budget exhausted),
    # recorded after the loop if no judgeable pairs remain.
    trailing_auto_batches: list[list[tuple[Comparison, list[JudgeBackend]]]] = []

    try:
        for batch_num, batch_start in enumerate(range(0, len(all_indices), batch_samples)):
            batch_indices = all_indices[batch_start : batch_start + batch_samples]
            batch_comps = build_comparisons(
                ds,
                ocr_columns,
                indices=batch_indices,
                seed=args.seed,
                min_chars=args.min_chars,
                prompt_template=prompt_template,
                max_ocr_text_len=args.max_ocr_text_len,
                judge_image_dim=args.judge_image_dim,
                normalize=normalize,
                both_orders=both_orders,
                skip_orders=skip_orders or None,
            )
            if not batch_comps:
                continue

            # Expand each batch comparison into (comp, missing_judges) work items
            # so partial jury resumes only dispatch judges that have not yet voted.
            work_items: list[tuple[Comparison, list[JudgeBackend]]] = []
            for comp in batch_comps:
                if comp.auto_result is not None:
                    work_items.append((comp, []))
                    continue
                p0, p1 = _normalize_pair(comp.model_a, comp.model_b)
                first_model = comp.model_b if comp.swapped else comp.model_a
                done_judges = existing_votes_by_order.get(((p0, p1), comp.sample_idx, first_model))
                missing_judges = (
                    [j for j in judges if j.name not in done_judges]
                    if done_judges
                    else list(judges)
                )
                if missing_judges:
                    work_items.append((comp, missing_judges))
            if not work_items:
                continue

            # This is the first batch with work left: every batch before it is
            # complete. When every stored comparison is on a page of those earlier
            # batches, the stored comparisons are exactly the first batches of the
            # visiting order, and they end at the end of a batch: the point where a
            # run looks at the stopping rule. Look at it now, so a rerun of a board
            # that already meets the rule makes no judge call.
            #
            # In every other case the batch is judged first and the rule is checked
            # at its end, as in a run that was never stopped (partly judged batch
            # after a budget stop or checkpoint kill, added model, earlier failed
            # batch, or results stored in another visiting order).
            if not looked_at_stored_results:
                looked_at_stored_results = True
                pages_of_earlier_batches = set(all_indices[:batch_start])
                if n_existing_pairs >= min_before_check and stored_pages.issubset(
                    pages_of_earlier_batches
                ):
                    resumed_board = compute_elo(existing_results, model_names)
                    if rankings_resolved(resumed_board):
                        console.print(_ALREADY_MEETS_STOPPING_RULE + _HOW_TO_JUDGE_MORE)
                        already_converged = True
                        break

            # Global budget: make at most N judge calls. The run stops at the last
            # judge call that fits; the items built after it are dropped,
            # auto-ties included. With the random visiting order above, they come
            # from random pages.
            if max_comparisons is not None:
                remaining_budget = max_comparisons - total_comparisons
                if remaining_budget <= 0:
                    if any(target_judges for _, target_judges in work_items):
                        budget_exhausted = True
                        trailing_auto_batches.clear()
                        break
                    trailing_auto_batches.append(work_items)
                    continue
                work_items, hit_budget = _trim_work_to_budget(work_items, remaining_budget)
                if hit_budget:
                    budget_exhausted = True
                elif sum(len(t) for _, t in work_items) == remaining_budget:
                    # Exact budget boundary: defer any trailing auto-ties in this
                    # batch until we know whether a later batch still has judgeable
                    # work (in which case budget_exhausted discards them).
                    last_judged = max((i for i, (_, t) in enumerate(work_items) if t), default=-1)
                    if last_judged >= 0 and last_judged + 1 < len(work_items):
                        trailing_auto_batches.append(work_items[last_judged + 1 :])
                        work_items = work_items[: last_judged + 1]
                if not work_items:
                    break

            # Judge in chunks when checkpoint_every is smaller than one batch
            # (common in tests or tiny checkpoint intervals), otherwise one call.
            batch_results_count = 0
            for sub_work in _chunk_work_items(work_items, checkpoint_every):
                sub_results, sub_attempted, sub_auto = _judge_work(sub_work)
                new_results.extend(sub_results)
                batch_results_count += len(sub_results)
                n_auto_total += sub_auto
                total_comparisons += sub_attempted

                if (
                    checkpoint_every
                    and results_repo
                    and total_comparisons - last_checkpoint >= checkpoint_every
                ):
                    _refresh_jury_agreements(
                        existing_results + new_results,
                        existing_votes_by_order,
                        len(judges),
                        both_orders,
                        args.seed,
                    )
                    if _checkpoint(
                        results_repo,
                        existing_results + new_results + preserved_out_of_grid_results,
                        publication_model_names,
                    ):
                        last_checkpoint = total_comparisons

            total = len(existing_results) + len(new_results)
            console.print(f"  Batch {batch_num + 1}: {batch_results_count} new, {total} total")

            if budget_exhausted:
                break

            accumulated = existing_results + new_results
            later_pages = set(all_indices[batch_start + len(batch_indices) :])
            has_unrepaired_later = bool(incomplete_stored_pages & later_pages)
            if (
                adaptive
                and not has_unrepaired_later
                and _unique_pair_count(accumulated) >= min_before_check
            ):
                board = compute_elo(accumulated, model_names)

                if board.elo_ci:
                    console.print("  CI gaps:")
                    for (hi_model, _), (lo_model, _) in pairwise(board.ranked):
                        hi_ci = board.elo_ci.get(hi_model)
                        lo_ci = board.elo_ci.get(lo_model)
                        if hi_ci is None or lo_ci is None:
                            continue
                        gap = hi_ci[0] - lo_ci[1]
                        resolved = (
                            board.has_enough_pages_to_resolve(hi_model)
                            and board.has_enough_pages_to_resolve(lo_model)
                            and gap > 0
                        )
                        status = (
                            "[green]ok[/green]"
                            if resolved
                            else f"[yellow]overlap {-gap:.0f}[/yellow]"
                        )
                        console.print(f"    {hi_model} vs {lo_model}: gap={gap:+.0f} {status}")

                if rankings_resolved(board):
                    remaining = len(all_indices) - batch_start - len(batch_indices)
                    orders_per_pair = 2 if both_orders else 1
                    skipped_calls = remaining * n_pairs * orders_per_pair * len(judges)
                    console.print(
                        f"[green]Adaptive stopping criteria met after {total} vote rows! "
                        f"Skipped up to ~{skipped_calls} remaining judge calls.[/green]"
                    )
                    break
    except FatalJudgeError:
        if checkpoint_every and results_repo and new_results:
            _refresh_jury_agreements(
                existing_results + new_results,
                existing_votes_by_order,
                len(judges),
                both_orders,
                args.seed,
            )
            _checkpoint(
                results_repo,
                existing_results + new_results + preserved_out_of_grid_results,
                publication_model_names,
            )
        raise

    if not budget_exhausted and trailing_auto_batches:
        for auto_batch in trailing_auto_batches:
            auto_results, _, sub_auto = _judge_work(auto_batch)
            n_auto_total += sub_auto
            new_results.extend(auto_results)

    if budget_exhausted:
        console.print(
            f"\n[yellow]Budget reached ({total_comparisons} judge calls) — "
            f"stopping and publishing.[/yellow]"
        )

    judged_valid = len(new_results) - n_auto_total
    if total_comparisons > 0:
        console.print(f"\n{judged_valid}/{total_comparisons} valid comparisons")
    if n_auto_total:
        console.print(f"[dim]{n_auto_total} identical outputs auto-tied (no judge call)[/dim]")

    if truncated_judge_calls > 0:
        console.print(
            f"[yellow]⚠ {truncated_judge_calls} judge call(s) were truncated at "
            f"--max-tokens {args.max_tokens} (finish_reason='length').[/yellow] "
            "Consider raising --max-tokens or adjusting --reasoning-effort."
        )
        logger.warning(
            "judge_calls_truncated",
            truncated_calls=truncated_judge_calls,
            max_tokens=args.max_tokens,
        )
    failed_judge_comparisons = total_comparisons - judged_valid
    if failed_judge_comparisons > 0:
        breakdown = ", ".join(
            f"{model}: {count}"
            for model, count in sorted(
                per_model_judge_failures.items(), key=lambda kv: (-kv[1], kv[0])
            )
        )
        detail = f" (by model: {breakdown})" if breakdown else ""
        console.print(
            f"[yellow]⚠ {failed_judge_comparisons}/{total_comparisons} comparison(s) "
            f"returned no valid judge verdict{detail}.[/yellow]"
        )
        logger.warning(
            "judge_comparisons_failed",
            failed_comparisons=failed_judge_comparisons,
            total_comparisons=total_comparisons,
            failures_by_model=dict(per_model_judge_failures),
        )

    # If we attempted judge calls and not a single one returned a valid verdict,
    # fail loudly instead of publishing an all-1500 auto-tie-only or stale board.
    if total_comparisons > 0 and judged_valid == 0:
        console.print(
            f"[red]Error:[/red] 0/{total_comparisons} judge calls returned a valid verdict — "
            "aborting without publishing."
        )
        sys.exit(1)

    if not new_results and not existing_results:
        console.print("[yellow]No valid comparisons — check that OCR columns have text.[/yellow]")
        return

    if not new_results and existing_results and not already_converged:
        console.print("[green]All pairs already judged — refitting leaderboard.[/green]")

    # --- Merge existing + new, compute ELO ---
    all_results = existing_results + new_results
    _refresh_jury_agreements(
        all_results, existing_votes_by_order, len(judges), both_orders, args.seed
    )
    board = compute_elo(all_results, model_names)
    order_diag = compute_order_bias_diagnostics(all_results)
    coverage = model_coverage(ds, ocr_columns, judged_sample, all_results)
    console.print()
    print_leaderboard(
        board,
        failed_models,
        failed_outputs,
        coverage=coverage,
    )
    if order_diag.both_order_pairs > 0:
        diag_parts = [f"{order_diag.both_order_pairs} both-order pairs"]
        if order_diag.order_consistency is not None:
            diag_parts.append(f"consistency {order_diag.order_consistency:.1%}")
        if order_diag.hard_flip_rate is not None:
            diag_parts.append(f"hard flip rate {order_diag.hard_flip_rate:.1%}")
        if order_diag.first_shown_win_rate is not None:
            diag_parts.append(f"first-shown win rate {order_diag.first_shown_win_rate:.1%}")
        console.print(f"[dim]Order bias: {', '.join(diag_parts)}[/dim]")
    elif order_diag.first_shown_win_rate is not None:
        console.print(
            f"[dim]Order bias: first-shown win rate {order_diag.first_shown_win_rate:.1%}[/dim]"
        )

    if budget_exhausted:
        unresolved = _unresolved_adjacent_pairs(board)
        logger.warning(
            "budget_exhausted",
            limit=max_comparisons,
            judged=total_comparisons,
            unresolved_pairs=unresolved,
        )
        if unresolved:
            console.print("[yellow]Unresolved rankings at budget stop:[/yellow]")
            for pair in unresolved:
                console.print(f"  [yellow]{pair}[/yellow]")

    # --- Publish ---
    if results_repo:
        metadata = EvalMetadata(
            source_dataset=args.dataset,
            source_split=args.split,
            source_fingerprint=source_fingerprint,
            source_column_fingerprints=source_column_fingerprints,
            source_configs=source_configs,
            source_revisions=source_revisions,
            source_columns=ocr_columns,
            source_output_columns=source_output_columns,
            judge_models=judge_names,
            judge_spec_hashes=judge_spec_hashes,
            seed=args.seed,
            max_samples=requested_max_samples,
            total_comparisons=total_comparisons,
            valid_comparisons=judged_valid,
            max_comparisons=max_comparisons,
            budget_exhausted=budget_exhausted,
            auto_tied=n_auto_total,
            from_prs=from_prs,
            failed_outputs=failed_outputs,
            failed_models=failed_models,
            model_coverage={m: c.to_dict() for m, c in coverage.items()},
            criteria=criteria,
            prompt_hash=criteria_prompt_hash,
            max_ocr_text_len=args.max_ocr_text_len,
            judge_image_dim=args.judge_image_dim,
            judge_text_mode=args.judge_text_mode,
            min_chars=args.min_chars,
            adaptive=adaptive,
            both_orders=both_orders,
            both_order_pairs=order_diag.both_order_pairs,
            order_consistency=order_diag.order_consistency,
            hard_flip_rate=order_diag.hard_flip_rate,
            first_shown_win_rate=order_diag.first_shown_win_rate,
            reasoning_effort=args.reasoning_effort,
            judge_failures_by_model=dict(per_model_judge_failures),
            judge_truncated_calls=truncated_judge_calls,
            ocr_bench_version=__version__,
        )
        publish_results(
            results_repo,
            board,
            metadata,
            existing_metadata=existing_meta_rows,
            license_id=args.license,
            preserved_comparisons=preserved_out_of_grid_results,
        )
        console.print(f"\nResults published to [bold]{results_repo}[/bold]")
        _refresh_viewer_space(results_repo)


def _print_job_summary(jobs: list[JobRun]) -> list[JobRun]:
    """Print a per-job status line after a run (failures in red).

    Returns the jobs that did not complete, so callers can decide what to do.
    """
    from ocr_bench.run import failed_jobs

    for job in jobs:
        if job.status == "completed":
            console.print(f"  [green]✓[/green] {job.model_slug}: {job.status}")
        else:
            console.print(f"  [red]✗ {job.model_slug}: {job.status}[/red]")
    failed = failed_jobs(jobs)
    if failed:
        console.print(
            f"\n[bold red]{len(failed)} of {len(jobs)} job(s) did not complete.[/bold red]"
        )
    else:
        console.print(f"\n[bold green]All {len(jobs)} job(s) completed.[/bold green]")
    return failed


def cmd_run(args: argparse.Namespace) -> list[JobRun]:
    """Launch OCR models on a dataset via HF Jobs. Returns the launched jobs."""
    from ocr_bench.run import (
        DEFAULT_MODELS,
        MODEL_REGISTRY,
        build_script_args,
        launch_ocr_jobs,
        poll_jobs,
        resolve_launch_settings,
    )

    # --list-models
    if args.list_models:
        table = Table(title="Available OCR Models", show_lines=True)
        table.add_column("Slug", style="cyan bold")
        table.add_column("Model ID")
        table.add_column("Size", justify="right")
        table.add_column("Default GPU", justify="center")

        for slug in sorted(MODEL_REGISTRY):
            cfg = MODEL_REGISTRY[slug]
            default = " (default)" if slug in DEFAULT_MODELS else ""
            gpu = cfg.default_flavor + (" (image-mode)" if cfg.image else "")
            table.add_row(slug + default, cfg.model_id, cfg.size, gpu)

        console.print(table)
        console.print(f"\nDefault set: {', '.join(DEFAULT_MODELS)}")
        return []

    if not args.input_dataset or not args.output_repo:
        console.print(
            "[red]Error:[/red] run requires INPUT_DATASET and OUTPUT_REPO "
            "unless --list-models is used."
        )
        raise SystemExit(2)

    selected = args.models or DEFAULT_MODELS
    for slug in selected:
        if slug not in MODEL_REGISTRY:
            console.print(f"[red]Unknown model: {slug}[/red]")
            console.print(f"Available: {', '.join(MODEL_REGISTRY.keys())}")
            sys.exit(1)

    console.print("\n[bold]OCR Benchmark Run[/bold]")
    console.print(f"  Source:  {args.input_dataset}")
    console.print(f"  Output:  {args.output_repo}")
    console.print(f"  Models:  {', '.join(selected)}")
    if args.max_samples:
        console.print(f"  Samples: {args.max_samples} per model")
    console.print()

    # Dry run
    if args.dry_run:
        console.print("[bold yellow]DRY RUN[/bold yellow] — no jobs will be launched\n")
        for slug in selected:
            cfg = MODEL_REGISTRY[slug]
            settings = resolve_launch_settings(cfg, flavor_override=args.flavor)
            script_args = build_script_args(
                args.input_dataset,
                args.output_repo,
                slug,
                split=args.split,
                max_samples=args.max_samples,
                shuffle=args.shuffle,
                seed=args.seed,
                extra_args=cfg.default_args or None,
            )
            console.print(f"[cyan]{slug}[/cyan] ({cfg.model_id})")
            console.print(f"  Flavor:  {settings['flavor']}")
            console.print(f"  Timeout: {args.timeout}")
            if "image" in settings:
                source = "registry" if cfg.image else "script header"
                console.print(f"  Image:   {settings['image']} ({source})")
            if "python" in settings:
                console.print(f"  Python:  {settings['python']}")
            if "env" in settings:
                console.print(f"  Env:     {settings['env']}")
            console.print(f"  Script:  {cfg.script}")
            console.print(f"  Args:    {' '.join(script_args)}")
            console.print()
        console.print("Remove --dry-run to launch these jobs.")
        return []

    # The recipes push their outputs with push_to_hub, which would create a
    # missing output repo with the account's default visibility (usually
    # public), so create or check it before launching.
    _check_visibility_flags(args)
    _prepare_destination(
        args.output_repo,
        private=args.private,
        allow_public=args.public,
        source_repo=args.input_dataset,
        label="output",
    )

    # Launch
    jobs = launch_ocr_jobs(
        args.input_dataset,
        args.output_repo,
        models=selected,
        max_samples=args.max_samples,
        split=args.split,
        shuffle=args.shuffle,
        seed=args.seed,
        flavor_override=args.flavor,
        timeout=args.timeout,
        private=args.private,
        allow_public=args.public,
    )

    console.print(f"\n[green]{len(jobs)} jobs launched.[/green]")
    for job in jobs:
        console.print(f"  [cyan]{job.model_slug}[/cyan]: {job.job_url}")

    if not args.no_wait:
        console.print("\n[bold]Waiting for jobs to complete...[/bold]")
        poll_jobs(jobs)
        console.print("\n[bold]Job results:[/bold]")
        failed = _print_job_summary(jobs)
        if not failed:
            console.print("\nEvaluate:")
            console.print(f"  ocr-bench judge {args.output_repo}")
    else:
        console.print("\nJobs running in background.")
        console.print("Check status at: https://huggingface.co/settings/jobs")
        console.print(f"When complete: ocr-bench judge {args.output_repo}")

    return jobs


def cmd_view(args: argparse.Namespace) -> None:
    """Launch the FastAPI + HTMX results viewer."""
    try:
        import uvicorn

        from ocr_bench.web import create_app
    except ImportError:
        console.print(
            "[red]Error:[/red] FastAPI/uvicorn not installed. "
            "Install the viewer extra: [bold]pip install ocr-bench\\[viewer][/bold]"
        )
        sys.exit(1)

    console.print(f"Loading results from [bold]{args.results}[/bold]...")
    app = create_app(args.results, output_path=args.output)
    console.print(f"Starting viewer at [bold]http://{args.host}:{args.port}[/bold]")
    uvicorn.run(app, host=args.host, port=args.port)


def _print_share_board(title: str, rows: list[dict]) -> None:
    table = Table(title=title)
    for column in ("Rank", "Model", "ELO", "95% CI", "Pages", "Status"):
        table.add_column(column)
    for row in rows:
        ci = f"{row['elo_low']}–{row['elo_high']}" if row.get("elo_low") is not None else "—"
        table.add_row(
            str(row["rank"] or "—"),
            row["model"],
            str(row["elo"] if row["elo"] is not None else "—"),
            ci,
            str(row["pages"]),
            row.get("status", ""),
        )
    console.print(table)


def cmd_share(args: argparse.Namespace) -> None:
    """Write a scores-only board from a results repo to a separate repo."""
    from ocr_bench.share import (
        hub_model_sizes,
        load_private_evaluation,
        plan_share,
        push_share,
        write_local,
    )

    console.print(f"Reading [bold]{args.results}[/bold]...")
    evaluation = load_private_evaluation(args.results)
    plan = plan_share(
        evaluation,
        results_repo=args.results,
        alias=args.alias,
        slice_column=args.slice_column,
        board_repo=args.dest,
        model_sizes=hub_model_sizes,
    )
    for private in (args.results, plan.source_dataset):
        if (
            private
            and private.lower() in args.dest.lower()
            and private.lower() != args.dest.lower()
        ):
            console.print(
                f"[yellow]Note:[/yellow] the board repo name contains {private}, and repo names "
                "are public with the board."
            )
    _print_share_board(f"{plan.alias}: overall ({plan.settings['pages']} pages)", plan.overall_rows)
    for name in plan.settings["slices"]:
        _print_share_board(
            f"{plan.alias}: {name}", [row for row in plan.slice_rows if row["slice"] == name]
        )
    if args.slice_column:
        console.print(
            f"{len(plan.settings['slices'])} slice boards; "
            f"{plan.settings['pages_not_in_a_slice_board']} judged pages are in none."
        )
    console.print(
        "[green]Privacy checks passed[/green]: allowed columns and values only, and no "
        "copied fragment of 63 or more characters from a compared output or judge "
        "reason (text with little variety, such as a repeated character, is not "
        "checked). The alias, slice labels and model names are published as they "
        "are: check them."
    )

    if args.dry_run:
        slug = "".join(c if c.isalnum() or c in "._-" else "-" for c in plan.alias).strip(".")
        out_dir = Path(args.output_dir or f"ocr-bench-share-{slug or 'board'}")
        written = write_local(plan, out_dir)
        console.print(
            f"Dry run: wrote {len(written)} files to [bold]{out_dir}[/bold]. Nothing was pushed."
        )
        return

    result = push_share(
        plan, args.dest, results_repo=args.results, public=args.public, replace=args.replace
    )
    state = "created" if result.created else "updated"
    visibility = "private" if result.private else "public"
    console.print(f"Board {state}: https://huggingface.co/datasets/{result.repo_id} ({visibility})")
    if result.private:
        # The settings page works for every client version. The hf command needs
        # huggingface_hub 2.x: 1.x has no --public on `hf repos settings`.
        console.print(
            "The board is private. Look at it on the Hub, then publish it under "
            "Settings → Change visibility:\n"
            f"  https://huggingface.co/datasets/{result.repo_id}/settings\n"
            "or, with the hf CLI 2.0 or later:\n"
            f"  hf repos settings {result.repo_id} --repo-type dataset --public"
        )


SPACE_TEMPLATE = "davanstrien/ocr-bench-space-template"


def cmd_publish(args: argparse.Namespace) -> None:
    """Deploy results viewer as a Hugging Face Space."""
    from huggingface_hub import HfApi, SpaceHardware

    api = HfApi()
    results = args.results
    space_id = args.space or f"{results}-viewer"

    console.print(f"Deploying viewer for [bold]{results}[/bold] to [bold]{space_id}[/bold]...")

    # A viewer for private results defaults to a private Space. An existing
    # Space keeps its visibility (duplicate_space with exist_ok leaves it as is).
    private = args.private
    results_private = api.repo_info(results, repo_type="dataset").private is True
    if results_private and not private:
        private = True
        console.print(f"[bold]{results}[/bold] is private, so a new Space will be private too.")
    if results_private:
        # The template reads REPOS with load_dataset; without a token it cannot
        # see a private repo. Never copy the user's token into a Space silently.
        console.print(
            f"[yellow]The viewer needs read access to {results}:[/yellow] add an "
            f"HF_TOKEN secret with read access in the Space settings of {space_id}."
        )

    api.duplicate_space(
        from_id=SPACE_TEMPLATE,
        to_id=space_id,
        private=True if private else None,
        hardware=SpaceHardware.CPU_BASIC,
        exist_ok=True,
        variables=[{"key": "REPOS", "value": results}],
    )

    api.add_space_variable(repo_id=space_id, key="REPOS", value=results)

    # Resolve the source dataset from the results repo's metadata config so the
    # deployed Space card cross-links to both the results and the source data
    # (issue #38). A results repo always exists at this point; source may not
    # resolve (older repos, private, transient error) — filter it out if so.
    source_dataset = None
    meta_rows = load_existing_metadata(results)
    if meta_rows:
        source_dataset = meta_rows[-1].get("source_dataset") or None

    # De-dup while preserving order; drop Nones.
    datasets_links: list[str] = []
    for repo in (results, source_dataset):
        if repo and repo not in datasets_links:
            datasets_links.append(repo)

    title = f"OCR Bench — {results.split('/')[-1]}"

    # Update Space metadata to cross-link the results (and source) datasets.
    try:
        from huggingface_hub import metadata_update

        metadata_update(
            space_id,
            {"datasets": datasets_links, "tags": ["ocr-bench"], "title": title},
            repo_type="space",
            overwrite=True,
        )
    except Exception as exc:
        logger.warning("space_metadata_update_failed", error=str(exc))

    url = f"https://huggingface.co/spaces/{space_id}"
    console.print(f"[green]Space published![/green] {url}")


def cmd_bench(args: argparse.Namespace) -> None:
    """One command: run OCR models, judge them, then open the viewer.

    Chains ``run`` → ``judge`` → ``view``, threading the shared flags through
    each phase. Sub-namespaces are built through :func:`build_parser` so the
    per-subcommand defaults live in one place. The individual subcommands give
    finer control over each stage.
    """
    parser = build_parser()

    # Validate the criteria selection and jury judge names BEFORE launching OCR
    # jobs: a bad --criteria-file, a criteria conflict, or duplicate judge names
    # should fail fast, not after a full (paid) run. Raises DatasetError.
    _resolve_criteria(args)
    if args.judge_models and len(args.judge_models) > 1:
        _validate_unique_judge_names([parse_judge_spec(spec).name for spec in args.judge_models])

    # Prepare both destinations BEFORE launching OCR jobs, in the same chain
    # the phases use (input -> output repo -> results repo), so a results repo
    # that judge would refuse stops the run here, not after a full (paid) OCR
    # run. The run and judge phases repeat these checks; both are idempotent.
    _check_visibility_flags(args)
    _prepare_destination(
        args.output_repo,
        private=args.private,
        allow_public=args.public,
        source_repo=args.input_dataset,
        label="output",
    )
    if not args.no_publish:
        results_repo = _resolve_results_repo(args.output_repo, None, False)
        assert results_repo is not None
        _prepare_destination(
            results_repo,
            private=args.private,
            allow_public=args.public,
            source_repo=args.output_repo,
            label="results",
        )

    # --- Phase 1: run OCR models (waits for jobs to finish by default) ---
    from ocr_bench.run import failed_jobs

    run_argv = ["run", args.input_dataset, args.output_repo, "--seed", str(args.seed)]
    if args.models:
        run_argv += ["--models", *args.models]
    if args.max_samples is not None:
        run_argv += ["--max-samples", str(args.max_samples)]
    if args.private:
        run_argv.append("--private")
    if args.public:
        run_argv.append("--public")
    console.rule("[bold]1/3 Run[/bold]")
    jobs = cmd_run(parser.parse_args(run_argv)) or []

    # Abort before judging if any model failed — a silently incomplete
    # leaderboard is the worst outcome for the "just try it" path.
    failed = failed_jobs(jobs)
    if failed:
        slugs = ", ".join(j.model_slug for j in failed)
        console.print(
            f"\n[bold red]Aborting: {len(failed)} of {len(jobs)} OCR job(s) did not "
            f"complete ({slugs}).[/bold red] A partial run would produce a "
            "misleading leaderboard, so bench stops here."
        )
        retry = " ".join(j.model_slug for j in failed)
        console.print(
            "\nRe-run just the failed models:\n"
            f"  ocr-bench run {args.input_dataset} {args.output_repo} --models {retry}\n"
            "or judge the models that did succeed:\n"
            f"  ocr-bench judge {args.output_repo} --from-prs"
        )
        sys.exit(1)

    # --- Phase 2: judge the OCR outputs (from the PRs the run just opened) ---
    judge_argv = [
        "judge",
        args.output_repo,
        "--from-prs",
        "--seed",
        str(args.seed),
        "--judge-text-mode",
        args.judge_text_mode,
        "--concurrency",
        str(args.concurrency),
    ]
    for model in args.judge_models or []:
        judge_argv += ["--model", model]
    if args.reasoning_effort is not None:
        judge_argv += ["--reasoning-effort", args.reasoning_effort]
    if not args.both_orders:
        judge_argv.append("--single-order")
    # Forward whichever criteria flag was set (at most one — already validated
    # above). Neither → the judge phase uses its own default.
    if args.criteria_file:
        judge_argv += ["--criteria-file", args.criteria_file]
    elif args.criteria is not None:
        judge_argv += ["--criteria", args.criteria]
    if args.max_samples is not None:
        judge_argv += ["--max-samples", str(args.max_samples)]
    if args.no_publish:
        judge_argv.append("--no-publish")
    elif args.private:
        judge_argv.append("--private")
    elif args.public:
        judge_argv.append("--public")
    console.rule("[bold]2/3 Judge[/bold]")
    cmd_judge(parser.parse_args(judge_argv))

    # --- Phase 3: view the results ---
    if args.no_publish:
        console.print(
            "\n[yellow]--no-publish set: nothing was published, so there is "
            "nothing to view. Skipping the viewer.[/yellow]"
        )
        return
    results_repo = _resolve_results_repo(args.output_repo, None, False)
    assert results_repo is not None  # no_publish is False past the guard above
    view_argv = ["view", results_repo, "--port", str(args.port), "--host", args.host]
    console.rule("[bold]3/3 View[/bold]")
    cmd_view(parser.parse_args(view_argv))


# Audit exit codes, so CI can tell a bad *repo* from a broken *run*.
_AUDIT_EXIT_INTEGRITY = 1  # audit ran and found blocking problems
_AUDIT_EXIT_OPERATIONAL = 2  # audit could not complete (network/Hub/load)
# Screen counts above this rate are shown in red, other non-zero counts in yellow.
SCREEN_WARN_RATE = 0.10
# Rates on fewer pages than this are too noisy to colour.
SCREEN_MIN_COLOUR_PAGES = 10


def _pct(rate: float) -> str:
    """Format a rate as a percentage, colouring anything non-zero for attention."""
    if rate <= 0:
        return "0%"
    colour = "red" if rate > SENTINEL_FLAG_RATE else "yellow"
    return f"[{colour}]{rate:.0%}[/{colour}]"


def _align_cell(status: str) -> str:
    """Colour a per-config alignment status for the audit table."""
    colours = {"misaligned": "red", "unverified": "yellow", "ok": "green"}
    colour = colours.get(status)
    return f"[{colour}]{status}[/{colour}]" if colour else status


def cmd_audit(args: argparse.Namespace) -> None:
    """Read-only pre-judge health check.

    Exit codes: 0 = clean, 1 = the repo would poison a judge run (integrity
    failure), 2 = the audit could not complete (network / Hub / dataset load).
    The screen checks never change the exit code.
    """
    if (
        args.dataset.startswith("hf://buckets/")
        or (Path(args.dataset) / "workspace.json").is_file()
    ):
        args.workspace = args.dataset
        return _cmd_workspace(args)
    if args.runs:
        _audit_error(args, "--runs requires a workspace; use --configs or --columns for datasets.")
    # With --json, stdout holds only the JSON. Log lines (structlog prints to
    # stdout by default) and any other output during the audit go to stderr.
    output = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    try:
        with output:
            report = audit_repo(
                args.dataset,
                split=args.split,
                max_ocr_text_len=args.max_ocr_text_len,
                judge_text_mode=args.judge_text_mode,
                configs=args.configs,
                from_prs=args.from_prs,
                screen=args.screen,
                columns=args.columns,
            )
    except (DatasetError, DatasetsError, OSError, OpenAIError, ValueError) as exc:
        # Couldn't even run the check (repo missing, no OCR columns, network /
        # Hub outage, a config the datasets library cannot build). Distinct from
        # an integrity failure so automation can tell "broken run" from "bad data".
        _audit_error(args, f"Audit could not complete: {exc}")

    if not report.configs and not report.configs_without_text and not report.auxiliary_configs:
        _audit_error(args, "No OCR configs/columns found to audit.")

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        if report.has_problems:
            sys.exit(_AUDIT_EXIT_INTEGRITY)
        return

    align = report.alignment
    table = Table(
        title=f"OCR input audit — {args.dataset} ({args.judge_text_mode} judge text)",
        show_lines=False,
    )
    table.add_column("Config", style="cyan")
    table.add_column("Model")
    table.add_column("Rows", justify="right")
    table.add_column("Empty", justify="right")
    table.add_column("<20ch", justify="right")
    table.add_column("Sentinel", justify="right")
    table.add_column("Median len", justify="right")
    table.add_column("Max len", justify="right")
    table.add_column(f">{args.max_ocr_text_len}", justify="right")
    table.add_column("Align")

    for cfg in report.configs:
        s = cfg.stats
        table.add_row(
            s.name,
            s.model,
            str(s.n_rows),
            _pct(s.empty_rate),
            _pct(s.short_rate),
            _pct(s.sentinel_rate),
            f"{s.median_len:.0f}",
            str(s.max_len),
            _pct(s.over_max_rate),
            _align_cell(align.config_status(s.name)),
        )
    for config in report.configs_without_text:
        table.add_row(config, "[red]no OCR text column[/red]", *["-"] * 8)
    for config in report.auxiliary_configs:
        table.add_row(config, "[dim]skipped: not OCR output[/dim]", *["-"] * 8)

    console.print(table)
    _print_passed_over_prs(
        args.dataset,
        report.duplicate_prs,
        report.superseded_prs,
        report.pr_revisions,
        merge=False,
    )

    # Overall alignment line
    if align.status == "misaligned":
        console.print(f"[red]Alignment: {align.describe()}[/red]")
    elif align.status in ("unverified", "partial"):
        console.print(f"[yellow]Alignment: {align.describe()}[/yellow]")
    else:
        console.print(f"Alignment: {align.describe()}")

    if report.screen is not None:
        _print_screen(report.screen)
    elif report.screen_skipped:
        console.print(f"\n[yellow]Screen skipped:[/yellow] {report.screen_skipped}.")

    # Verdict + exit code (usable in automation)
    if report.has_problems:
        console.print(f"\n[red]FAIL[/red] — {'; '.join(report.problems)}")
        sys.exit(_AUDIT_EXIT_INTEGRITY)
    console.print("\n[green]OK[/green] — no blocking issues found")


def _audit_error(args: argparse.Namespace, message: str) -> NoReturn:
    """Report an audit that could not complete, and exit with the operational code."""
    if args.json:
        print(json.dumps({"error": message}))
    else:
        console.print(f"[red]{message}[/red]")
    sys.exit(_AUDIT_EXIT_OPERATIONAL)


def _count_cell(count: int, total: int) -> str:
    """Format 'count/total'; colour it only when total is large enough to judge a rate."""
    if total == 0:
        return "-"
    cell = f"{count}/{total}"
    if count == 0 or total < SCREEN_MIN_COLOUR_PAGES:
        return cell
    colour = "red" if count / total > SCREEN_WARN_RATE else "yellow"
    return f"[{colour}]{cell}[/{colour}]"


def _print_screen(screen: ScreenReport) -> None:
    """Print the screen table and the text-cap line."""
    table = Table(title=f"Screen — {screen.rows} rows, no judge", show_lines=False)
    table.add_column("Config", style="cyan")
    table.add_column("Model")
    table.add_column("Pages", justify="right")
    table.add_column("Loops", justify="right")
    table.add_column(">5x length", justify="right")
    table.add_column("Text on blank", justify="right")
    table.add_column("Empty on text", justify="right")
    table.add_column("Peer agreement", justify="right")
    for m in screen.models:
        peer = "-" if m.peer_agreement is None else f"{m.peer_agreement:.2f}"
        table.add_row(
            m.name,
            m.model,
            str(m.pages),
            _count_cell(len(m.loop_rows), m.pages),
            _count_cell(len(m.long_rows), m.checked_pages),
            _count_cell(len(m.text_on_blank_rows), m.blank_pages),
            _count_cell(len(m.empty_on_text_rows), m.text_pages),
            peer,
        )
    console.print()
    console.print(table)
    console.print(
        "[dim]'Pages' leaves out error placeholders. A blank page is one where most "
        "outputs have under 20 characters; a text page is one where most have 200 or "
        "more. Peer agreement is the mean, over pages, of the median similarity to the "
        "other models' outputs, with loops left out. It is not a ranking. Counts on "
        f"fewer than {SCREEN_MIN_COLOUR_PAGES} pages are not coloured. These checks are "
        "leads, not verdicts: look at the flagged rows (--json lists them) before you "
        "drop a model.[/dim]"
    )
    console.print(
        f"Outputs that no check flagged: {screen.unflagged_outputs}; judge-input length "
        f"median {screen.unflagged_median}, 95th percentile {screen.unflagged_p95}, "
        f"longest {screen.longest_unflagged} characters."
    )
    suggested = screen.suggested_max_ocr_text_len
    if suggested is None:
        if screen.unflagged_over_cap == 0:
            console.print(
                f"Text cap: --max-ocr-text-len {screen.max_ocr_text_len} fits all of them."
            )
        else:
            console.print(
                f"Text cap: --max-ocr-text-len {screen.max_ocr_text_len} fits at least 95% of "
                f"them ({screen.unflagged_over_cap} longer, up to {screen.longest_unflagged} "
                "characters)."
            )
    else:
        coverage = (
            "fits them all"
            if suggested >= screen.longest_unflagged
            else "fits at least 95% of them"
        )
        console.print(
            f"[yellow]Text cap:[/yellow] --max-ocr-text-len {screen.max_ocr_text_len} "
            f"truncates {screen.unflagged_over_cap} of them. --max-ocr-text-len "
            f"{suggested} {coverage}; a higher cap makes each judge call longer."
        )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        if args.json:
            parser.error("Expected a command.")
        parser.print_help()
        sys.exit(0)

    try:
        if args.command in ("judge", "share"):
            target = args.dataset if args.command == "judge" else args.results
            if (
                target.startswith(("hf://buckets/", "/", "./", "../"))
                or (Path(target) / "workspace.json").is_file()
                or args.json
                or args.epoch_id
                or args.judge_slug
                or (
                    args.command == "judge" and (args.dry_run or args.runs or args.spread_image_dim)
                )
                or (args.command == "share" and (args.lanes or args.split))
            ):
                args.workspace = target
                return _cmd_workspace(args)
        if args.command in _WORKSPACE_COMMANDS:
            _cmd_workspace(args)
        elif args.command == "judge":
            cmd_judge(args)
        elif args.command == "run":
            jobs = cmd_run(args) or []
            if not args.no_wait:
                from ocr_bench.run import failed_jobs

                if failed_jobs(jobs):
                    sys.exit(1)
        elif args.command == "view":
            cmd_view(args)
        elif args.command == "publish":
            cmd_publish(args)
        elif args.command == "bench":
            cmd_bench(args)
        elif args.command == "audit":
            cmd_audit(args)
        elif args.command == "share":
            cmd_share(args)
    except (DatasetError, FatalJudgeError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)
    except (OpenAIError, OSError) as exc:
        # Judge or Hub request failed (bad/expired token, unknown model id,
        # rate limit, provider/network outage) — every requests/HfHubHTTPError
        # subclasses OSError — or another OS-level error. Fail with a clean
        # message instead of dumping a traceback on the user.
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)
