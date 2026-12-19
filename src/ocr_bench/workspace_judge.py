"""Plan, checkpoint and score immutable workspace judge epochs without dataset discovery."""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from itertools import combinations, groupby
from typing import Any, NamedTuple, cast
from urllib.parse import urlsplit
from uuid import uuid4

from PIL import Image

from ocr_bench.agent_io import EXIT_RUNTIME_OR_USAGE, WorkspaceError
from ocr_bench.backends import (
    DEFAULT_MAX_TOKENS,
    FatalJudgeError,
    JudgeBackend,
    default_judge_spec,
    has_endpoint_or_credentials,
    hash_judge_specs,
    parse_judge_spec,
    unsafe_model_label,
)
from ocr_bench.elo import (
    DEFAULT_FAILURE_POLICY,
    VALID_WINNERS,
    ComparisonResult,
    FailurePolicy,
    Leaderboard,
    Winner,
    _unswap_winner,
    build_failure_policy_comparisons,
    compute_elo,
    compute_order_bias_diagnostics,
    partition_separated_models,
)
from ocr_bench.judge import (
    CRITERIA_PROFILES,
    DEFAULT_CRITERIA,
    DEFAULT_MIN_CHARS,
    MAX_IMAGE_DIM,
    MAX_OCR_TEXT_LENGTH,
    PREPROCESSING_VERSION,
    Comparison,
    build_messages,
    build_prompt,
    display_swapped,
    image_to_base64,
    judging_order,
    normalize_for_judge,
    prompt_hash,
)
from ocr_bench.score import (
    PageOutput,
    iter_runs,
    output_health,
    page_groups,
    sample_size,
    select_pages,
)
from ocr_bench.workspace import Row, Workspace


class _VoteKey(NamedTuple):
    page_id: str
    output_run_a: str
    output_run_b: str
    shown_first: str
    judge_model: str

    @classmethod
    def from_row(cls, row: Row) -> _VoteKey:
        return cls(*(row[name] for name in cls._fields))


@dataclass
class JudgeInputs:
    pages: dict[str, Row]
    models: dict[str, Row]
    outputs: dict[str, dict[str, PageOutput]]
    digests: dict[str, str]

    @classmethod
    def load(
        cls, workspace: Workspace, pages: dict[str, Row], runs: Sequence[str] | None
    ) -> JudgeInputs:
        models, outputs, digests = {}, {}, {}
        for model, sample in iter_runs(workspace, pages, runs):
            run = model["output_run_id"]
            models[run] = model
            outputs[run] = sample
            digests[run] = workspace.read_output_manifest(run)["content_sha256"]
        if len(models) < 2:
            raise WorkspaceError(
                "Judge requires at least two distinct output runs.",
                remediation_command=shlex.join(
                    ["ocr-bench", "inspect", workspace.store.location, "--json"]
                ),
            )
        return cls(pages, models, outputs, digests)

    def failure_rows(self, policy: FailurePolicy) -> list[ComparisonResult]:
        statuses = {
            i: {r: out[p].status for r, out in self.outputs.items()}
            for i, p in enumerate(self.pages)
        }
        loops = {
            (i, r)
            for i, p in enumerate(self.pages)
            for r, out in self.outputs.items()
            if out[p].loop
        }
        return build_failure_policy_comparisons(statuses, policy, loops=loops)


def epoch_mismatch(field: str) -> WorkspaceError:
    return WorkspaceError(
        f"Incompatible epoch {field}; start a new --epoch-id.",
        hint="Resume with the original runs and settings or use a new --epoch-id.",
        remediation_command="ocr-bench judge --help",
        details={"field": field},
    )


def _disclosure(spec: str) -> str:
    if not spec.startswith(("http://", "https://")):
        return f"external HF Inference Provider ({spec})"
    host = urlsplit(spec).hostname or ""
    if host.endswith(".hf.jobs"):
        return "HF Jobs"
    return "local/custom endpoint"


@dataclass
class _Schedule:
    plan: Row
    inputs: JudgeInputs
    epoch: Row
    exists: bool
    backends: dict[str, JudgeBackend]
    calls: list[_VoteKey]
    ties: list[_VoteKey]
    policy: FailurePolicy
    checkpoint_every: int
    n_bootstrap: int


def _completed_keys(epoch: Row, votes: list[Row]) -> set[_VoteKey]:
    completed = set()
    for vote in votes:
        key = _VoteKey.from_row(vote)
        if vote["is_auto_tie"]:
            if key.judge_model or key.shown_first or vote["winner"] != "tie":
                raise epoch_mismatch("is_auto_tie")
        elif not key.shown_first or key.judge_model not in epoch["judge_models"]:
            raise epoch_mismatch("shown_first or judge_model")
        completed.add(key)
    return completed


@dataclass(frozen=True)
class EpochCompleteness:
    total_scheduled: int
    completed_scheduled: int
    remaining_scheduled: int
    auto_ties_remaining: int
    origin: str | None

    @property
    def is_complete(self) -> bool:
        return self.remaining_scheduled == 0 and self.auto_ties_remaining == 0

    @property
    def requires_complete(self) -> bool:
        """Fail closed: require complete votes unless explicitly marked origin='imported'."""
        return self.origin != "imported"


def _schedule_votes(
    inputs: JudgeInputs,
    epoch: Row,
    completed: set[_VoteKey],
    max_comparisons: int | None,
) -> tuple[list[_VoteKey], list[_VoteKey], int, int, int]:
    """Consume completed keys and count all slots, retaining only this invocation's work."""
    selected = sorted(inputs.models)
    # Imported epochs can predate the optional text filter and seed fields.
    normalize, min_chars = epoch.get("normalize", True), epoch.get("min_chars") or 0
    both_orders, seed = epoch["both_orders"], epoch.get("seed")
    if seed is None:
        if not both_orders:
            raise epoch_mismatch("seed")
        seed = 42
    ties, calls = [], []
    total = remaining = excluded = 0
    page_ids = list(inputs.pages)
    for idx in judging_order(list(range(len(page_ids))), seed):
        pid = page_ids[idx]
        sample = {r: inputs.outputs[r][pid] for r in selected}
        texts = {
            r: (normalize_for_judge(o.raw_text) if normalize else o.raw_text).strip()
            for r, o in sample.items()
        }
        for a, b in combinations(selected, 2):
            left, right = sample[a], sample[b]
            if (left.failed and right.failed) or (left.loop and right.loop):
                excluded += 1
                continue
            if left.failed or right.failed or max(len(texts[a]), len(texts[b])) < min_chars:
                continue
            if texts[a] == texts[b]:
                key = _VoteKey(pid, a, b, "", "")
                if key not in completed:
                    ties.append(key)
                completed.discard(key)
                continue
            orders = "AB" if both_orders else ("B" if display_swapped(seed, idx, a, b) else "A")
            for name in epoch["judge_models"]:
                for order in orders:
                    key = _VoteKey(pid, a, b, order, name)
                    total += 1
                    if key in completed:
                        completed.remove(key)
                    else:
                        remaining += 1
                        if max_comparisons is None or len(calls) < max_comparisons:
                            calls.append(key)
    if completed:
        raise epoch_mismatch("vote keys (page, runs, shown_first or judge_model)")
    return calls, ties, total, remaining, excluded


def validate_epoch_votes(inputs: JudgeInputs, epoch: Row, votes: list[Row]) -> EpochCompleteness:
    """Replay the pinned schedule and return exact epoch completeness metrics."""
    _, ties, total, remaining, _ = _schedule_votes(
        inputs, epoch, _completed_keys(epoch, votes), max_comparisons=0
    )
    return EpochCompleteness(
        total_scheduled=total,
        completed_scheduled=total - remaining,
        remaining_scheduled=remaining,
        auto_ties_remaining=len(ties),
        origin=epoch.get("origin"),
    )


def _with_models(argv: list[str], specs: Sequence[str]) -> str:
    command = shlex.join(argv)
    configured = os.environ.get("OCR_BENCH_JUDGE", "").strip()
    explicit_endpoints = [s for s in specs if s != configured and unsafe_model_label(s)]
    endpoint_idx = 0
    for spec in specs:
        if spec == configured:
            command += ' --model "$OCR_BENCH_JUDGE"'
        elif unsafe_model_label(spec):
            endpoint_idx += 1
            placeholder = (
                f"<judge-endpoint-{endpoint_idx}>"
                if len(explicit_endpoints) > 1
                else "<judge-endpoint>"
            )
            command += f" --model {placeholder}"
        else:
            command += " --model " + shlex.quote(spec)
    return command


def _run_command(
    location: str,
    epoch: Row,
    specs: list[str],
    failure_policy: FailurePolicy,
    **limits: int | str | None,
) -> str:
    argv = [
        "ocr-bench",
        "judge",
        location,
        "--split",
        epoch["split"],
        "--epoch-id",
        epoch["epoch_id"],
        "--judge-slug",
        epoch["judge_slug"],
        "--runs",
        *sorted(epoch["output_digests"]),
        "--criteria",
        epoch["criteria"],
        "--both-orders" if epoch["both_orders"] else "--single-order",
        "--judge-text-mode",
        "normalized" if epoch["normalize"] else "raw",
        "--one-sided-failure",
        failure_policy.one_sided_failure,
    ]
    for name in (
        "max_ocr_text_len",
        "judge_image_dim",
        "spread_image_dim",
        "reasoning_effort",
        "min_chars",
        "max_tokens",
        "seed",
    ):
        limits[name] = epoch[name]
    for key_name, val in limits.items():
        if val is not None:
            argv.extend(["--" + key_name.replace("_", "-"), str(val)])
    if limits.get("max_comparisons") is None:
        argv.append("--unlimited")
    return (
        _with_models([*argv, "--min-coverage", str(failure_policy.min_coverage)], specs) + " --json"
    )


def _prepare(
    workspace: Workspace,
    *,
    dry_run: bool,
    split: str | None = None,
    epoch_id: str = "default",
    judge_slug: str = "default",
    runs: Sequence[str] | None = None,
    judge_models: Sequence[str] | None = None,
    criteria: str = DEFAULT_CRITERIA,
    max_ocr_text_len: int = MAX_OCR_TEXT_LENGTH,
    judge_image_dim: int = MAX_IMAGE_DIM,
    spread_image_dim: int | None = None,
    reasoning_effort: str | None = None,
    both_orders: bool = True,
    normalize: bool = True,
    min_chars: int = DEFAULT_MIN_CHARS,
    failure_policy: FailurePolicy = DEFAULT_FAILURE_POLICY,
    min_coverage: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    concurrency: int = 8,
    max_comparisons: int | None = None,
    checkpoint_every: int = 500,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> _Schedule:
    specs = list(judge_models) if judge_models is not None else [default_judge_spec()]
    try:
        pages = select_pages(workspace, split, "judge")
    except WorkspaceError as exc:
        if splits := exc.details.get("splits"):
            argv = ["ocr-bench", "judge", workspace.store.location, "--split", splits[0]]
            if dry_run:
                argv.append("--dry-run")
            if max_comparisons is not None:
                argv.extend(["--max-comparisons", str(max_comparisons)])
            if runs:
                argv.extend(["--runs", *runs])
            exc.remediation_command = _with_models(argv, specs) + " --json"
        raise
    split = next(iter(pages.values()))["split"]
    exists = workspace.has_epoch(epoch_id, judge_slug)
    existing = workspace.read_epoch(epoch_id, judge_slug) if exists else None
    if criteria not in CRITERIA_PROFILES:
        raise WorkspaceError(
            f"Invalid criteria {criteria!r}; expected one of {sorted(CRITERIA_PROFILES)}"
        )
    if (
        min(max_ocr_text_len, judge_image_dim, max_tokens, concurrency) < 1
        or (spread_image_dim is not None and spread_image_dim < 1)
        or min(checkpoint_every, min_chars, seed, n_bootstrap) < 0
        or (max_comparisons is not None and max_comparisons < 1)
    ):
        raise WorkspaceError(
            "Invalid judge cap, seed, concurrency or checkpoint interval.",
            exit_code=EXIT_RUNTIME_OR_USAGE,
            remediation_command="ocr-bench judge --help",
        )
    if min_coverage is not None and not 0 <= min_coverage <= 1:
        raise WorkspaceError("--min-coverage must be between 0 and 1.")
    failure_policy = replace(
        failure_policy,
        min_coverage=float(failure_policy.min_coverage if min_coverage is None else min_coverage),
    )
    try:
        inputs = JudgeInputs.load(workspace, pages, runs)
    except WorkspaceError as exc:
        if exists and exc.details.get("column") == "content_sha256":
            raise epoch_mismatch("output_digests") from exc
        raise
    selected = sorted(inputs.models)
    overall_health = {
        r: output_health(pages, list(pages), sample, failure_policy.min_coverage)
        for r, sample in inputs.outputs.items()
    }
    eligible_runs = sorted(r for r, row in overall_health.items() if row["status"] == "ranked")
    ineligible_runs = {
        r: {"status": row["status"], "coverage": row["coverage"]}
        for r, row in overall_health.items()
        if row["status"] != "ranked"
    }
    if not specs or any(not spec.strip() for spec in specs):
        raise WorkspaceError("Supply at least one nonempty --model.")
    backends = {}
    for spec in specs:
        try:
            backend = parse_judge_spec(
                spec,
                max_tokens=max_tokens,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
            )
        except ValueError as exc:
            raise WorkspaceError(
                "Invalid judge endpoint or model name; do not include credentials in model names.",
                exit_code=EXIT_RUNTIME_OR_USAGE,
                remediation_command="ocr-bench judge --help",
            ) from exc
        if backend.name in backends:
            raise WorkspaceError(
                f"Duplicate judge model {backend.name!r}; use distinct jury names."
            )
        backends[backend.name] = backend
    epoch = dict(
        epoch_id=epoch_id,
        judge_slug=judge_slug,
        split=split,
        output_digests=inputs.digests,
        judge_models=list(backends),
        judge_spec_hashes=hash_judge_specs(specs),
        criteria=criteria,
        prompt_hash=prompt_hash(CRITERIA_PROFILES[criteria]),
        preprocessing_version=PREPROCESSING_VERSION,
        max_ocr_text_len=max_ocr_text_len,
        judge_image_dim=judge_image_dim,
        spread_image_dim=spread_image_dim,
        reasoning_effort=reasoning_effort,
        both_orders=both_orders,
        failure_policy=json.dumps(asdict(failure_policy), sort_keys=True, separators=(",", ":")),
        seed=seed,
        min_chars=min_chars,
        normalize=normalize,
        max_tokens=max_tokens,
        origin="native",
    )
    completed: set[_VoteKey] = set()
    if existing is not None:
        for field, value in epoch.items():
            if field == "origin" and field not in existing:
                continue
            if field not in existing or existing[field] != value:
                raise epoch_mismatch(field)
        completed = _completed_keys(
            epoch, workspace.load_epoch_votes(epoch_id, judge_slug).to_pylist()
        )
    already = len(completed)
    calls, ties, total, remaining, excluded = _schedule_votes(
        inputs, epoch, completed, max_comparisons
    )
    command = _run_command(
        workspace.store.location,
        epoch,
        specs,
        failure_policy,
        concurrency=concurrency,
        max_comparisons=max_comparisons,
        checkpoint_every=checkpoint_every,
        n_bootstrap=n_bootstrap,
    )
    plan = dict(
        split=split,
        epoch_id=epoch_id,
        judge_slug=judge_slug,
        judge_models=list(backends),
        runs=selected,
        eligible_runs=eligible_runs,
        ineligible_runs=ineligible_runs,
        eligible_for_ranking=len(eligible_runs) >= 2,
        **sample_size(pages, pages),
        total_possible_calls=total,
        already_completed_votes=already,
        remaining_scheduled_calls=remaining,
        calls_this_invocation=len(calls),
        would_hit_budget=remaining > len(calls),
        auto_ties_remaining=len(ties),
        failure_policy_pairs=len(inputs.failure_rows(failure_policy)),
        excluded_double_failure_pairs=excluded,
        failure_policy=asdict(failure_policy),
        privacy_disclosure="Page images and OCR text for scheduled calls go to: "
        + ", ".join(map(_disclosure, specs))
        + ". Retries can add API requests.",
        run_command=command,
        resume_command=command if remaining > len(calls) else None,
    )
    if not dry_run and len(eligible_runs) < 2:
        raise WorkspaceError(
            f"judge requires at least 2 runs meeting minimum coverage "
            f"({failure_policy.min_coverage:.0%}); found {len(eligible_runs)}.",
            hint="Check coverage before judging, add runs, or adjust --min-coverage.",
            remediation_command=shlex.join(
                ["ocr-bench", "audit", workspace.store.location, "--split", split, "--json"]
            ),
            details=plan,
        )
    return _Schedule(
        plan,
        inputs,
        epoch,
        exists,
        backends,
        calls,
        ties,
        failure_policy,
        checkpoint_every,
        n_bootstrap,
    )


def plan_workspace_judge(workspace: Workspace, **options: Any) -> Row:
    """Read-only preflight. Count vote keys, never load images or contact a judge."""
    return _prepare(workspace, dry_run=True, **options).plan


def _comparison(job: _Schedule, key: _VoteKey, idx: int, image: str) -> Comparison:
    pid, a, b, first, _ = key
    epoch = job.epoch
    prompt, swapped, ta, tb = build_prompt(
        job.inputs.outputs[a][pid].raw_text,
        job.inputs.outputs[b][pid].raw_text,
        first == "B",
        CRITERIA_PROFILES[epoch["criteria"]],
        max_len=epoch["max_ocr_text_len"],
        normalize=epoch["normalize"],
    )
    return Comparison(
        idx, a, b, a, b, swapped, build_messages(image, prompt), truncated_a=ta, truncated_b=tb
    )


def _execute(workspace: Workspace, job: _Schedule) -> int:
    epoch = job.epoch
    pending = [
        dict(
            **key._asdict(),
            winner="tie",
            reason="",
            is_auto_tie=True,
            truncated_a=False,
            truncated_b=False,
            finish_reason=None,
        )
        for key in job.ties
    ]
    failures = attempted = 0
    indices = {pid: i for i, pid in enumerate(job.inputs.pages)}

    def checkpoint() -> None:
        if pending:
            workspace.write_vote_shard(epoch["epoch_id"], epoch["judge_slug"], uuid4().hex, pending)
            pending.clear()

    try:
        for pid, group in groupby(job.calls, key=lambda k: k.page_id):
            page = job.inputs.pages[pid]
            dim = epoch["judge_image_dim"]
            if epoch["spread_image_dim"] and page["width"] > page["height"]:
                dim = epoch["spread_image_dim"]
            with Image.open(BytesIO(workspace.read_page_image_bytes(pid))) as image:
                encoded = image_to_base64(image, max_dim=dim)
            keys = list(group)
            start = 0
            while start < len(keys):
                size = len(keys) - start
                if job.checkpoint_every:
                    size = min(size, job.checkpoint_every - attempted % job.checkpoint_every)
                batch = keys[start : start + size]
                for name, backend in job.backends.items():
                    subset = [key for key in batch if key.judge_model == name]
                    if not subset:
                        continue
                    comps = [_comparison(job, key, indices[pid], encoded) for key in subset]
                    results = backend.judge(comps)
                    for key, comp, verdict in zip(subset, comps, results, strict=True):
                        if verdict.get("winner") not in VALID_WINNERS:
                            failures += 1
                            continue
                        pending.append(
                            dict(
                                **key._asdict(),
                                winner=_unswap_winner(
                                    cast(Winner, verdict["winner"]), comp.swapped
                                ),
                                reason=verdict.get("reason", ""),
                                finish_reason=verdict.get("finish_reason"),
                                truncated_a=comp.truncated_a,
                                truncated_b=comp.truncated_b,
                                is_auto_tie=False,
                            )
                        )
                start += size
                attempted += size
                if job.checkpoint_every and not attempted % job.checkpoint_every:
                    checkpoint()
    except FatalJudgeError as exc:
        raise WorkspaceError(
            "Judge request failed." if has_endpoint_or_credentials(str(exc)) else str(exc),
            exit_code=EXIT_RUNTIME_OR_USAGE,
            hint="Check the judge credentials and endpoint before retrying.",
            remediation_command=job.plan["run_command"],
        ) from exc
    finally:
        checkpoint()
    return failures


def summarize_epoch(
    inputs: JudgeInputs,
    votes: list[Row],
    policy: FailurePolicy,
    *,
    n_bootstrap: int,
    seed: int,
    slice_columns: list[str],
) -> Row:
    """Fit each population independently, retaining observed records for separated runs."""
    indices = {pid: i for i, pid in enumerate(inputs.pages)}
    comparisons = inputs.failure_rows(policy)
    for vote in votes:
        pid, a, b, _, model = _VoteKey.from_row(vote)
        if pid not in indices or a not in inputs.models or b not in inputs.models:
            raise epoch_mismatch("split or runs")
        left, right = inputs.outputs[a][pid], inputs.outputs[b][pid]
        if left.failed or right.failed or (left.loop and right.loop):
            raise epoch_mismatch("failure policy")
        comparisons.append(
            ComparisonResult(
                indices[pid],
                a,
                b,
                vote["winner"],
                shown_first=vote["shown_first"],
                judge_model=model,
            )
        )
    overall, slices = [], []
    for group, ids in page_groups(inputs.pages, slice_columns):
        health = {
            r: output_health(inputs.pages, ids, sample, policy.min_coverage)
            for r, sample in inputs.outputs.items()
        }
        eligible = [r for r, row in health.items() if row["status"] == "ranked"]
        docs = {indices[p]: inputs.pages[p]["document_id"] for p in ids}
        observed = [c for c in comparisons if c.sample_idx in docs]
        partition = partition_separated_models(eligible, observed)
        peers = set(partition.rankable_models)
        fit = [c for c in observed if c.model_a in peers and c.model_b in peers]
        connected = sorted({r for c in fit for r in (c.model_a, c.model_b)})
        board = (
            compute_elo(fit, connected, n_bootstrap=n_bootstrap, seed=seed, doc_ids=docs)
            if fit
            else Leaderboard()
        )
        for run, model in inputs.models.items():
            row = {**model, **group, **health[run]}
            if run in partition.separated_top:
                row["status"] = "separated_top"
            elif run in partition.separated_bottom:
                row["status"] = "separated_bottom"
            row.update(partition.observed_records.get(run, dict(wins=None, losses=None, ties=None)))
            row["rating"] = board.elo.get(run)
            row["ci_low"], row["ci_high"] = board.elo_ci.get(run, (None, None))
            row["rank_low"], row["rank_high"] = board.rank_range.get(run, (None, None))
            (slices if group else overall).append(row)
    diagnostics = asdict(compute_order_bias_diagnostics(comparisons))
    return dict(
        overall=overall,
        slices=slices,
        order_bias=diagnostics,
        bootstrap_unit="document",
        unique_pairs=len({(c.sample_idx, c.model_a, c.model_b) for c in comparisons}),
    )


def run_workspace_judge(workspace: Workspace, **options: Any) -> Row:
    """Spend at most one invocation's scheduled budget; never auto-resume."""
    job = _prepare(workspace, dry_run=False, **options)
    plan = job.plan
    epoch_id, slug = plan["epoch_id"], plan["judge_slug"]
    if job.calls or job.ties:
        workspace.probe_epoch_writable(epoch_id, slug)
    if not job.exists:
        workspace.write_epoch(epoch_id, slug, job.epoch, runs=plan["runs"])
    failures = _execute(workspace, job)
    votes = workspace.load_epoch_votes(epoch_id, slug).to_pylist()
    report = summarize_epoch(
        job.inputs,
        votes,
        job.policy,
        n_bootstrap=job.n_bootstrap,
        seed=job.epoch["seed"],
        slice_columns=workspace.slice_columns,
    )
    remaining = plan["remaining_scheduled_calls"] - len(job.calls) + failures
    return {
        **plan,
        **report,
        "status": "partial" if remaining else "ok",
        "failed_calls": failures,
        "completed_votes": len(votes),
        "remaining_scheduled_calls": remaining,
        "auto_ties_remaining": 0,
        "resume_command": plan["run_command"] if remaining else None,
    }
