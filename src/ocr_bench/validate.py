"""Blind human A/B validation for OCR judge quality."""

from __future__ import annotations

import json
import os
import random
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog

from ocr_bench.elo import VALID_WINNERS, Winner, _swap_reason_ab

if TYPE_CHECKING:
    from ocr_bench.elo import Leaderboard

logger = structlog.get_logger()

# Confidence thresholds
MIN_ANNOTATIONS_FOR_WARNING = 15

ComparisonKey = tuple[int, str, str]


def comparison_key(sample_idx: int, model_a: str, model_b: str) -> ComparisonKey:
    """Return a stable, order-independent content key for a pairwise comparison."""
    return (sample_idx, min(model_a, model_b), max(model_a, model_b))


@dataclass
class AgreementStats:
    """Tracks agreement between human and VLM judge."""

    agree: int = 0
    soft_disagree: int = 0  # one picks tie, other picks winner
    hard_disagree: int = 0  # both pick winners but opposite
    total: int = 0

    @property
    def agreement_rate(self) -> float:
        """Share of votes where the human and judge gave the same verdict."""
        return self.agree / self.total if self.total else 0.0

    @property
    def soft_disagree_rate(self) -> float:
        """Share of votes where one side picked a winner and the other a tie."""
        return self.soft_disagree / self.total if self.total else 0.0

    @property
    def hard_disagree_rate(self) -> float:
        return self.hard_disagree / self.total if self.total else 0.0


@dataclass
class ValidationComparison:
    """A single comparison for human validation.

    Built from enriched comparison data published by the judge.
    """

    comparison_id: int
    sample_idx: int
    model_a: str
    model_b: str
    winner: str  # judge's verdict (hidden during annotation)
    reason: str
    agreement: str  # jury agreement (e.g. "2/2")
    text_a: str  # OCR text from model A
    text_b: str  # OCR text from model B
    col_a: str
    col_b: str
    swapped: bool  # position-bias randomization for human display
    display_text_a: str = ""  # text shown to human (may be swapped)
    display_text_b: str = ""
    display_reason: str = ""  # judge reason aligned with displayed A/B order


def _is_split_jury(agreement: str | None) -> bool:
    """Check if a jury vote was split (e.g. '1/2' not '2/2')."""
    if not agreement or not isinstance(agreement, str):
        return False
    parts = agreement.split("/")
    return len(parts) == 2 and parts[0] != parts[1]


def _interleave_by_sample(
    comparisons: list[ValidationComparison],
) -> list[ValidationComparison]:
    """Interleave comparisons so you see different samples before repeating."""
    by_sample: dict[int, list[ValidationComparison]] = defaultdict(list)
    for comp in comparisons:
        by_sample[comp.sample_idx].append(comp)

    result: list[ValidationComparison] = []
    queues = list(by_sample.values())
    while queues:
        next_round = []
        for q in queues:
            result.append(q.pop(0))
            if q:
                next_round.append(q)
        queues = next_round
    return result


def _has_overlapping_cis(
    model_a: str,
    model_b: str,
    ci_map: dict[str, tuple[float, float]],
) -> bool:
    """Check if two models have overlapping (including touching) confidence intervals.

    Uses ``<=`` so boundary behavior matches ``elo.rankings_resolved``
    (``hi_of_lower >= lo_of_higher``).
    """
    if model_a not in ci_map or model_b not in ci_map:
        return True  # assume overlapping if CI data missing for a model
    a_low, a_high = ci_map[model_a]
    b_low, b_high = ci_map[model_b]
    return max(a_low, b_low) <= min(a_high, b_high)


def _flip_winner(winner: str) -> str:
    if winner == "A":
        return "B"
    if winner == "B":
        return "A"
    return winner


def _aggregate_validation_group(
    group_rows: list[dict[str, Any]],
) -> tuple[str, str, str]:
    """Combine one or more vote rows for the same page-pair into (winner, reason, agreement).

    All rows are aligned to ``group_rows[0]``'s ``(model_a, model_b)`` order.
    Single-row groups preserve their stored ``winner``, ``reason``, and
    ``agreement`` verbatim (backward-compatible with single-order and legacy
    collapsed-jury repos). Multi-row groups (both-order and/or multi-judge vote
    rows) derive the consensus winner from the exact Bradley-Terry per-order mean
    score around ``0.5`` (using exact ``Fraction`` arithmetic), label each
    vote's reason with its judge/order, and report ``"<matching>/<total>"`` so
    split/flipped pairs stay prioritized by :func:`_is_split_jury`.
    """
    first = group_rows[0]
    if len(group_rows) == 1:
        return (
            first.get("winner", "tie"),
            first.get("reason") or "",
            first.get("agreement") or "1/1",
        )

    anchor_a = first.get("model_a", "")
    anchor_b = first.get("model_b", "")

    aligned_winners: list[str] = []
    by_order: dict[str, list[Fraction]] = {}
    reason_parts: list[str] = []

    for row in group_rows:
        is_reversed = (
            row.get("model_a", "") == anchor_b
            and row.get("model_b", "") == anchor_a
            and anchor_a != anchor_b
        )
        raw_winner = row.get("winner", "tie")
        winner = _flip_winner(raw_winner) if is_reversed else raw_winner
        aligned_winners.append(winner)
        score_a = (
            Fraction(1) if winner == "A" else (Fraction(1, 2) if winner == "tie" else Fraction(0))
        )

        raw_reason = row.get("reason") or ""
        aligned_reason = _swap_reason_ab(raw_reason) if (is_reversed and raw_reason) else raw_reason

        raw_sf = row.get("shown_first") or ""
        aligned_sf = _flip_winner(raw_sf) if (is_reversed and raw_sf in ("A", "B")) else raw_sf
        order_key = aligned_sf if aligned_sf in ("A", "B") else ""
        by_order.setdefault(order_key, []).append(score_a)

        judge_model = row.get("judge_model") or ""
        label_bits: list[str] = []
        if judge_model:
            label_bits.append(judge_model)
        if aligned_sf in ("A", "B"):
            label_bits.append(f"Output {aligned_sf} first")
        verdict_label = f"Output {winner}" if winner in ("A", "B") else "tie"
        prefix = ", ".join(label_bits)
        tag = f"[{prefix}: {verdict_label}]" if prefix else f"[{verdict_label}]"
        if aligned_reason:
            reason_parts.append(f"{tag} {aligned_reason}")
        else:
            reason_parts.append(tag)

    # Mirror elo._page_win_matrix: average within each presentation order first,
    # then average equally across observed orders (dropping any auto-tie ""
    # bucket when judged orders exist).
    if len(by_order) > 1:
        by_order.pop("", None)
    order_means = [sum(scores, Fraction(0)) / len(scores) for scores in by_order.values()]
    mean_a = sum(order_means, Fraction(0)) / len(order_means)
    if mean_a > Fraction(1, 2):
        consensus = "A"
    elif mean_a < Fraction(1, 2):
        consensus = "B"
    else:
        consensus = "tie"

    total = len(aligned_winners)
    matching = sum(1 for w in aligned_winners if w == consensus)
    agreement = f"{matching}/{total}"
    return consensus, " | ".join(reason_parts), agreement


def build_validation_comparisons(
    comparison_rows: list[dict[str, Any]],
    *,
    leaderboard_rows: list[dict[str, Any]] | None = None,
    n: int | None = None,
    prioritize_splits: bool = True,
    seed: int = 42,
) -> list[ValidationComparison]:
    """Build validation comparisons from published judge results.

    Auto-ties (``agreement == "auto"``) are skipped because their outputs are
    identical and do not need human validation. Multiple vote rows for the same
    ``(sample_idx, model_a, model_b)`` page-pair (both-order and/or jury votes)
    are collapsed into one card with a BT-aligned consensus verdict and
    combined reasons so the viewer shows one card per pair and agreement stats
    never overwrite earlier votes.

    Args:
        comparison_rows: Rows from the comparisons config of a results dataset.
        leaderboard_rows: Leaderboard rows with elo_low/elo_high for focus-pairs.
            When provided, comparisons between models with overlapping CIs are
            prioritized (those are where human input can change the ranking).
        n: Max number of comparisons to include (None = all).
        prioritize_splits: Show split-jury / order-flip cases first (most informative).
        seed: Random seed for position-bias randomization.
    """
    rng = random.Random(seed)

    grouped: dict[ComparisonKey, list[dict[str, Any]]] = {}
    first_indices: dict[ComparisonKey, int] = {}
    for i, row in enumerate(comparison_rows):
        if row.get("agreement") == "auto":
            continue
        sample_idx = row.get("sample_idx", i)
        key = comparison_key(sample_idx, row.get("model_a", ""), row.get("model_b", ""))
        if key not in grouped:
            grouped[key] = []
            first_indices[key] = i
        grouped[key].append(row)

    comps: list[ValidationComparison] = []
    for key, group_rows in grouped.items():
        first = group_rows[0]
        first_idx = first_indices[key]
        winner, reason, agreement = _aggregate_validation_group(group_rows)

        swapped = rng.random() < 0.5
        text_a = first.get("text_a", "")
        text_b = first.get("text_b", "")

        if swapped:
            display_a, display_b = text_b, text_a
            display_reason = _swap_reason_ab(reason) if reason else ""
        else:
            display_a, display_b = text_a, text_b
            display_reason = reason

        comps.append(
            ValidationComparison(
                comparison_id=first_idx,
                sample_idx=first.get("sample_idx", first_idx),
                model_a=first.get("model_a", ""),
                model_b=first.get("model_b", ""),
                winner=winner,
                reason=reason,
                agreement=agreement,
                text_a=text_a,
                text_b=text_b,
                col_a=first.get("col_a", ""),
                col_b=first.get("col_b", ""),
                swapped=swapped,
                display_text_a=display_a,
                display_text_b=display_b,
                display_reason=display_reason,
            )
        )

    # Build CI map from leaderboard rows (if available and has CI data)
    ci_map: dict[str, tuple[float, float]] = {}
    if leaderboard_rows:
        for row in leaderboard_rows:
            model = row.get("model", "")
            lo = row.get("elo_low")
            hi = row.get("elo_high")
            if model and lo is not None and hi is not None:
                ci_map[model] = (lo, hi)

    if prioritize_splits and ci_map:
        # 4-tier priority: overlapping+split > overlapping+unanimous >
        # resolved+split > resolved+unanimous
        overlap_split: list[ValidationComparison] = []
        overlap_unanimous: list[ValidationComparison] = []
        resolved_split: list[ValidationComparison] = []
        resolved_unanimous: list[ValidationComparison] = []
        for c in comps:
            overlapping = _has_overlapping_cis(c.model_a, c.model_b, ci_map)
            split = _is_split_jury(c.agreement)
            if overlapping and split:
                overlap_split.append(c)
            elif overlapping:
                overlap_unanimous.append(c)
            elif split:
                resolved_split.append(c)
            else:
                resolved_unanimous.append(c)
        ordered = (
            _interleave_by_sample(overlap_split)
            + _interleave_by_sample(overlap_unanimous)
            + _interleave_by_sample(resolved_split)
            + _interleave_by_sample(resolved_unanimous)
        )
    elif prioritize_splits:
        splits = [c for c in comps if _is_split_jury(c.agreement)]
        unanimous = [c for c in comps if not _is_split_jury(c.agreement)]
        ordered = _interleave_by_sample(splits) + _interleave_by_sample(unanimous)
    else:
        ordered = _interleave_by_sample(comps)

    if n is not None and n < len(ordered):
        ordered = ordered[:n]

    # Re-assign comparison IDs after reordering
    return [
        ValidationComparison(
            comparison_id=i,
            sample_idx=c.sample_idx,
            model_a=c.model_a,
            model_b=c.model_b,
            winner=c.winner,
            reason=c.reason,
            agreement=c.agreement,
            text_a=c.text_a,
            text_b=c.text_b,
            col_a=c.col_a,
            col_b=c.col_b,
            swapped=c.swapped,
            display_text_a=c.display_text_a,
            display_text_b=c.display_text_b,
            display_reason=c.display_reason,
        )
        for i, c in enumerate(ordered)
    ]


def _annotation_key(ann: dict[str, Any]) -> ComparisonKey | None:
    """Extract a stable comparison key from an annotation dict, or None if invalid."""
    sample_idx = ann.get("sample_idx")
    model_a = ann.get("model_a")
    model_b = ann.get("model_b")
    if (
        not isinstance(sample_idx, int)
        or isinstance(sample_idx, bool)
        or not isinstance(model_a, str)
        or not isinstance(model_b, str)
        or not model_a
        or not model_b
    ):
        return None
    return comparison_key(sample_idx, model_a, model_b)


def _resolve_human_winner(
    ann: dict[str, Any],
    comp: ValidationComparison,
) -> Winner | None:
    """Resolve an annotation's canonical winner relative to ``(comp.model_a, comp.model_b)``.

    Returns ``None`` if ``winner`` is not in ``{"A", "B", "tie"}`` or cannot be
    mapped to ``comp``'s models.
    """
    raw_winner = ann.get("winner")
    if not isinstance(raw_winner, str) or raw_winner not in VALID_WINNERS:
        return None

    winner_model = ann.get("winner_model")
    if isinstance(winner_model, str) and winner_model:
        if raw_winner == "tie":
            return "tie" if winner_model == "tie" else None
        if winner_model == comp.model_a:
            return "A"
        if winner_model == comp.model_b:
            return "B"
        return None

    swapped = bool(ann["swapped"]) if "swapped" in ann else comp.swapped
    unswapped: str = raw_winner
    if swapped:
        if raw_winner == "A":
            unswapped = "B"
        elif raw_winner == "B":
            unswapped = "A"

    if unswapped == "tie":
        return "tie"

    ann_model_a = ann.get("model_a")
    ann_model_b = ann.get("model_b")
    chosen_model = ann_model_a if unswapped == "A" else ann_model_b
    if chosen_model == comp.model_a:
        return "A"
    if chosen_model == comp.model_b:
        return "B"
    return None


def _match_annotations(
    annotations: list[dict[str, Any]],
    comparisons: list[ValidationComparison],
) -> list[tuple[ValidationComparison, Winner]]:
    """Match annotations to comparisons by stable content key, deduplicating by latest entry."""
    comp_by_key = {comparison_key(c.sample_idx, c.model_a, c.model_b): c for c in comparisons}
    latest: dict[ComparisonKey, tuple[ValidationComparison, Winner]] = {}

    for ann in annotations:
        key = _annotation_key(ann)
        if key is None:
            continue
        comp = comp_by_key.get(key)
        if comp is None:
            continue
        human_winner = _resolve_human_winner(ann, comp)
        if human_winner is None:
            continue
        latest[key] = (comp, human_winner)

    return list(latest.values())


def compute_agreement(
    annotations: list[dict[str, Any]],
    comparisons: list[ValidationComparison],
) -> AgreementStats:
    """Compute agreement between human annotations and judge verdicts."""
    stats = AgreementStats()

    for comp, human_winner in _match_annotations(annotations, comparisons):
        judge_winner = comp.winner
        stats.total += 1

        if human_winner == judge_winner:
            stats.agree += 1
        elif human_winner == "tie" or judge_winner == "tie":
            stats.soft_disagree += 1
        else:
            stats.hard_disagree += 1

    return stats


def compute_human_elo(
    annotations: list[dict[str, Any]],
    comparisons: list[ValidationComparison],
    n_bootstrap: int = 1000,
) -> Leaderboard | None:
    """Compute ELO leaderboard from human annotations.

    Returns a ``Leaderboard`` from ``elo.py``, or None if no valid matched annotations.
    """
    from ocr_bench.elo import ComparisonResult, compute_elo

    model_set: set[str] = set()
    results: list[ComparisonResult] = []

    for comp, human_winner in _match_annotations(annotations, comparisons):
        model_set.add(comp.model_a)
        model_set.add(comp.model_b)
        results.append(
            ComparisonResult(
                sample_idx=comp.sample_idx,
                model_a=comp.model_a,
                model_b=comp.model_b,
                winner=human_winner,
            )
        )

    if not results:
        return None

    return compute_elo(results, sorted(model_set), n_bootstrap=n_bootstrap)


def save_annotations(
    path: str,
    metadata: dict[str, Any],
    annotations: list[dict[str, Any]],
) -> None:
    """Atomically save annotations to JSON file via a unique temporary file."""
    data = {"metadata": metadata, "annotations": annotations}
    target = Path(path)
    parent = target.parent if str(target.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def load_annotations(path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load annotations from JSON file. Returns (metadata, annotations)."""
    if not os.path.exists(path):
        return {}, []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("metadata", {}), data.get("annotations", [])


def _agreement_banner(stats: AgreementStats) -> str:
    """Format agreement stats for display."""
    if stats.total == 0:
        return ""

    parts = [f"Agree: {stats.agree}"]
    if stats.soft_disagree:
        parts.append(f"Soft: {stats.soft_disagree}")
    if stats.hard_disagree:
        parts.append(f"**Hard: {stats.hard_disagree}**")
    parts.append(f"(of {stats.total})")

    warning = ""
    if stats.total >= MIN_ANNOTATIONS_FOR_WARNING and stats.hard_disagree_rate > 0.25:
        warning = (
            f" -- Many hard disagreements ({stats.hard_disagree}/{stats.total}). "
            "Judge may not be calibrated for this content."
        )

    return f"Judge: {' | '.join(parts)}{warning}"
