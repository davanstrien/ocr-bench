"""Bradley-Terry rating computation for pairwise comparisons."""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal, NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

INITIAL_ELO: float = 1500.0
VALID_WINNERS: frozenset[str] = frozenset({"A", "B", "tie"})

# Weak L2 Gaussian prior on log-strengths (lambda = 0.05, sigma ~= 4.47 in
# natural log-odds, ~777 Elo SD). Makes the objective strictly convex with a
# unique zero-centered minimum so 100%-win/loss models and bootstrap replicates
# stay finite without poisoning unrelated models' CIs, while shifting ratings by
# <1 Elo on boards of 50+ pages (with modest shrinkage on smaller lopsided boards).
BT_PRIOR_STRENGTH: float = 0.05
_ELO_SCALE: float = 400.0 / math.log(10.0)

# Swap "Output A"/"Output B" references (plus paired forms like "Output A and B",
# "Output A/B", "Output A, B", and comparative "than A"/"than B") when
# canonicalising swapped reasons. Scoped so prose ("output a clean line",
# "outputs A instead of 4", "better than a") and font names ("OCR A") stay untouched.
_REASON_OUTPUT_RE = re.compile(
    r"\b(?:"
    r"((?i:outputs?)\s+)([AB])(\s*/\s*|,\s*|\s+(?:and|or|vs\.?|versus|&)\s+)([AB])"
    r"|((?i:output|than)\s+)([AB])"
    r")\b"
)

Winner = Literal["A", "B", "tie"]
ShownFirst = Literal["A", "B", ""]


# A page-level bootstrap has few distinct resamples on a handful of pages, and
# identical pages give zero-width intervals. Do not call a ranking resolved below this.
MIN_PAGES_TO_RESOLVE = 10

# The paired bootstrap test behind the rank ranges calls two equally good models
# apart too often on few pages: in simulations about 9% of the time at 10 pages,
# 7% at 20, 6% at 30 and 5% at 300, against the 5% it is set to. A model on
# fewer pages than this is not tested against any model.
MIN_PAGES_FOR_RANK_RANGE = 20

# A percentile bound from a few replicates is close to the smallest one, so the
# rank ranges are left out below this number of replicates.
MIN_REPLICATES_FOR_RANK_RANGE = 100


@dataclass
class ComparisonResult:
    """Result of a single pairwise comparison, ready for ELO computation."""

    sample_idx: int
    model_a: str
    model_b: str
    winner: Winner
    reason: str = ""
    agreement: str = "1/1"
    # In-memory only: True while ``winner`` is still in the order the judge saw
    # (Output A = model_b). Stored rows hold the un-swapped winner, so a result
    # loaded from the Hub always has ``swapped=False``.
    swapped: bool = False
    # Which model's output the judge saw first, as "Output A": "A" (model_a) or
    # "B" (model_b), the same letters as ``winner``, so ``winner == shown_first``
    # means the first output shown won. "" when no judge saw the pair (an
    # auto-tie) or the row predates this field. Stored with the comparison;
    # never used to un-swap.
    shown_first: ShownFirst = ""
    text_a: str = ""
    text_b: str = ""
    col_a: str = ""
    col_b: str = ""
    # Whether the judge read a cut version of the output. None on a stored row
    # that does not record it.
    truncated_a: bool | None = False
    truncated_b: bool | None = False
    # Hash of the source/judge/sampling provenance for safe incremental resume.
    # Historical rows lack it and must not be silently reused.
    provenance_hash: str = ""
    # Individual judge backend name (e.g. "Qwen/Qwen3.8-27B"), or "" for
    # auto-ties and legacy rows written before per-vote storage.
    judge_model: str = ""
    # Backend completion finish_reason (e.g. "stop", "length"), or "" for
    # auto-ties and legacy rows.
    finish_reason: str = ""


@dataclass(frozen=True)
class FailurePolicy:
    min_coverage: float = 0.90
    one_sided_failure: Literal["loss", "exclude"] = "loss"
    double_failure: Literal["exclude"] = "exclude"

    def __post_init__(self) -> None:
        if not 0 <= self.min_coverage <= 1:
            raise ValueError("min_coverage must be between 0 and 1")
        if self.one_sided_failure not in ("loss", "exclude") or self.double_failure != "exclude":
            raise ValueError("Invalid failure policy")


DEFAULT_FAILURE_POLICY = FailurePolicy()
CONFIRMED_FAILURE_STATUSES = frozenset({"missing", "error", "timeout", "sentinel"})


def build_failure_policy_comparisons(
    statuses: dict[int, dict[str, str]],
    policy: FailurePolicy = DEFAULT_FAILURE_POLICY,
    *,
    loops: set[tuple[int, str]] | None = None,
) -> list[ComparisonResult]:
    """Emit only automatic losses, not judgeable pairs or zero-weight double failures.

    Statuses are keyed by page index then model; callers mark sentinel text as
    ``sentinel``. Omitted models on a page are missing. A single heuristic loop
    isn't a confirmed failure. Two loops must not award either side BT points.
    """
    if policy.one_sided_failure == "exclude":
        return []
    models = sorted({name for page in statuses.values() for name in page})
    rows = []
    for idx, page in statuses.items():
        failed = {
            name for name in models if page.get(name, "missing") in CONFIRMED_FAILURE_STATUSES
        }
        for a, b in combinations(models, 2):
            if (a in failed) == (b in failed):
                continue
            if loops and (idx, a) in loops and (idx, b) in loops:
                continue
            rows.append(
                ComparisonResult(
                    idx,
                    a,
                    b,
                    "B" if a in failed else "A",
                    agreement="auto",
                    reason="Confirmed one-sided OCR failure",
                )
            )
    return rows


class SeparatedPartition(NamedTuple):
    rankable_models: list[str]
    separated_top: list[str]
    separated_bottom: list[str]
    observed_records: dict[str, dict[str, int]]


def partition_separated_models(
    models: list[str], results: Iterable[ComparisonResult]
) -> SeparatedPartition:
    """Partition once on the observed slice, before removing any opponents."""
    records = {model: {"wins": 0, "losses": 0, "ties": 0} for model in models}
    in_grid = (r for r in results if r.model_a in records and r.model_b in records)
    for (_, a, b), by_order in _effective_pair_scores(in_grid).items():
        for scores in by_order.values():
            for score in scores:
                if score == 0.5:
                    records[a]["ties"] += 1
                    records[b]["ties"] += 1
                else:
                    win, loss = (a, b) if score == 1 else (b, a)
                    records[win]["wins"] += 1
                    records[loss]["losses"] += 1
    top, bottom, remaining = [], [], []
    for model, record in records.items():
        if record["wins"] and not (record["losses"] or record["ties"]):
            top.append(model)
        elif record["losses"] and not (record["wins"] or record["ties"]):
            bottom.append(model)
        else:
            remaining.append(model)
    return SeparatedPartition(remaining, top, bottom, records)


@dataclass(frozen=True)
class OrderBiasDiagnostics:
    """Position-bias and order-consistency diagnostics over judged comparisons.

    - ``both_order_pairs``: number of ``(sample_idx, pair, judge_model)`` groups
      that have valid verdicts in both A/B presentation orders.
    - ``order_consistency``: fraction of ``both_order_pairs`` whose two orders
      gave the same canonical (unswapped) verdict, or ``None`` when there are
      no paired both-order comparisons.
    - ``hard_flip_rate``: fraction of ``both_order_pairs`` where one order
      picked ``model_a`` and the other picked ``model_b`` (excluding ties), or
      ``None`` when there are no paired both-order comparisons.
    - ``first_shown_win_rate``: fraction of decisive (``A``/``B``) judged
      verdicts with a recorded display order that picked whichever output was
      shown first (``winner == shown_first``), or ``None`` when none exist.
    """

    both_order_pairs: int = 0
    order_consistency: float | None = None
    hard_flip_rate: float | None = None
    first_shown_win_rate: float | None = None


@dataclass
class Leaderboard:
    """ELO leaderboard computed from pairwise comparison results."""

    elo: dict[str, float] = field(default_factory=dict)
    wins: dict[str, int] = field(default_factory=dict)
    losses: dict[str, int] = field(default_factory=dict)
    ties: dict[str, int] = field(default_factory=dict)
    comparison_log: list[dict[str, object]] = field(default_factory=list)
    elo_ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    pages_by_model: dict[str, int] = field(default_factory=dict)
    # model → its rank range (first rank, last rank), from the paired bootstrap
    # of rating differences (see ``_rank_ranges``). Empty without a bootstrap,
    # with too few resamples, or with fewer than two models on enough pages.
    rank_range: dict[str, tuple[int, int]] = field(default_factory=dict)

    documents_by_model: dict[str, int] = field(default_factory=dict)

    @property
    def _bootstrap_counts(self) -> dict[str, int]:
        return self.documents_by_model or self.pages_by_model

    def has_enough_pages_to_resolve(self, model: str) -> bool:
        """False when a model rests on too few independent pages or documents.

        Counts are per model, because targeted judging can give one model far
        fewer pages than the rest of the board. Boards with no recorded page
        counts are not gated.
        """
        if not self._bootstrap_counts:
            return True
        return self._bootstrap_counts.get(model, 0) >= MIN_PAGES_TO_RESOLVE

    @property
    def ranked(self) -> list[tuple[str, float]]:
        """Models sorted by ELO descending, with model name as a stable tie-break."""
        return sorted(self.elo.items(), key=lambda item: (-item[1], item[0]))

    def win_pct(self, model: str) -> float | None:
        """Win percentage for a model, or None if no comparisons."""
        total = self.wins[model] + self.losses[model] + self.ties[model]
        if total == 0:
            return None
        return self.wins[model] / total * 100


def _unswap_winner(winner: Winner, swapped: bool) -> Winner:
    """Validate and unswap winner if positions were randomized."""
    if winner not in VALID_WINNERS:
        raise ValueError(f"Invalid winner: {winner!r} (expected 'A', 'B', or 'tie')")
    if swapped:
        if winner == "A":
            return "B"
        if winner == "B":
            return "A"
    return winner


def _flip_ab(letter: str) -> str:
    return "B" if letter == "A" else "A"


def _swap_reason_ab(reason: str) -> str:
    """Flip Output A/B references in a judge reason when display order was swapped."""

    def _replace(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            return (
                f"{match.group(1)}{_flip_ab(match.group(2))}"
                f"{match.group(3)}{_flip_ab(match.group(4))}"
            )
        return f"{match.group(5)}{_flip_ab(match.group(6))}"

    return _REASON_OUTPUT_RE.sub(_replace, reason)


def rankable_together(models: list[str], comparisons: list[ComparisonResult]) -> bool:
    """Whether the comparison graph identifies every model's rating without a prior.

    Draw an arrow from each model to every model it beat or tied. Under
    unregularized Bradley-Terry (Ford's condition), ratings are uniquely
    identified by the data alone iff every model can reach every other along the
    arrows. This is False when two groups were never compared, or when one group
    beat or lost to the other in every comparison.
    """
    if len(models) < 2:
        return False
    model_set = set(models)
    in_grid: list[ComparisonResult] = []
    for c in comparisons:
        if c.model_a == c.model_b:
            raise ValueError(f"Self-comparison for model {c.model_a!r}")
        if c.model_a in model_set and c.model_b in model_set:
            in_grid.append(c)
    win_counts, _ = _build_win_matrix(in_grid)
    beat: dict[str, set[str]] = {model: set() for model in models}
    beaten_by: dict[str, set[str]] = {model: set() for model in models}
    for (winner_model, loser_model), weight in win_counts.items():
        if weight > 0:
            beat[winner_model].add(loser_model)
            beaten_by[loser_model].add(winner_model)
    return _reaches_all(models, beat) and _reaches_all(models, beaten_by)


def _reaches_all(models: list[str], arrows: dict[str, set[str]]) -> bool:
    reached, todo = {models[0]}, [models[0]]
    while todo:
        for other in arrows[todo.pop()] - reached:
            reached.add(other)
            todo.append(other)
    return reached == set(models)


def compute_order_bias_diagnostics(
    results: Iterable[ComparisonResult],
) -> OrderBiasDiagnostics:
    """Compute both-order flip/consistency and first-shown win-rate diagnostics.

    Auto-ties (``agreement == "auto"``) and rows without a recorded display
    order (``shown_first == ""``) are excluded. Both-order consistency and hard
    flips are paired per ``(sample_idx, canonical_pair, judge_model)`` so votes
    from different judges are never cross-paired.
    """
    paired_votes: dict[tuple[int, str, str, str], dict[str, str]] = {}
    decisive_shown = 0
    first_shown_wins = 0

    for r in results:
        if r.agreement == "auto" or r.shown_first not in ("A", "B"):
            continue
        if r.model_a == r.model_b:
            raise ValueError(f"Self-comparison for model {r.model_a!r}")
        winner = _unswap_winner(r.winner, r.swapped)
        lo, hi = (r.model_a, r.model_b) if r.model_a <= r.model_b else (r.model_b, r.model_a)
        first_model = r.model_a if r.shown_first == "A" else r.model_b
        if winner == "A":
            verdict = r.model_a
        elif winner == "B":
            verdict = r.model_b
        else:
            verdict = "tie"

        if winner in ("A", "B"):
            decisive_shown += 1
            if winner == r.shown_first:
                first_shown_wins += 1

        group = paired_votes.setdefault((r.sample_idx, lo, hi, r.judge_model), {})
        group[first_model] = verdict

    both_order_pairs = 0
    consistent = 0
    hard_flips = 0
    for (_, lo, hi, _), by_first in paired_votes.items():
        if lo in by_first and hi in by_first:
            both_order_pairs += 1
            w1, w2 = by_first[lo], by_first[hi]
            if w1 == w2:
                consistent += 1
            elif w1 != "tie" and w2 != "tie":
                hard_flips += 1

    return OrderBiasDiagnostics(
        both_order_pairs=both_order_pairs,
        order_consistency=(consistent / both_order_pairs) if both_order_pairs else None,
        hard_flip_rate=(hard_flips / both_order_pairs) if both_order_pairs else None,
        first_shown_win_rate=(first_shown_wins / decisive_shown) if decisive_shown else None,
    )


def _effective_pair_scores(
    results: Iterable[ComparisonResult],
) -> dict[tuple[int, str, str], dict[str, list[float]]]:
    """Canonical scores for the first model, grouped by page, pair and display order."""
    pair_order_scores: dict[tuple[int, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for r in results:
        if r.model_a == r.model_b:
            raise ValueError(f"Self-comparison for model {r.model_a!r}")
        winner = _unswap_winner(r.winner, r.swapped)

        lo, hi = (r.model_a, r.model_b) if r.model_a <= r.model_b else (r.model_b, r.model_a)
        if winner == "tie":
            score_lo = 0.5
        else:
            winning_model = r.model_a if winner == "A" else r.model_b
            score_lo = 1.0 if winning_model == lo else 0.0

        if r.shown_first == "A":
            order_key = r.model_a
        elif r.shown_first == "B":
            order_key = r.model_b
        else:
            order_key = ""

        pair_order_scores[(r.sample_idx, lo, hi)][order_key].append(score_lo)

    for by_order in pair_order_scores.values():
        # If judged orders exist for this pair, ignore any auto-tie ("") bucket
        # so mixed rows never dilute judged presentation orders into a 3rd bucket.
        if len(by_order) > 1:
            by_order.pop("", None)
    return pair_order_scores


def _page_win_matrix(
    page_results: list[ComparisonResult],
) -> tuple[dict[tuple[str, str], float], set[str]]:
    """Aggregate all vote rows on one page into order-balanced, pair-weighted wins.

    Every distinct unordered ``(model_a, model_b)`` pair present on this page
    has total weight ``1.0``. Votes are averaged within each presentation order
    (``shown_first``) first, then averaged equally across the observed orders
    (``0.5`` per order in both-order mode). That way uneven judge failures or
    budget cuts across the two orders never re-introduce position bias (for
    example, 3 jury votes for A in order 1 and 1 surviving vote for B in order
    2 score ``0.5 / 0.5``, not ``0.75 / 0.25``). Because the Bradley-Terry
    log-likelihood is linear in the sufficient statistics ``(w_ij, w_ji)``,
    weighting each pair to total ``1.0`` ensures both-order judging and juries
    never inflate effective sample size or artificially shrink bootstrap CIs.
    """
    models_seen: set[str] = set()
    win_counts: dict[tuple[str, str], float] = defaultdict(float)
    for (_, lo, hi), by_order in _effective_pair_scores(page_results).items():
        models_seen.update((lo, hi))
        order_means = [sum(scores) / len(scores) for scores in by_order.values()]
        mean_lo = sum(order_means) / len(order_means)
        win_counts[(lo, hi)] += mean_lo
        win_counts[(hi, lo)] += 1.0 - mean_lo

    return win_counts, models_seen


def _build_win_matrix(
    results: list[ComparisonResult],
) -> tuple[dict[tuple[str, str], float], set[str]]:
    """Aggregate wins per ordered pair across pages.

    Each ``(sample_idx, model_a, model_b)`` pair contributes total weight
    ``1.0`` split equally across all its vote rows (see :func:`_page_win_matrix`).
    Single-vote pairs reduce to ``(1.0, 0.0)`` for a win and ``(0.5, 0.5)`` for
    a tie.

    Returns ``(win_counts, models_seen)`` where ``win_counts[(i, j)]`` is the
    total fractional wins of ``i`` over ``j``.
    """
    by_page: dict[int, list[ComparisonResult]] = {}
    for r in results:
        by_page.setdefault(r.sample_idx, []).append(r)

    win_counts: dict[tuple[str, str], float] = defaultdict(float)
    models_seen: set[str] = set()
    for page_results in by_page.values():
        page_wins, page_models = _page_win_matrix(page_results)
        models_seen.update(page_models)
        for pair, value in page_wins.items():
            win_counts[pair] += value

    return win_counts, models_seen


def _bt_mle(
    win_counts: dict[tuple[str, str], float],
    model_names: list[str],
    prior: float = BT_PRIOR_STRENGTH,
) -> dict[str, float]:
    """Fit regularized Bradley-Terry log-strengths via L-BFGS-B.

    Returns zero-centered ``log_theta`` per model (``theta = exp(log_theta)``).
    A weak L2 prior makes the objective strictly convex and invariant to model
    ordering, preventing divergence on 100%-win/loss models or disconnected
    components while leaving well-identified ratings virtually unchanged.
    """
    n = len(model_names)
    if n == 0:
        return {}
    if n == 1:
        return {model_names[0]: 0.0}

    idx = {name: i for i, name in enumerate(model_names)}

    # Collect all unordered pairs with nonzero games
    i_list: list[int] = []
    j_list: list[int] = []
    w_ij_list: list[float] = []
    w_ji_list: list[float] = []
    for i_name in model_names:
        for j_name in model_names:
            if i_name >= j_name:
                continue
            w_ij = win_counts.get((i_name, j_name), 0.0)
            w_ji = win_counts.get((j_name, i_name), 0.0)
            if w_ij + w_ji > 0:
                i_list.append(idx[i_name])
                j_list.append(idx[j_name])
                w_ij_list.append(w_ij)
                w_ji_list.append(w_ji)

    if not i_list:
        return dict.fromkeys(model_names, 0.0)

    i_idx = np.asarray(i_list, dtype=np.intp)
    j_idx = np.asarray(j_list, dtype=np.intp)
    w_ij_arr = np.asarray(w_ij_list, dtype=np.float64)
    w_ji_arr = np.asarray(w_ji_list, dtype=np.float64)
    totals = w_ij_arr + w_ji_arr

    def nll_and_gradient(log_theta: np.ndarray) -> tuple[float, np.ndarray]:
        diff = log_theta[i_idx] - log_theta[j_idx]
        # log(sigmoid(diff)) = -logaddexp(0, -diff); log(1 - sigmoid(diff)) = -logaddexp(0, diff)
        nll = -(
            w_ij_arr * (-np.logaddexp(0.0, -diff)) + w_ji_arr * (-np.logaddexp(0.0, diff))
        ).sum() + 0.5 * prior * float(np.dot(log_theta, log_theta))
        p_ij = expit(diff)
        residual = w_ij_arr - totals * p_ij
        grad = prior * log_theta
        np.add.at(grad, i_idx, -residual)
        np.add.at(grad, j_idx, residual)
        return float(nll), grad

    result = minimize(
        nll_and_gradient,
        np.zeros(n, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
    )
    if not result.success:
        raise RuntimeError(f"Bradley-Terry optimization failed: {result.message}")

    log_theta = result.x - result.x.mean()
    return {name: float(log_theta[idx[name]]) for name in model_names}


def _log_theta_to_elo(log_theta: dict[str, float], center: float = INITIAL_ELO) -> dict[str, float]:
    """Convert BT log-strengths directly to the ELO scale without exp/log round-trips.

    ELO_i = 400 / ln(10) * (log_theta_i - mean(log_theta)) + center
    """
    if not log_theta:
        return {}
    mean_lt = sum(log_theta.values()) / len(log_theta)
    return {name: _ELO_SCALE * (lt - mean_lt) + center for name, lt in log_theta.items()}


def _document_id(doc_ids: dict[int, str], idx: int) -> str:
    if idx not in doc_ids:
        raise ValueError(f"Missing document_id for sample_idx {idx}")
    return doc_ids[idx]


def _bootstrap_replicates(
    results: list[ComparisonResult],
    model_names: list[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
    doc_ids: dict[int, str] | None = None,
) -> list[dict[str, float]]:
    """Resample whole documents (or pages by default), preserving page weights."""
    if not results or not model_names:
        return []

    rng = random.Random(seed)
    groups: dict[int | str, list[ComparisonResult]] = defaultdict(list)
    for result in results:
        idx = result.sample_idx
        groups[idx if doc_ids is None else _document_id(doc_ids, idx)].append(result)
    # Build within-page weights *before* summing pages. Redrawing one document
    # must add all its page matrices again, not collapse repeated page IDs.
    entries = [_build_win_matrix(groups[key]) for key in sorted(groups)]
    full_win_counts: dict[tuple[str, str], float] = defaultdict(float)
    for group_wins, _ in entries:
        for pair, value in group_wins.items():
            full_win_counts[pair] += value
    full_elos = _log_theta_to_elo(_bt_mle(full_win_counts, model_names))

    replicates: list[dict[str, float]] = []
    for _ in range(n_bootstrap):
        sampled_groups = rng.choices(entries, k=len(entries))
        win_counts: dict[tuple[str, str], float] = defaultdict(float)
        models_seen: set[str] = set()
        for group_wins, group_models in sampled_groups:
            models_seen.update(group_models)
            for pair, value in group_wins.items():
                win_counts[pair] += value
        # A model absent from every resampled page has no evidence in this
        # replicate, so it gets no rating rather than an arbitrary one.
        replicate_models = [name for name in model_names if name in models_seen]
        log_theta = _bt_mle(win_counts, replicate_models)
        elos = _log_theta_to_elo(log_theta)
        # Each fit is centred on its own models. Without this shift, a replicate
        # that omits a model sits on a different scale from the others.
        scale_shift = sum(full_elos[name] - elos[name] for name in replicate_models) / len(
            replicate_models
        )
        replicates.append({name: elos[name] + scale_shift for name in replicate_models})
    return replicates


def _percentile_bounds(samples: list[float], ci: float = 0.95) -> tuple[float, float]:
    """The lower and upper percentile of ``samples`` for a ``ci`` interval."""
    ordered = sorted(samples)
    alpha = (1.0 - ci) / 2.0
    lo_pct = alpha * 100
    hi_pct = (1.0 - alpha) * 100
    lo_idx = int(len(ordered) * lo_pct / 100)
    hi_idx = min(int(len(ordered) * hi_pct / 100), len(ordered) - 1)
    return ordered[lo_idx], ordered[hi_idx]


def _intervals(
    replicates: list[dict[str, float]], model_names: list[str], ci: float = 0.95
) -> dict[str, tuple[float, float]]:
    """Percentile interval of each model's rating over the bootstrap replicates."""
    cis: dict[str, tuple[float, float]] = {}
    for name in model_names:
        samples = [replicate[name] for replicate in replicates if name in replicate]
        if samples:
            cis[name] = _percentile_bounds(samples, ci)
    return cis


def _bootstrap_ci(
    results: list[ComparisonResult],
    model_names: list[str],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute bootstrap confidence intervals for ELO ratings.

    Percentile intervals over page-level resamples (see
    :func:`_bootstrap_replicates`).
    """
    replicates = _bootstrap_replicates(results, model_names, n_bootstrap=n_bootstrap, seed=seed)
    return _intervals(replicates, model_names, ci)


def _clearly_above(
    higher: str, lower: str, replicates: list[dict[str, float]], ci: float = 0.95
) -> bool:
    """Whether ``higher`` is rated above ``lower`` on this data, beyond resampling noise.

    The difference is taken within each replicate, where both ratings come
    from the same resampled pages, and it is clear when its percentile interval
    lies above zero.

    This test can call two models apart whose own intervals overlap. On boards
    of three or more models the rule "the two intervals do not overlap" is
    stricter: in simulations it called equally good models apart about 1% of
    the time, against 6 to 7% for this test, and separated fewer models that
    do differ. On a board of two models the two rules gave the same answer
    (about 4%). Neither rule implies the other for every set of replicates.
    """
    differences = [
        replicate[higher] - replicate[lower]
        for replicate in replicates
        if higher in replicate and lower in replicate
    ]
    if not differences:
        return False
    low, _ = _percentile_bounds(differences, ci)
    return low > 0


def _rank_ranges(
    elo: dict[str, float],
    replicates: list[dict[str, float]],
    pages_by_model: dict[str, int],
    ci: float = 0.95,
) -> dict[str, tuple[int, int]]:
    """The rank range of each model: (first rank, last rank).

    A model's best rank is one more than the number of models clearly above it;
    its worst rank is the number of models minus those clearly below it (see
    :func:`_clearly_above`). The range is then widened, if needed, to include
    the model's rank in the fit on all pages.

    A range of one rank means the model is clearly apart from every other
    model in ``elo``. A wider range does not say which models tested clearly
    above or below it, and the widening to the fitted rank can hide how many
    did. Two ranges do not decide a pair: two models with overlapping ranges
    can be clearly apart, and two models with ranges that do not overlap can
    fail the test for that pair (A tests clearly above C and D, C and D test
    clearly above B, and the difference between A and B is still not clear).

    A model on fewer than ``MIN_PAGES_FOR_RANK_RANGE`` bootstrap units (pages
    or documents) is not tested against any model. There are no ranges when
    fewer than two models have that many units (no pair can be tested), or
    with fewer than ``MIN_REPLICATES_FOR_RANK_RANGE`` replicates.

    The tests are one per pair at the 95% level, with no correction for the
    number of pairs. The rate at which equally good models are called apart
    depends on the data: two models with the same rating in every replicate
    are never called apart, and in simulations (Bradley-Terry results, every
    pair on every page, 20 pages or more) it was 4 to 7% of pairs. In the same
    simulations about 99% of models had their true rank inside their range.
    """
    if len(replicates) < MIN_REPLICATES_FOR_RANK_RANGE:
        return {}
    names = sorted(elo, key=lambda name: (-elo[name], name))
    enough_pages = {name: pages_by_model.get(name, 0) >= MIN_PAGES_FOR_RANK_RANGE for name in names}
    if sum(enough_pages.values()) < 2:
        return {}
    ranges: dict[str, tuple[int, int]] = {}
    for position, name in enumerate(names, start=1):
        clearly_above_it = 0
        clearly_below_it = 0
        for other in names:
            if other == name or not (enough_pages[name] and enough_pages[other]):
                continue
            if _clearly_above(other, name, replicates, ci):
                clearly_above_it += 1
            elif _clearly_above(name, other, replicates, ci):
                clearly_below_it += 1
        best = min(1 + clearly_above_it, position)
        worst = max(len(names) - clearly_below_it, position)
        ranges[name] = (best, worst)
    return ranges


def rankings_resolved(board: Leaderboard) -> bool:
    """Check if all adjacent ranks have non-overlapping 95% CIs.

    Returns True when the ranking order is statistically resolved — i.e. for
    every pair of adjacent models in the ranking, the higher-ranked model's
    CI lower bound exceeds the lower-ranked model's CI upper bound and both
    models rest on enough distinct bootstrap units (pages or documents).
    """
    if not board.elo_ci:
        return False
    ranked = board.ranked
    if len(ranked) < 2:
        return False
    for i in range(len(ranked) - 1):
        model_hi, _ = ranked[i]
        model_lo, _ = ranked[i + 1]
        if model_hi not in board.elo_ci or model_lo not in board.elo_ci:
            return False
        if not (
            board.has_enough_pages_to_resolve(model_hi)
            and board.has_enough_pages_to_resolve(model_lo)
        ):
            return False
        lo_of_higher, _ = board.elo_ci[model_hi]
        _, hi_of_lower = board.elo_ci[model_lo]
        if hi_of_lower >= lo_of_higher:
            return False  # CIs overlap
    return True


def compute_elo(
    results: list[ComparisonResult],
    model_names: list[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
    doc_ids: dict[int, str] | None = None,
) -> Leaderboard:
    """Compute ELO ratings from pairwise comparison results using regularized Bradley-Terry.

    Handles position-bias unswapping: if a result has swapped=True,
    the winner is flipped before updating ratings.

    Bootstrap confidence intervals are computed when n_bootstrap > 0. Supply
    doc_ids to resample documents instead of individual pages.
    """
    board = Leaderboard(
        elo={m: INITIAL_ELO for m in model_names},
        wins={m: 0 for m in model_names},
        losses={m: 0 for m in model_names},
        ties={m: 0 for m in model_names},
    )

    pages_seen: dict[str, set[int]] = {name: set() for name in model_names}

    # Tally wins/losses/ties and build comparison log
    for r in results:
        if r.model_a == r.model_b:
            raise ValueError(f"Self-comparison for model {r.model_a!r}")
        winner = _unswap_winner(r.winner, r.swapped)
        pages_seen.setdefault(r.model_a, set()).add(r.sample_idx)
        pages_seen.setdefault(r.model_b, set()).add(r.sample_idx)

        if winner == "A":
            board.wins[r.model_a] += 1
            board.losses[r.model_b] += 1
        elif winner == "B":
            board.losses[r.model_a] += 1
            board.wins[r.model_b] += 1
        else:
            board.ties[r.model_a] += 1
            board.ties[r.model_b] += 1

        # Canonicalise the reason text so label references match model_a/model_b
        reason = _swap_reason_ab(r.reason) if (r.swapped and r.reason) else r.reason

        board.comparison_log.append(
            {
                "sample_idx": r.sample_idx,
                "model_a": r.model_a,
                "model_b": r.model_b,
                "winner": winner,
                "reason": reason,
                "agreement": r.agreement,
                "shown_first": r.shown_first,
                "judge_model": r.judge_model,
                "finish_reason": r.finish_reason,
                "text_a": r.text_a,
                "text_b": r.text_b,
                "col_a": r.col_a,
                "col_b": r.col_b,
                # Keyed to model_a/model_b (like text_a/text_b), so no swap
                # flip: truncated_a is always about model_a's output.
                "truncated_a": r.truncated_a,
                "truncated_b": r.truncated_b,
                "provenance_hash": r.provenance_hash,
            }
        )

    if results:
        board.pages_by_model = {name: len(pages) for name, pages in pages_seen.items()}

        if doc_ids is not None:
            board.documents_by_model = {
                name: len({_document_id(doc_ids, idx) for idx in pages})
                for name, pages in pages_seen.items()
            }

    # Fit regularized BT log-strengths
    win_counts, _ = _build_win_matrix(results)
    log_theta = _bt_mle(win_counts, model_names)
    board.elo = _log_theta_to_elo(log_theta)

    # Bootstrap CIs
    if n_bootstrap > 0 and results:
        replicates = _bootstrap_replicates(
            results, model_names, n_bootstrap=n_bootstrap, seed=seed, doc_ids=doc_ids
        )
        board.elo_ci = _intervals(replicates, model_names)
        board.rank_range = _rank_ranges(board.elo, replicates, board._bootstrap_counts)

    return board
