"""Deterministic workspace scoring and shared whole-sample evaluation primitives."""

from __future__ import annotations

import re
import shlex
import statistics
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from rapidfuzz.distance import Levenshtein

from ocr_bench.agent_io import WorkspaceError, WorkspaceNotFoundError
from ocr_bench.elo import CONFIRMED_FAILURE_STATUSES, DEFAULT_FAILURE_POLICY
from ocr_bench.judge import MAX_OCR_TEXT_LENGTH, is_sentinel
from ocr_bench.screen import MIN_MODELS, loop_kind, screen_outputs
from ocr_bench.workspace import Row, Workspace

GT_NORMALIZE_VERSION = "v1"
NormalizeMode = Literal["diplomatic", "reading", "raw"]
_READING = str.maketrans({"ſ": "s", "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})
_LONG_S_KEY = str.maketrans({"ſ": "s", "f": "s"})
_WORD = re.compile(r"[^\W_]+")
_DIGITS = re.compile(r"\d+")


def normalize_gt_text(text: str, mode: NormalizeMode = "reading") -> str:
    if mode == "raw":
        return text
    if mode not in ("diplomatic", "reading"):
        raise ValueError(f"Unknown GT normalization mode: {mode!r}")
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n\v\f\x85\u2028\u2029]+", " ", text).strip()
    return text.translate(_READING) if mode == "reading" else text


def select_pages(workspace: Workspace, split: str | None, command: str) -> dict[str, Row]:
    pages = workspace.read_pages().to_pylist()
    splits = sorted({page["split"] for page in pages})
    path = shlex.quote(workspace.store.location)
    if not splits:
        raise WorkspaceError(
            "No pages in workspace.", remediation_command=f"ocr-bench inspect {path}"
        )
    if split is None and len(splits) == 1:
        split = splits[0]
    if split not in splits:
        problem = "Specify --split" if split is None else f"Unknown split {split!r}"
        if command == "share":
            remedy = (
                f"ocr-bench share {path} <dest> --alias <alias> "
                f"--split {shlex.quote(splits[0])} --dry-run"
            )
        else:
            remedy = f"ocr-bench {command} {path} --split {shlex.quote(splits[0])}"
        raise WorkspaceError(
            f"{problem}; available splits: {splits}",
            hint="Choose exactly one of the listed splits.",
            remediation_command=remedy,
            details={"splits": splits},
        )
    return {p["page_id"]: p for p in pages if p["split"] == split}


@dataclass(frozen=True)
class PageOutput:
    status: str
    raw_text: str
    loop: bool

    @property
    def failed(self) -> bool:
        return self.status in CONFIRMED_FAILURE_STATUSES

    @classmethod
    def from_row(cls, row: Row | None) -> PageOutput:
        if row is None:
            return cls("missing", "", False)
        raw = row["raw_text"]
        status = "sentinel" if is_sentinel(raw) else row["status"]
        return cls(status, raw, loop_kind(raw) is not None)


def iter_runs(
    workspace: Workspace, pages: dict[str, Row], runs: Sequence[str] | None
) -> Iterator[tuple[Row, dict[str, PageOutput]]]:
    manifests = {m["output_run_id"]: m for m in workspace.output_manifests()}
    requested = list(manifests) if runs is None else list(dict.fromkeys(runs))
    unknown = sorted(set(requested) - manifests.keys())
    if not requested or unknown:
        message = (
            f"Unknown output_run_id(s): {unknown}" if unknown else "No output runs to evaluate"
        )
        raise WorkspaceError(
            f"{message}; available runs: {list(manifests)}",
            hint="Check the imported outputs or add a run with add-output.",
            remediation_command=f"ocr-bench inspect {shlex.quote(workspace.store.location)} --json",
            details={"runs": list(manifests)},
        )
    for run in requested:
        manifest = manifests[run]
        model = {
            k: manifest[k] for k in ("output_run_id", "model_name", "model_id", "producer_kind")
        }
        rows = {r["page_id"]: r for r in workspace.read_outputs(run).to_pylist()}
        yield model, {pid: PageOutput.from_row(rows.get(pid)) for pid in pages}


def page_groups(pages: dict[str, Row], slice_columns: list[str]) -> Iterator[tuple[Row, list[str]]]:
    yield {}, list(pages)
    for col in slice_columns:
        groups: dict[str | None, list[str]] = defaultdict(list)
        for pid, page in pages.items():
            groups[page[col]].append(pid)
        for value, ids in groups.items():
            yield {"slice_column": col, "slice_value": value}, ids


def sample_size(pages: dict[str, Row], ids: Iterable[str]) -> Row:
    docs = Counter(pages[pid]["document_id"] for pid in ids)
    return {"n_pages": docs.total(), "n_documents": len(docs)}


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def output_health(
    pages: dict[str, Row], ids: list[str], outputs: dict[str, PageOutput], min_coverage: float
) -> Row:
    sample = [outputs[pid] for pid in ids]
    n = len(sample)
    coverage = sum(o.status in {"ok", "empty"} for o in sample) / n
    status = "ranked" if coverage >= min_coverage else "below_min_coverage"
    blanks = [outputs[pid] for pid in ids if pages[pid].get("is_blank")]
    return {
        **sample_size(pages, ids),
        "coverage": coverage,
        "status": status if coverage else "failed",
        "error_rate": sum(o.failed for o in sample) / n,
        "loop_rate": sum(o.loop for o in sample) / n,
        "truncation_rate": sum(o.status == "truncated" for o in sample) / n,
        "blank_hallucination_rate": ratio(
            sum(not o.failed and len(" ".join(o.raw_text.split())) > 20 for o in blanks),
            len(blanks),
        ),
    }


def bootstrap_ratio(
    observations: Iterable[tuple[str, int, int]], n_bootstrap: int, seed: int
) -> tuple[float | None, float | None]:
    """Pool numerator and denominator per document, not per-document rates."""
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for doc, num, den in observations:
        totals[doc][0] += num
        totals[doc][1] += den
    if not n_bootstrap or not any(den for _, den in totals.values()):
        return None, None
    if len(totals) == 1:
        rate = ratio(*next(iter(totals.values())))
        return rate, rate
    values = np.asarray([totals[doc] for doc in sorted(totals)], dtype=np.int64)
    rng = np.random.default_rng(seed)
    n = len(values)
    rates = []
    # Bound temporary storage even for large multi-document workspaces.
    batch = max(1, 100_000 // n)
    for start in range(0, n_bootstrap, batch):
        draws = rng.integers(n, size=(min(batch, n_bootstrap - start), n))
        nums, dens = values[draws].sum(axis=1).T
        rates.extend(nums[dens > 0] / dens[dens > 0])
    if not rates:
        return None, None
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(low), float(high)


def _long_s_f_count(gt: list[str], ocr: list[str]) -> int:
    """Count affected words, not substitutions, allowing token insertions/deletions."""
    if not any("f" in word for word in ocr):
        return 0
    # Match exact tokens first so insertions like ("see" vs "fee see" / "see fee")
    # never consume an exact match as a false s->f substitution.
    exact_blocks = Levenshtein.editops(gt, ocr).as_matching_blocks()
    count = 0
    gt_pos = 0
    ocr_pos = 0
    for block in exact_blocks:
        gt_gap = gt[gt_pos : block.a]
        ocr_gap = ocr[ocr_pos : block.b]
        if gt_gap and ocr_gap:
            folded = Levenshtein.editops(
                [word.translate(_LONG_S_KEY) for word in gt_gap],
                [word.translate(_LONG_S_KEY) for word in ocr_gap],
            )
            for match in folded.as_matching_blocks():
                for offset in range(match.size):
                    source, target = gt_gap[match.a + offset], ocr_gap[match.b + offset]
                    if source != target and all(
                        a == b or (a in "sſ" and b == "f")
                        for a, b in zip(source, target, strict=True)
                    ):
                        count += 1
        gt_pos = block.a + block.size
        ocr_pos = block.b + block.size
    return count


def _page_metrics(gt: str, ocr: str) -> dict[str, int]:
    reference, observed = Counter(gt.split()), Counter(ocr.split())
    words, tokens = _WORD.findall(gt), _WORD.findall(ocr)
    digits = Counter(_DIGITS.findall(gt))
    return {
        "edits": Levenshtein.distance(gt, ocr),
        "chars": len(gt),
        "word_errors": (reference - observed).total() + (observed - reference).total(),
        "words": reference.total(),
        "recalled": (Counter(words) & Counter(tokens)).total(),
        "content": len(words),
        "digits_recalled": (digits & Counter(_DIGITS.findall(ocr))).total(),
        "digits": digits.total(),
        "long_s_f_count": _long_s_f_count(words, tokens),
    }


def _gt_summary(
    pages: dict[str, Row],
    ids: list[str],
    metrics: dict[str, dict[str, int]],
    n_bootstrap: int,
    seed: int,
) -> Row:
    totals: Counter[str] = Counter()
    page_rates = []
    for pid in ids:
        m = metrics[pid]
        totals.update(m)
        if m["chars"]:
            page_rates.append(m["edits"] / m["chars"])
    summary: Row = {
        "med_cer": statistics.median(page_rates) if page_rates else None,
        "content_recall": ratio(totals["recalled"], totals["content"]),
        "digit_recall": ratio(totals["digits_recalled"], totals["digits"]),
        "long_s_f_count": totals["long_s_f_count"],
    }
    for name, num, den in (("cer_all", "edits", "chars"), ("bwer", "word_errors", "words")):
        summary[name] = ratio(totals[num], totals[den])
        observations = ((pages[p]["document_id"], metrics[p][num], metrics[p][den]) for p in ids)
        summary[name + "_ci_low"], summary[name + "_ci_high"] = bootstrap_ratio(
            observations, n_bootstrap, seed
        )
    return summary


def score_workspace(
    workspace: Workspace,
    *,
    split: str | None = None,
    runs: Sequence[str] | None = None,
    normalize: NormalizeMode = "reading",
    min_coverage: float = DEFAULT_FAILURE_POLICY.min_coverage,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Row:
    pages = select_pages(workspace, split, "score")
    split = next(iter(pages.values()))["split"]
    try:
        layer = workspace.read_gt()
    except WorkspaceNotFoundError:
        # A snapshot can reference a GT layer that has since gone missing.
        layer = None
    gt = {row["page_id"]: row for row in layer.to_pylist()} if layer is not None else {}
    pages = {pid: page for pid, page in pages.items() if pid in gt}
    if not pages:
        raise WorkspaceError(
            f"No gt/gt.parquet rows for split {split!r}.",
            hint="Select a split with ground truth or initialize a workspace with --gt.",
            remediation_command=f"ocr-bench inspect {shlex.quote(workspace.store.location)} --json",
        )
    references = {pid: normalize_gt_text(gt[pid]["gt_text"], normalize) for pid in pages}
    settings: Row = {
        **sample_size(pages, pages),
        "normalize": normalize,
        "normalize_version": GT_NORMALIZE_VERSION,
        "min_coverage": min_coverage,
        "bootstrap_unit": "document",
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }
    for field in ("gt_scope", "gt_version"):
        values = sorted({gt[pid][field] for pid in pages})
        settings[field] = values[0] if len(values) == 1 else values
    overall, slices = [], []
    for model, outputs in iter_runs(workspace, pages, runs):
        metrics = {
            pid: _page_metrics(
                references[pid],
                "" if out.failed or out.loop else normalize_gt_text(out.raw_text, normalize),
            )
            for pid, out in outputs.items()
        }
        for group, ids in page_groups(pages, workspace.slice_columns):
            row = {
                **model,
                **group,
                **output_health(pages, ids, outputs, min_coverage),
                **_gt_summary(pages, ids, metrics, n_bootstrap, seed),
            }
            (slices if group else overall).append(row)
    return {"split": split, "settings": settings, "overall": overall, "slices": slices}


def audit_workspace(
    workspace: Workspace,
    *,
    split: str | None = None,
    runs: Sequence[str] | None = None,
    min_coverage: float = DEFAULT_FAILURE_POLICY.min_coverage,
    screen: bool = False,
    max_ocr_text_len: int = MAX_OCR_TEXT_LENGTH,
    normalize: bool = True,
) -> Row:
    """Audit aligned outputs without reading images, ground truth or authored rules."""
    pages = select_pages(workspace, split, "audit")
    overall, warnings = [], []
    texts: dict[str, list] = {}
    names = {}
    for model, outputs in iter_runs(workspace, pages, runs):
        overall.append(
            {
                **model,
                **output_health(pages, list(pages), outputs, min_coverage),
                "status_counts": dict(Counter(o.status for o in outputs.values())),
            }
        )
        if screen:
            run = model["output_run_id"]
            names[run] = model["model_name"]
            texts[run] = ["[OCR ERROR]" if out.failed else out.raw_text for out in outputs.values()]
    report = None
    if screen:
        if len(texts) < MIN_MODELS:
            warnings.append(
                f"Peer screening needs at least {MIN_MODELS} runs; loop rates still reported."
            )
        else:
            page_ids = list(pages)
            report = screen_outputs(texts, names, max_ocr_text_len, normalize).to_dict()
            for model_entry in report["models"]:
                for check_name in ("loop", "long", "text_on_blank", "empty_on_text"):
                    section = model_entry[check_name]
                    section["page_ids"] = [page_ids[idx] for idx in section["rows"]]
                for item in model_entry["flagged"]:
                    item["page_id"] = page_ids[item["row"]]
    return {
        "split": next(iter(pages.values()))["split"],
        "settings": {**sample_size(pages, pages), "min_coverage": min_coverage},
        "overall": overall,
        "screen": report,
        "warnings": warnings,
    }
