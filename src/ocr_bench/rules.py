"""Private authored assertions and corpus-wide deterministic hygiene checks."""

from __future__ import annotations

import json
import re
import shlex
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from typing import NamedTuple

from ocr_bench.agent_io import SchemaValidationError, WorkspaceError
from ocr_bench.elo import DEFAULT_FAILURE_POLICY
from ocr_bench.score import (
    PageOutput,
    bootstrap_ratio,
    iter_runs,
    output_health,
    page_groups,
    ratio,
    sample_size,
    select_pages,
)
from ocr_bench.workspace import Row, Workspace

RULES_NORMALIZE_VERSION = "v1"
_FRONTMATTER = re.compile(r"^---\s*\n.*primary_language:", re.DOTALL)


def normalize_for_rule(
    text: str, *, normalize: bool = True, case_sensitive: bool = False, fold_long_s: bool = False
) -> str:
    if normalize:
        text = " ".join(unicodedata.normalize("NFC", text).split())
    if fold_long_s:
        text = text.replace("ſ", "s")
    if case_sensitive:
        return text
    # Unicode casefold itself maps ſ to s. Keep that historical fold opt-in.
    return "ſ".join(part.casefold() for part in text.split("ſ"))


class RuleCheck(NamedTuple):
    category: str
    rule_type: str
    passed: bool


@dataclass(frozen=True)
class AuthoredRule:
    category: str
    rule_type: str
    params: Row
    patterns: dict[str, re.Pattern[str]]

    @classmethod
    def from_row(cls, row: Row) -> AuthoredRule:
        """Compile once per validated rule, never casefold regex syntax."""
        params = json.loads(row["params_json"])
        kind = row["rule_type"]
        rule = cls(row["category"], kind, params, {})
        if kind in ("blank_expect_empty", "length_range"):
            return rule
        for key in ("before", "after") if kind == "order" else ("pattern",):
            pattern = params[key]
            if params.get("regex"):
                flags = 0 if params.get("case_sensitive") else re.IGNORECASE
                try:
                    rule.patterns[key] = re.compile(pattern, flags)
                except (re.error, OverflowError, RecursionError) as exc:
                    raise SchemaValidationError(
                        f"Invalid {key} regex on rule {row['rule_id']!r}."
                    ) from exc
            else:
                literal = rule._normalize(pattern)
                if not literal:
                    raise SchemaValidationError(
                        f"Empty normalized {key} on rule {row['rule_id']!r}.",
                        hint="Supply a nonempty literal or set normalize to false.",
                        remediation_command="ocr-bench schema rules --json",
                    )
                rule.patterns[key] = re.compile(re.escape(literal))
        return rule

    def _normalize(self, value: str) -> str:
        return normalize_for_rule(
            value,
            normalize=self.params.get("normalize", True),
            case_sensitive=self.params.get("case_sensitive", False)
            or self.params.get("regex", False),
            fold_long_s=self.params.get("fold_long_s", False),
        )

    def matches(self, raw: str, warnings: list[str], context: str) -> bool:
        text = self._normalize(raw)
        if self.rule_type == "blank_expect_empty":
            return len(text) <= self.params.get("max_chars", 0)
        if self.rule_type == "length_range":
            return self.params["min_chars"] <= len(text) <= self.params["max_chars"]
        if self.rule_type == "order":
            before = list(islice(self.patterns["before"].finditer(text), 2))
            after = list(islice(self.patterns["after"].finditer(text), 2))
            if len(before) > 1 or len(after) > 1:
                warnings.append(f"{context}: multiple order matches; using first occurrence.")
            return bool(before and after and before[0].start() < after[0].start())
        pattern = self.patterns["pattern"]
        if self.rule_type == "max_occurrences":
            return sum(1 for _ in pattern.finditer(text)) <= self.params.get("max_count", 1)
        found = pattern.search(text) is not None
        return found if self.rule_type == "present" else not found


def check_page(
    page: Row,
    output: PageOutput,
    rules: Sequence[AuthoredRule],
    *,
    include_hygiene: bool,
    warnings: list[str],
    run: str,
) -> list[RuleCheck]:
    """An unavailable output fails *every* applicable check, even negative assertions."""
    checks = []
    raw, valid = output.raw_text, not output.failed
    if include_hygiene:
        checks.extend(
            [
                RuleCheck("hygiene", "hygiene_no_error_status", valid),
                RuleCheck("hygiene", "hygiene_no_loop", valid and not output.loop),
                RuleCheck(
                    "hygiene",
                    "hygiene_no_artifact_leak",
                    valid and ">>UNUSED_" not in raw and not _FRONTMATTER.search(raw),
                ),
            ]
        )
        if page.get("is_blank"):
            checks.append(
                RuleCheck(
                    "blank_pages",
                    "hygiene_blank_pages_empty",
                    valid and len(normalize_for_rule(raw)) <= 20,
                )
            )
    context = f"output_run_id {run!r}, page_id {page['page_id']!r}"
    for rule in rules:
        passed = valid and rule.matches(raw, warnings, context)
        checks.append(RuleCheck(rule.category, rule.rule_type, passed))
    return checks


def _rule_summary(
    pages: dict[str, Row],
    ids: list[str],
    checks: dict[str, list[RuleCheck]],
    n_bootstrap: int,
    seed: int,
) -> Row:
    categories: dict[str, list[bool]] = defaultdict(list)
    types: dict[str, list[bool]] = defaultdict(list)
    observations = []
    for pid in ids:
        sample = checks[pid]
        for item in sample:
            categories[item.category].append(item.passed)
            types[item.rule_type].append(item.passed)
        observations.append((pages[pid]["document_id"], sum(c.passed for c in sample), len(sample)))
    low, high = bootstrap_ratio(observations, n_bootstrap, seed)
    passed = sum(n for _, n, _ in observations)
    count = sum(n for _, _, n in observations)
    return {
        "n_checks": count,
        "n_passed": passed,
        "pass_rate": ratio(passed, count),
        "pass_rate_ci_low": low,
        "pass_rate_ci_high": high,
        "pass_rate_by_category": {k: sum(v) / len(v) for k, v in categories.items()},
        "pass_rate_by_rule_type": {k: sum(v) / len(v) for k, v in types.items()},
    }


def evaluate_rules(
    workspace: Workspace,
    *,
    split: str | None = None,
    runs: Sequence[str] | None = None,
    rules_file: Path | None = None,
    include_hygiene: bool = True,
    min_coverage: float = DEFAULT_FAILURE_POLICY.min_coverage,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Row:
    pages = select_pages(workspace, split, "rules")
    split = next(iter(pages.values()))["split"]
    layer = workspace.read_rules(rules_file)
    authored: dict[str, list[AuthoredRule]] = defaultdict(list)
    if layer is not None:
        for row in layer.to_pylist():
            if row["page_id"] == "*" or row["page_id"] in pages:
                authored[row["page_id"]].append(AuthoredRule.from_row(row))
    if not authored and not include_hygiene:
        raise WorkspaceError(
            f"No rules apply to split {split!r} with hygiene disabled.",
            hint="Enable built-in hygiene checks or supply --rules-file.",
            remediation_command=f"ocr-bench rules {shlex.quote(workspace.store.location)} "
            f"--split {shlex.quote(split)}",
        )
    warnings: list[str] = []
    overall, slices = [], []
    for model, outputs in iter_runs(workspace, pages, runs):
        checks = {
            pid: check_page(
                page,
                outputs[pid],
                list(chain(authored.get("*", []), authored.get(pid, []))),
                include_hygiene=include_hygiene,
                warnings=warnings,
                run=model["output_run_id"],
            )
            for pid, page in pages.items()
        }
        for group, ids in page_groups(pages, workspace.slice_columns):
            row = {
                **model,
                **group,
                **output_health(pages, ids, outputs, min_coverage),
                **_rule_summary(pages, ids, checks, n_bootstrap, seed),
            }
            (slices if group else overall).append(row)
    settings = {
        **sample_size(pages, pages),
        "normalize_version": RULES_NORMALIZE_VERSION,
        "rule_count": sum(map(len, authored.values())),
        "categories": sorted(overall[0]["pass_rate_by_category"]),
        "include_hygiene": include_hygiene,
        "bootstrap_unit": "document",
        "min_coverage": min_coverage,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }
    return {
        "split": split,
        "settings": settings,
        "overall": overall,
        "slices": slices,
        "warnings": warnings,
    }
