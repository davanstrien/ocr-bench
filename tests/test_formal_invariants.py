"""Hypothesis parity checks for named theorems in formal/lean/OcrBench.

Lean proves properties of a model. These tests exercise the production Python
operations at the corresponding boundaries, not Lean or a second implementation.
"""

import json
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ocr_bench.agent_io import (
    SCHEMAS,
    DocumentSplitOverlapError,
    PrivacyError,
    SchemaValidationError,
    ShardConflictError,
)
from ocr_bench.elo import (
    ComparisonResult,
    _build_win_matrix,
    _page_win_matrix,
    build_failure_policy_comparisons,
    partition_separated_models,
    rankable_together,
)
from ocr_bench.rules import AuthoredRule, check_page
from ocr_bench.score import PageOutput, output_health
from ocr_bench.workspace import _union_votes, _validate_table, canonicalize_vote_row
from ocr_bench.workspace_share import _project, verify_workspace_share_privacy
from tests.test_score import add, make_workspace
from tests.test_workspace import EPOCH, PAGE, RULE, VOTE, table
from tests.test_workspace_share import _hybrid, _plan

WINNER = st.sampled_from(("A", "B", "tie"))
ORDER = st.sampled_from(("A", "B", ""))
FAILURE = st.sampled_from(("missing", "timeout", "error", "sentinel"))
FLIP = {"A": "B", "B": "A", "tie": "tie", "": ""}


# OcrBench.Workspace
@settings(deadline=None)
@given(st.lists(st.tuples(st.integers(0, 5), st.sampled_from(("dev", "test"))), min_size=1))
def test_docDisjoint_implies_no_shared_doc(assignments):
    pages = table(
        *[
            dict(PAGE, page_id=str(i), document_id=str(doc), split=split, image_relpath=f"{i}.png")
            for i, (doc, split) in enumerate(assignments)
        ]
    )
    dev = {doc for doc, split in assignments if split == "dev"}
    test = {doc for doc, split in assignments if split == "test"}
    if dev & test:
        with pytest.raises(DocumentSplitOverlapError):
            _validate_table("pages", pages)
    else:
        assert len(_validate_table("pages", pages)) == len(assignments)


@given(WINNER, ORDER, st.booleans(), st.booleans(), st.permutations(("a", "b", "c")))
def test_canonicalize_swap_invariant(winner, order, cut_a, cut_b, runs):
    a, b = runs[:2]
    row = dict(
        VOTE,
        output_run_a=a,
        output_run_b=b,
        winner=winner,
        shown_first=order,
        truncated_a=cut_a,
        truncated_b=cut_b,
    )
    swapped = dict(
        row,
        output_run_a=b,
        output_run_b=a,
        winner=FLIP[winner],
        shown_first=FLIP[order],
        truncated_a=cut_b,
        truncated_b=cut_a,
    )
    assert canonicalize_vote_row(row) == canonicalize_vote_row(swapped)


SHARD = st.dictionaries(st.integers(0, 7), WINNER).map(
    lambda votes: [dict(VOTE, page_id=str(k), winner=v) for k, v in votes.items()]
)


def _merge(left, right):
    if left is None or right is None:
        return None  # Except.bind propagates a conflict through either grouping.
    try:
        return _union_votes(left + right).to_pylist()
    except ShardConflictError:
        return None


@settings(deadline=None)
@given(SHARD, SHARD, SHARD)
def test_mergeShards_idempotent_comm_assoc(a, b, c):
    """mergeShards_idempotent, mergeShards_comm and mergeShards_assoc."""
    assert _merge(a, a) == sorted(a, key=lambda row: row["page_id"])
    assert _merge(a, b) == _merge(b, a)
    assert _merge(_merge(a, b), c) == _merge(a, _merge(b, c))


@given(WINNER, ORDER, st.booleans())
def test_mergeShards_detects_conflict(winner, order, change_auto):
    row = dict(VOTE, winner=winner, shown_first=order)
    other = (
        dict(row, is_auto_tie=True)
        if change_auto
        else dict(row, winner="B" if winner == "A" else "A")
    )
    with pytest.raises(ShardConflictError):
        _union_votes([row, other])


@settings(max_examples=12, deadline=None)
@given(st.text(max_size=30), st.booleans())
def test_output_digest_pinning_rejects_mutation(text, refresh_manifest):
    with TemporaryDirectory() as root:
        ws = make_workspace(root, [None])
        add(ws, text, run="a")
        add(ws, text + "!", run="b")
        ws.write_epoch("e1", "judge", EPOCH)
        # Even an internally consistent replacement cannot change the epoch pin.
        store = ws.store
        store.write_bytes(
            "outputs/a/outputs.parquet", store.read_bytes("outputs/b/outputs.parquet")
        )
        if refresh_manifest:
            manifest = dict(ws.read_output_manifest("b"), output_run_id="a")
            store.write_bytes("outputs/a/manifest.json", json.dumps(manifest).encode())
        with pytest.raises(SchemaValidationError, match="output_digests|content_sha256"):
            ws.load_epoch_votes("e1", "judge")


# OcrBench.Scoring
VOTES = st.lists(WINNER, max_size=10)


def _points(first_a, first_b, unrecorded=()):
    rows = [
        ComparisonResult(0, "a", "b", winner, shown_first=order)
        for order, votes in (("A", first_a), ("B", first_b), ("", unrecorded))
        for winner in votes
    ]
    weights, _ = _page_win_matrix(rows)
    return weights["a", "b"], weights["b", "a"]


@given(VOTES, VOTES)
def test_pair_weight_conservation(first_a, first_b):
    orders = [votes for votes in (first_a, first_b) if votes]
    if not orders:
        assert _points(first_a, first_b) == (0, 0)
        return
    # Lean's orderAvg uses integer half-points and averages *orders*, not jury size.
    means = [Fraction(2 * vs.count("A") + vs.count("tie"), 2 * len(vs)) for vs in orders]
    expected = sum(means) / len(means)
    points = _points(first_a, first_b)
    assert points == pytest.approx((float(expected), float(1 - expected)))
    assert sum(points) == 1


@given(st.integers(1, 10), st.integers(1, 10))
def test_hard_flip_is_exact_tie(a, b):
    assert _points(["A"] * a, ["B"] * b) == (0.5, 0.5)


@given(st.integers(1, 10), st.integers(1, 10))
def test_soft_flip_is_three_quarters(a, b):
    assert _points(["A"] * a, ["tie"] * b) == (0.75, 0.25)


@given(VOTES, VOTES)
def test_swap_symmetry(a, b):
    swapped = _points([FLIP[v] for v in b], [FLIP[v] for v in a])
    assert swapped == pytest.approx(_points(a, b)[::-1])


@given(VOTES, VOTES, st.lists(WINNER, min_size=1, max_size=10))
def test_pair_weight_conservation_with_unrecorded(a, b, unrecorded):
    points = _points(a, b, unrecorded)
    assert sum(points) == 1
    assert points == (_points(a, b) if a or b else _points(unrecorded, []))


@given(FAILURE, FAILURE)
def test_double_failure_zero_weight(a, b):
    rows = build_failure_policy_comparisons({0: {"a": a, "b": b}})
    assert not _page_win_matrix(rows)[0]


@given(VOTES, WINNER, VOTES, FAILURE)
def test_failing_never_improves_win_points(before, winner, after, failure):
    rows = [ComparisonResult(i, "a", "b", w) for i, w in enumerate(before + [winner] + after)]
    original = _build_win_matrix(rows)[0]["a", "b"]
    i = len(before)
    rows[i : i + 1] = build_failure_policy_comparisons({i: {"a": failure, "b": "ok"}})
    changed = _build_win_matrix(rows)[0]["a", "b"]
    assert original - changed == {"A": 1, "tie": 0.5, "B": 0}[winner]
    assert _build_win_matrix(rows)[0]["b", "a"] == len(before) + len(after) + 1 - changed


@given(
    st.lists(st.booleans(), max_size=30), FAILURE, st.floats(0, 1), st.sampled_from(("ok", "empty"))
)
def test_coverage_monotone_in_failures(others, failure, threshold, status):
    outputs = {
        str(i): PageOutput("ok" if ok else "missing", "", False) for i, ok in enumerate(others)
    }
    outputs["target"] = PageOutput(status, "", False)
    pages = dict.fromkeys(outputs, PAGE)
    old = output_health(pages, list(pages), outputs, threshold)
    outputs["target"] = PageOutput(failure, "", False)
    new = output_health(pages, list(pages), outputs, threshold)
    assert new["coverage"] == sum(others) / len(pages) < old["coverage"]
    if old["status"] != "ranked":
        assert new["status"] != "ranked"


def _checks(text, status):
    rules = [
        AuthoredRule.from_row(dict(RULE, rule_type=kind, params_json=json.dumps(params)))
        for kind, params in [
            ("absent", {"pattern": "x"}),
            ("present", {"pattern": "x"}),
            ("blank_expect_empty", {}),
        ]
    ]
    return check_page(
        PAGE, PageOutput(status, text, False), rules, include_hygiene=False, warnings=[], run="a"
    )


@given(st.text(max_size=40), FAILURE)
def test_failed_output_always_fails_rule(text, failure):
    checks = _checks(text, failure)
    assert len(checks) == 3 and not any(c.passed for c in checks)


@given(st.lists(st.sampled_from(("x", "y", "")), min_size=1, max_size=10), st.data(), FAILURE)
def test_rule_failure_monotone(texts, data, failure):
    i = data.draw(st.integers(0, len(texts) - 1))
    checks = [_checks(text, "ok") for text in texts]
    before = sum(c.passed for page in checks for c in page)
    lost = sum(c.passed for c in checks[i])
    checks[i] = _checks(texts[i], failure)
    assert sum(c.passed for page in checks for c in page) == before - lost < before


MODELS = list("abcde")


@given(st.lists(st.tuples(st.sampled_from(list(combinations(MODELS, 2))), WINNER), max_size=25))
def test_separated_filter_preserves_remaining_weights(matches):
    rows = [ComparisonResult(i, a, b, w) for i, ((a, b), w) in enumerate(matches)]
    kept = partition_separated_models(MODELS, rows).rankable_models
    selected = [r for r in rows if r.model_a in kept and r.model_b in kept]
    original, _ = _build_win_matrix(rows)
    restricted, _ = _build_win_matrix(selected)
    assert all(original[pair] == restricted[pair] for pair in product(kept, repeat=2))
    # Compute reachability via *all* vertices before testing the induced subgraph.
    paths = {pair for pair, weight in original.items() if weight > 0}
    for via in MODELS:
        paths.update(
            (a, b) for a, b in product(MODELS, repeat=2) if (a, via) in paths and (via, b) in paths
        )
    rankable = len(kept) > 1 and all(a == b or (a, b) in paths for a, b in product(kept, repeat=2))
    assert rankable_together(kept, selected) == rankable


# OcrBench.Privacy
@settings(max_examples=10, deadline=None)
@given(st.text(alphabet='abčé字"\\', min_size=28, max_size=28), st.sampled_from(("ocr", "reason")))
def test_verified_publish_no_leak(payload, source):
    secret = "四abc" + payload  # 32 characters with at least four distinct alphanumerics
    with TemporaryDirectory() as root:
        ws = _hybrid(Path(root), **{source: "prefix" + secret + "suffix"})
        plan = _plan(ws, lanes=["rules"])
        verify_workspace_share_privacy(plan)
        assert all(secret.encode() not in blob for blob in plan.files.values())
        with pytest.raises(PrivacyError, match="fragment"):
            _plan(ws, lanes=["rules"], alias="copied-" + secret)


@settings(max_examples=10, deadline=None)
@given(st.text(alphabet="xyz字á", min_size=8, max_size=14))
def test_verified_publish_no_rule_snippet_leak(snippet):
    with TemporaryDirectory() as root:
        ws = _hybrid(Path(root), pattern="private-" + snippet + "-rule")
        plan = _plan(ws, lanes=["gt"])
        assert all(snippet.encode() not in blob for blob in plan.files.values())
        with pytest.raises(PrivacyError, match="rule fragment"):
            _plan(ws, lanes=["gt"], alias="copy-" + snippet)


@given(st.text(), st.text(), st.sampled_from(("raw_text", "reason", "document_id", "params_json")))
def test_allowlist_projection_noninterference(first, second, field):
    for name, schema in SCHEMAS["board"].items():
        if name.endswith(".jsonl"):
            public = schema["example"]
            for secret in (first, second):
                assert _project({**public, field: secret}, schema["fields"]) == public


@settings(max_examples=8, deadline=None)
@given(st.binary(min_size=32, max_size=32), st.integers(1, 10000))
def test_salted_board_meta_hides_manifest(digest, doc):
    # The theorem assumes equal commitments; supply a constant commit function,
    # not an assumption that two actual SHA-256 values should collide.
    with (
        TemporaryDirectory() as root,
        patch("ocr_bench.workspace.compute_salted_commitment", return_value=digest.hex()),
    ):
        boards = []
        for i in (0, 1):
            private = f"private-document-{doc}-{i}"
            ws = make_workspace(Path(root) / str(i), [None], docs=[private])
            add(ws, "text")
            plan = _plan(ws, lanes=["rules"])
            assert plan.board["commitment"] == digest.hex()
            for secret in (ws.snapshot_id, ws._config["commitment_salt"], private):
                assert secret.encode() not in plan.files["board.json"]
            boards.append({**plan.board, "created_at": None})
        assert boards[0] == boards[1]
