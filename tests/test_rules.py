"""Whole-sample failure parity and private rules-based evaluation."""

import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ocr_bench import cli
from ocr_bench.agent_io import SCHEMAS, SchemaValidationError, WorkspaceError
from ocr_bench.rules import (
    RULES_NORMALIZE_VERSION,
    AuthoredRule,
    check_page,
    evaluate_rules,
    normalize_for_rule,
)
from ocr_bench.score import PageOutput
from ocr_bench.workspace import Workspace, open_store


def rule(kind, *, pid="*", category="text", **params):
    return dict(
        SCHEMAS["rules"]["example"],
        rule_id=f"private-{kind}",
        page_id=pid,
        rule_type=kind,
        category=category,
        params_json=json.dumps(params),
    )


RULES = [
    rule("present", pattern="ab"),
    rule("absent", pattern="xyz"),
    rule("order", before="a", after="b", category="reading_order"),
    rule("max_occurrences", pattern="a"),
    rule("blank_expect_empty", category="blank_pages"),
    rule("length_range", min_chars=1, max_chars=10),
]


def make_workspace(path, rules=None, *, n=2):
    pages = [
        dict(
            SCHEMAS["pages"]["example"],
            page_id=str(i),
            image_relpath=f"{i}.png",
            document_id="leaf" if i == 0 else "book",
            genre="title" if i == 0 else "body",
            is_blank=i == 0,
        )
        for i in range(n)
    ]
    return Workspace.create(
        open_store(path),
        pa.Table.from_pylist(pages),
        slice_columns=["genre"],
        rules=pa.Table.from_pylist(rules) if rules else None,
    )


def add(ws, *values):
    outputs = [
        dict(SCHEMAS["outputs"]["example"], page_id=str(i), raw_text=raw, status=status)
        for i, (status, raw) in enumerate(values)
    ]
    ws.add_output("run", pa.Table.from_pylist(outputs), model_name="model")


def checks(text, status):
    row = None if status == "missing" else {"status": status, "raw_text": text}
    return check_page(
        {"page_id": "p1", "is_blank": True},
        PageOutput.from_row(row),
        [AuthoredRule.from_row(r) for r in RULES],
        include_hygiene=True,
        warnings=[],
        run="run",
    )


@given(st.text(), st.sampled_from(["error", "timeout", "missing"]))
def test_failed_output_always_fails_rule(text, failure):
    results = checks(text, failure)
    assert len(results) == 10 and not any(check.passed for check in results)


@given(
    st.text() | st.sampled_from(["ab", "xyz", "", "AB", "a" * 250]),
    st.sampled_from(["error", "timeout", "missing"]),
)
def test_rule_failure_monotone(text, failure):
    before = checks(text, "ok")
    after = checks(text, failure)
    assert sum(c.passed for c in after) <= sum(c.passed for c in before)
    for old, new in zip(before, after, strict=True):
        assert old.rule_type == new.rule_type and old.passed >= new.passed


@pytest.mark.parametrize(
    "status,raw", [("error", ""), ("timeout", ""), ("ok", "[OCR ERROR]"), ("empty", "[OCR FAILED]")]
)
def test_negative_assertions_fail_on_missing_and_failed_pages(tmp_path, status, raw):
    ws = make_workspace(tmp_path, RULES)
    add(ws, (status, raw))
    data = evaluate_rules(ws)
    row = data["overall"][0]
    assert row["n_checks"] == 19 and row["n_passed"] == 0
    assert row["pass_rate_by_rule_type"]["absent"] == 0
    assert row["pass_rate_by_rule_type"]["blank_expect_empty"] == 0
    assert row["pass_rate_by_category"]["blank_pages"] == 0
    assert row["coverage"] == 0 and row["status"] == "failed"
    assert all(s["pass_rate_ci_high"] == 0 for s in data["slices"])


def test_normalize_for_rule():
    assert RULES_NORMALIZE_VERSION == "v1"
    assert normalize_for_rule(" \tE\u0301\r\n  ſAß  ") == "é ſass"
    assert normalize_for_rule("ſAß", case_sensitive=True, fold_long_s=True) == "sAß"
    assert normalize_for_rule("  Ab\n", normalize=False) == "  ab\n"
    assert normalize_for_rule("  Ab\n", normalize=False, case_sensitive=True) == "  Ab\n"


@pytest.mark.parametrize(
    "kind,params,raw,expected",
    [
        ("present", {"pattern": "A.B"}, "axb", False),
        ("present", {"pattern": "A.B", "regex": True}, "axb", True),
        ("present", {"pattern": r"\D+Z", "regex": True}, "abz", True),
        ("present", {"pattern": "abc", "case_sensitive": True}, "ABC", False),
        ("present", {"pattern": "word s", "fold_long_s": True}, "word    ſ", True),
        ("present", {"pattern": "a b", "normalize": False}, "a\nb", False),
        ("absent", {"pattern": "secret"}, "SECRET", False),
        ("absent", {"pattern": r"\d{3}", "regex": True}, "12", True),
        ("order", {"before": "a", "after": "b"}, "b a b", False),
        ("order", {"before": "a", "after": "ab"}, "ab", False),
        ("order", {"before": "a", "after": "b"}, "a", False),
        ("order", {"before": r"a\d", "after": "b", "regex": True}, "a1 b", True),
        ("max_occurrences", {"pattern": "aa"}, "aaa", True),
        ("max_occurrences", {"pattern": "aa"}, "aaaa", False),
        ("max_occurrences", {"pattern": r"\d", "regex": True, "max_count": 0}, "1", False),
        ("blank_expect_empty", {}, "\t \n", True),
        ("blank_expect_empty", {"max_chars": 2}, "  abc ", False),
        ("length_range", {"min_chars": 2, "max_chars": 3}, " x    y ", True),
        ("length_range", {"min_chars": 2, "max_chars": 3}, "x", False),
    ],
)
def test_authored_rule_matches(kind, params, raw, expected):
    authored = AuthoredRule.from_row(rule(kind, **params))
    assert authored.matches(raw, [], "run") is expected


@pytest.mark.parametrize("raw", ["---\nother: k\nprimary_language: en", "one >>UNUSED_13 two"])
def test_hygiene_only_no_artifact_leak(tmp_path, raw):
    ws = make_workspace(tmp_path)
    add(ws, ("empty", ""), ("ok", raw))
    report = evaluate_rules(ws)
    row = report["overall"][0]
    assert row["n_checks"] == 7 and row["pass_rate"] == 6 / 7
    assert row["pass_rate_by_rule_type"]["hygiene_no_artifact_leak"] == 0.5
    assert row["pass_rate_by_rule_type"]["hygiene_blank_pages_empty"] == 1
    with pytest.raises(WorkspaceError, match="No rules"):
        evaluate_rules(ws, include_hygiene=False)


def test_hygiene_loop_and_blank_are_not_confirmed_failure(tmp_path):
    ws = make_workspace(tmp_path)
    add(ws, ("ok", "a" * 200), ("truncated", "word"))
    row = evaluate_rules(ws)["overall"][0]
    assert row["coverage"] == 0.5 and row["status"] == "below_min_coverage"
    assert row["pass_rate_by_rule_type"] == {
        "hygiene_no_error_status": 1,
        "hygiene_no_loop": 0.5,
        "hygiene_blank_pages_empty": 0,
        "hygiene_no_artifact_leak": 1,
    }
    assert row["pass_rate_by_category"] == {"hygiene": 5 / 6, "blank_pages": 0}


def test_evaluate_rules_clustered_intervals_and_slices(tmp_path):
    ws = make_workspace(tmp_path, [rule("present", pattern="secret")], n=10)
    add(ws, ("ok", "missed"), *[("ok", "secret")] * 9)
    data = evaluate_rules(ws, include_hygiene=False)
    assert "secret" not in str(data) and "private-present" not in str(data)
    assert data["settings"]["bootstrap_unit"] == "document" and data["settings"]["rule_count"] == 1
    row = data["overall"][0]
    assert row["pass_rate"] == 0.9 and row["n_documents"] == 2
    assert (row["pass_rate_ci_low"], row["pass_rate_ci_high"]) == (0, 1)
    assert [s["pass_rate"] for s in data["slices"]] == [0, 1]
    assert data == evaluate_rules(ws, include_hygiene=False)


def test_external_rules_override_validate_and_warn(tmp_path, monkeypatch, capsys):
    ws = make_workspace(tmp_path / "ws", RULES)
    add(ws, ("ok", "zero"), ("ok", "first second first"))
    path = tmp_path / "rules.jsonl"
    external = rule("order", pid="1", before="first", after="second")
    path.write_text(json.dumps(external))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ocr-bench",
            "rules",
            str(tmp_path / "ws"),
            "--rules-file",
            str(path),
            "--no-hygiene",
            "--n-bootstrap",
            "0",
            "--json",
        ],
    )
    cli.main()
    report = json.loads(capsys.readouterr().out)
    row = report["data"]["overall"][0]
    assert row["n_checks"] == row["n_passed"] == 1 and row["pass_rate_ci_low"] is None
    assert report["data"]["slices"][0]["status"] == "not_applicable"
    assert report["data"]["slices"][0]["pass_rate"] is None
    assert report["data"]["slices"][0]["coverage"] is None
    assert "multiple order matches" in report["warnings"][0]

    assert "private-order" not in str(report) and "second" not in str(report)
    parquet = tmp_path / "rules.parquet"
    pq.write_table(pa.Table.from_pylist([external]).drop_columns(["severity"]), parquet)
    assert evaluate_rules(ws, rules_file=parquet)["settings"]["rule_count"] == 1
    for invalid in (
        external | {"page_id": "nope"},
        rule("present", pattern="a" * 501),
        rule("present", pattern="a", fold_long_s=1),
        rule("absent", pattern="[", regex=True),
    ):
        path.write_text(json.dumps(invalid))
        with pytest.raises(SchemaValidationError):
            evaluate_rules(ws, rules_file=path)
    path.write_text("\n".join([json.dumps(external)] * 2))
    with pytest.raises(SchemaValidationError, match="Duplicate rule_id"):
        evaluate_rules(ws, rules_file=path)


@pytest.mark.parametrize(
    "pattern",
    [
        r"(a+)+$",
        r"(a|aa)+$",
        r"(?:.*.*)+",
        r"(?=(a+)+$)",
        r"(?>a+)+",
        r"(?:a(?=b))+",
        r"(a)\1",
        r"(?P<name>a)(?P=name)",
        r".*.*",
        r".*a.*a.*b",
        r"(?:a|aa){100}",
        r"(?:){100000000}",
        r".+.+",
        r"(\w*)\w+",
        r"a?" * 30 + "a" * 30,
        r"^(?:ab)*ab(?:ab)*ab(?:ab)*z",
    ],
)
def test_unsafe_regex_rejected_at_ingestion_and_compilation(tmp_path, pattern):
    row = rule("order", before="start", after=pattern, regex=True)
    with pytest.raises(SchemaValidationError, match="regex.*after") as exc:
        make_workspace(tmp_path, [row])
    assert exc.value.hint and "literal" in exc.value.hint
    with pytest.raises(SchemaValidationError, match="regex.*after") as exc:
        AuthoredRule.from_row(row)
    assert exc.value.hint


@pytest.mark.parametrize(
    "pattern,raw",
    [
        (r"\w+\s+\w+", "École Française"),
        (r"Chapter\s+\d+", "chapter 15"),
        (r"a+b+", "aaabb"),
        (r"\bſun\b", "The ſun rises"),
        (r"\w+", "ſun"),
    ],
)
def test_disjoint_regex_repeats_allowed(tmp_path, pattern, raw):
    ws = make_workspace(tmp_path, [rule("present", pattern=pattern, regex=True)], n=1)
    add(ws, ("ok", raw))
    assert evaluate_rules(ws, include_hygiene=False)["overall"][0]["pass_rate"] == 1


def test_regex_input_limit_does_not_pass_negative_rule_on_truncated_text():
    authored = AuthoredRule.from_row(rule("absent", pattern="end", regex=True))
    with pytest.raises(SchemaValidationError, match="regex input") as exc:
        authored.matches("x" * 200_000 + "end", [], "run")
    assert exc.value.hint


@pytest.mark.parametrize(
    "pattern,raw,fold,expected",
    [
        ("s", "ſ", False, False),
        ("[A-Z]", "ſ", False, False),
        ("ſ", "S", False, False),
        (r"\u017f", "s", False, False),
        ("ſ", "ſ", False, True),
        ("ſ", "\ue000", False, False),
        ("\ue000", "ſ", False, False),
        ("ÉÜАſ", "éüаſ", False, True),
        ("s", "ſ", True, True),
    ],
)
def test_regex_long_s_folding_is_opt_in(pattern, raw, fold, expected):
    authored = AuthoredRule.from_row(rule("present", pattern=pattern, regex=True, fold_long_s=fold))
    assert authored.matches(raw, [], "run") is expected


@pytest.mark.parametrize(
    "raw,leaked",
    [
        ("\ufeff   --- \r\n  primary_language: en", True),
        (" \n\ufeff\t---\nprimary_language: en", True),
        ("---\n" + "other: value\n" * 38 + "primary_language: en", True),
        ("---\n" + "other: value\n" * 39 + "primary_language: en", False),
        ("--- title\nprimary_language: en", False),
        ("---\na note about primary_language: en", False),
        ("---" + " \n" * 50_000, False),
    ],
)
def test_hygiene_frontmatter_requires_header_and_early_key_line(raw, leaked):
    artifact = next(c for c in checks(raw, "ok") if c.rule_type == "hygiene_no_artifact_leak")
    assert artifact.passed is not leaked


def test_literal_star_page_applies_each_wildcard_rule_once(tmp_path):
    page = dict(SCHEMAS["pages"]["example"], page_id="*")
    ws = Workspace.create(
        open_store(tmp_path), pa.Table.from_pylist([page]), rules=pa.Table.from_pylist(RULES[:2])
    )
    ws.add_output(
        "run",
        pa.Table.from_pylist([{"page_id": "*", "status": "ok", "raw_text": "ab"}]),
        model_name="model",
    )
    row = evaluate_rules(ws, include_hygiene=False)["overall"][0]
    assert row["n_checks"] == row["n_passed"] == 2


def test_rules_seeded_document_interval_ignores_parquet_page_order(tmp_path):
    ws = make_workspace(tmp_path, [rule("present", pattern="yes")], n=3)
    add(ws, ("ok", "yes"), ("ok", "no"), ("ok", "no"))
    before = evaluate_rules(ws, include_hygiene=False, n_bootstrap=5)["overall"]
    pq.write_table(ws.read_pages().take([2, 1, 0]), tmp_path / "pages/metadata.parquet")
    assert evaluate_rules(ws, include_hygiene=False, n_bootstrap=5)["overall"] == before


def test_rules_only_coverage_uses_applicable_pages_and_marks_empty_slices(tmp_path):
    ws = make_workspace(tmp_path, [rule("present", pid="1", pattern="needle")], n=10)
    outputs = [("error", "")] * 10
    outputs[1] = ("ok", "contains needle")
    add(ws, *outputs)
    data = evaluate_rules(ws, include_hygiene=False, n_bootstrap=0)
    overall = data["overall"][0]
    assert overall["n_pages"] == 1 and overall["n_documents"] == 1
    assert overall["coverage"] == 1.0 and overall["status"] == "ranked"
    assert overall["pass_rate"] == 1.0
    assert data["settings"]["n_pages"] == 1 and data["settings"]["n_documents"] == 1
    by_slice = {row["slice_value"]: row for row in data["slices"]}
    assert by_slice["body"]["status"] == "ranked" and by_slice["body"]["coverage"] == 1.0
    assert by_slice["title"]["status"] == "not_applicable"
    assert by_slice["title"]["n_pages"] == 0 and by_slice["title"]["coverage"] is None
    assert by_slice["title"]["pass_rate"] is None
    # Sharing a rules board with a not_applicable slice passes schema + privacy verification.
    from ocr_bench.workspace_share import plan_workspace_share

    plan = plan_workspace_share(
        ws,
        board_repo="me/board",
        alias="rules-only",
        lanes=["rules"],
        include_hygiene=False,
        n_bootstrap=0,
    )
    assert "rules_slices.jsonl" in plan.files
