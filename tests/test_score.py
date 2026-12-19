"""Offline GT metrics, workspace audit and command envelopes."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ocr_bench import cli
from ocr_bench.agent_io import SCHEMAS, WorkspaceError
from ocr_bench.score import (
    GT_NORMALIZE_VERSION,
    _long_s_f_count,
    audit_workspace,
    bootstrap_ratio,
    normalize_gt_text,
    score_workspace,
)
from ocr_bench.workspace import Workspace, open_store


def make_workspace(path, references, *, splits=None, docs=None, slices=None):
    pages, gt = [], []
    for i, text in enumerate(references):
        page = dict(
            SCHEMAS["pages"]["example"],
            page_id=str(i),
            image_relpath=f"{i}.png",
            document_id=docs[i] if docs else str(i),
            split=splits[i] if splits else "dev",
            is_blank=text == "",
        )
        if slices:
            page["genre"] = slices[i]
        pages.append(page)
        if text is not None:
            gt.append(dict(SCHEMAS["gt"]["example"], page_id=str(i), gt_text=text))
    return Workspace.create(
        open_store(path),
        pa.Table.from_pylist(pages),
        gt=pa.Table.from_pylist(gt) if gt else None,
        slice_columns=["genre"] if slices else [],
    )


def add(ws, *outputs, run="demo"):
    rows = []
    for i, output in enumerate(outputs):
        if output is None:
            continue
        status, raw = ("ok", output) if isinstance(output, str) else output
        rows.append({"page_id": str(i), "status": status, "raw_text": raw})
    ws.add_output(run, pa.Table.from_pylist(rows[::-1]), model_name=f"model-{run}")


def test_normalize_gt_text():
    assert GT_NORMALIZE_VERSION == "v1"
    raw = " \te\u0301 \t\u00a0ſ\r\n\rﬁﬂﬀﬃﬄ   "
    assert normalize_gt_text(raw, "raw") == raw
    assert normalize_gt_text(raw, "diplomatic") == "é ſ\n\nﬁﬂﬀﬃﬄ"
    assert normalize_gt_text(raw) == "é s\n\nfiflffffiffl"
    with pytest.raises(ValueError):
        normalize_gt_text("abc", "wrong")


def test_score_workspace_pooled_edit_distance_and_token_recall(tmp_path):
    ws = make_workspace(tmp_path, ["cat cat 42 42", "123", "", None])
    add(ws, "cat 42", "123", "x")
    data = score_workspace(ws)
    row = data["overall"][0]
    assert data["split"] == "dev"
    assert data["settings"] == {
        "normalize": "reading",
        "normalize_version": "v1",
        "min_coverage": 0.9,
        "gt_version": "v1",
        "gt_scope": "all-text",
        "n_pages": 3,
        "n_documents": 3,
        "bootstrap_unit": "document",
        "n_bootstrap": 1000,
        "seed": 42,
    }
    assert row["n_pages"] == 3 and row["coverage"] == 1
    assert row["cer_all"] == 8 / 16 and row["med_cer"] == 7 / 26
    assert row["content_recall"] == 3 / 5 and row["digit_recall"] == 2 / 3
    assert row["bwer"] == 3 / 5
    assert data == score_workspace(ws)


def test_score_workspace_uncapped_order_free_word_error_and_long_s(tmp_path):
    ws = make_workspace(tmp_path, ["ſuppoſed supposed", "an egg 123"])
    add(ws, "fuppofed fupposed", "123 egg an")
    add(ws, "supposed supposed", "an egg 123", run="reading")
    data = score_workspace(ws, runs=["demo"], n_bootstrap=0)
    assert len(data["overall"]) == 1
    row = data["overall"][0]
    assert row["long_s_f_count"] == 2 and row["bwer"] == 4 / 5
    assert row["cer_all_ci_high"] is row["bwer_ci_low"] is None
    assert score_workspace(ws, runs=["reading"])["overall"][0]["cer_all"] == 0
    diplomatic = score_workspace(ws, normalize="diplomatic")["overall"]
    assert diplomatic[0]["long_s_f_count"] == 2 and diplomatic[1]["cer_all"] > 0
    add(ws, "not a correct transcription", "none of this is right", run="extra")
    assert score_workspace(ws, runs=["extra"])["overall"][0]["bwer"] == 14 / 5


def test_score_workspace_never_skips_missing_failed_loop_or_truncated(tmp_path):
    ws = make_workspace(tmp_path, ["hello"] * 8, slices=["a"] * 4 + ["b"] * 3 + [None])
    add(
        ws,
        None,
        ("error", "hello"),
        ("timeout", "hello"),
        "[OCR ERROR]",
        "x" * 200,
        ("empty", ""),
        ("truncated", "hel"),
        "hello",
    )
    data = score_workspace(ws)
    row = data["overall"][0]
    assert row["cer_all"] == 32 / 40 and row["med_cer"] == 1
    assert row["coverage"] == 3 / 8 and row["status"] == "below_min_coverage"
    assert row["error_rate"] == 0.5 and row["loop_rate"] == row["truncation_rate"] == 1 / 8
    assert row["content_recall"] == 1 / 8 and row["digit_recall"] is None
    assert score_workspace(ws, min_coverage=3 / 8)["overall"][0]["status"] == "ranked"
    a, b, c = data["slices"]
    assert a["status"] == "failed" and a["cer_all_ci_low"] == a["bwer_ci_high"] == 1
    assert b["status"] == "below_min_coverage" and b["n_documents"] == b["n_pages"] == 3
    assert c["slice_value"] is None and c["status"] == "ranked"


def test_score_workspace_blank_gt_has_null_ratios_not_nan(tmp_path):
    ws = make_workspace(tmp_path, ["", ""])
    add(ws, ("empty", ""), "x" * 21)
    row = score_workspace(ws)["overall"][0]
    assert row["blank_hallucination_rate"] == 0.5
    for key in (
        "cer_all",
        "med_cer",
        "bwer",
        "digit_recall",
        "content_recall",
        "cer_all_ci_low",
        "bwer_ci_high",
    ):
        assert row[key] is None
    json.dumps(row, allow_nan=False)


def test_score_workspace_document_bootstrap_not_naive_or_document_averaged(tmp_path):
    ws = make_workspace(tmp_path, ["abc"] * 10, docs=["book"] * 9 + ["leaf"])
    add(ws, *("abc" for _ in range(9)), "")
    row = score_workspace(ws)["overall"][0]
    assert row["n_documents"] == 2 and row["cer_all"] == row["bwer"] == 0.1
    for key in ("cer_all", "bwer"):
        assert row[key + "_ci_low"] == 0 and row[key + "_ci_high"] == 1
    assert bootstrap_ratio(((str(i), int(i == 9), 1) for i in range(10)), 1000, 42)[1] < 1
    assert bootstrap_ratio([("book", 1, 1), ("book", 0, 3)], 100, 9) == (0.25, 0.25)


def test_score_workspace_missing_gt_and_unknown_run(tmp_path):
    ws = make_workspace(tmp_path / "no_gt", [None])
    with pytest.raises(WorkspaceError, match="gt/gt.parquet") as exc:
        score_workspace(ws)
    assert exc.value.hint and exc.value.exit_code == 1
    ws = make_workspace(tmp_path / "gt", ["yes", None], splits=["one", "two"])
    with pytest.raises(WorkspaceError, match="gt/gt.parquet"):
        score_workspace(ws, split="two")
    with pytest.raises(WorkspaceError, match="No output runs"):
        score_workspace(ws, split="one")
    with pytest.raises(WorkspaceError, match="unknown-run"):
        score_workspace(ws, split="one", runs=["unknown-run"])
    (tmp_path / "gt/gt/gt.parquet").unlink()
    with pytest.raises(WorkspaceError, match="gt/gt.parquet") as exc:
        score_workspace(ws, split="one")
    assert exc.value.exit_code == 1


def test_audit_workspace_never_reads_images_or_private_assertions(tmp_path, monkeypatch):
    ws = make_workspace(tmp_path, ["abc", "def"])
    add(ws, "abc", "def", run="a")
    add(ws, "abc", "x" * 300, run="b")
    add(ws, "[OCR FAILED]", None, run="c")
    read = ws.store.read_bytes

    def guarded(path):
        assert path.startswith(("pages/metadata.parquet", "outputs/"))
        return read(path)

    monkeypatch.setattr(ws.store, "read_bytes", guarded)
    data = audit_workspace(ws, screen=True, max_ocr_text_len=80)
    assert data["overall"][2]["status_counts"] == {"missing": 1, "sentinel": 1}
    assert data["overall"][1]["loop_rate"] == 0.5
    assert data["screen"]["models"][1]["loop"]["rows"] == [1]
    assert data["screen"]["models"][2]["pages"] == 0
    report = audit_workspace(ws, screen=True, max_ocr_text_len=80, runs=["b", "a"])
    assert report["warnings"] and report["screen"] is None
    assert report["overall"][0]["output_run_id"] == "b"


def invoke(*args, code=0):
    cmd = [
        sys.executable,
        "-c",
        "from ocr_bench.cli import main; main()",
        *map(str, args),
        "--json",
    ]
    env = dict(
        os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"), HF_HUB_OFFLINE="1"
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
    assert proc.returncode == code, (proc.stdout, proc.stderr)
    assert "Traceback" not in proc.stderr and "\x1b" not in proc.stdout
    result = json.loads(proc.stdout)
    assert result["ok"] is (code == 0) and result["command"] == args[0]
    return result


@pytest.mark.parametrize("command", ["score", "rules", "audit"])
def test_workspace_evaluation_json_subprocess(tmp_path, command):
    path = tmp_path / "with spaces"
    ws = make_workspace(path, ["abc", "other"], splits=["dev", "train"])
    for name in ["good", "other"]:
        add(ws, "abc", "other", run=name)
    add(ws, "abc", ("timeout", ""), run="bad")
    err = invoke(command, path, code=1)["error"]
    assert err["type"] == "WorkspaceError" and err["details"]["splits"] == ["dev", "train"]
    assert shlex.split(err["remediation_command"]) == [
        "ocr-bench",
        command,
        str(path),
        "--split",
        "dev",
    ]
    result = invoke(command, path, "--split", "train", "--runs", "good", "bad", "other")
    assert result["status"] == "ok" and result["workspace"] == str(path)
    assert result["warnings"] and "bad" in result["warnings"][0]
    assert result["data"]["split"] == "train"
    assert [r["status"] for r in result["data"]["overall"]] == ["ranked", "failed", "ranked"]
    assert str(path) in shlex.split(result["next_steps"][0]["command"])
    assert "--split train" in result["next_steps"][0]["command"]


@pytest.mark.parametrize("command", ["score", "rules", "audit"])
def test_workspace_evaluation_gates_and_usage(tmp_path, monkeypatch, capsys, command):
    ws = make_workspace(tmp_path, ["abc"])
    add(ws, "abc" if command == "audit" else ("timeout", ""))
    for flags, code in [([], 1), (["--invalid-option"], 2)]:
        monkeypatch.setattr(sys, "argv", ["ocr-bench", command, str(tmp_path), *flags, "--json"])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == code
        error = json.loads(capsys.readouterr().out)["error"]
        if code == 1:
            assert error["details"]["overall"][0]["coverage"] == (1 if command == "audit" else 0)
        else:
            assert error["type"] == "UsageError"


def test_audit_min_coverage_gate_and_hint(tmp_path):
    ws = make_workspace(tmp_path, ["abc", "def"])
    add(ws, "abc", "def", run="complete")
    add(ws, "abc", None, run="partial")
    error = invoke("audit", tmp_path, code=1)["error"]
    assert "0.90" in error["hint"] and "--min-coverage" in error["hint"]
    assert error["details"]["settings"]["min_coverage"] == 0.9
    data = invoke("audit", tmp_path, "--min-coverage", "0.5")["data"]
    assert data["settings"]["min_coverage"] == 0.5
    assert [row["status"] for row in data["overall"]] == ["ranked", "ranked"]
    assert (
        invoke("audit", tmp_path, "--min-coverage", "1.1", code=2)["error"]["type"] == "UsageError"
    )


def test_score_usage_and_runtime_envelopes(tmp_path):
    assert (
        invoke("score", tmp_path, "--min-coverage", "nan", code=2)["error"]["type"] == "UsageError"
    )
    assert invoke("score", tmp_path, code=2)["error"]["type"] == "WorkspaceNotFoundError"


def test_score_human_names_not_ellipsized(tmp_path, monkeypatch, capsys):
    ws = make_workspace(tmp_path, ["abc"])
    siblings = ["lighton3_08b", "lighton3_4b"]
    for name in siblings:
        add(ws, "abc", run=name)
    monkeypatch.setattr(sys, "argv", ["ocr-bench", "score", str(tmp_path)])
    monkeypatch.setenv("COLUMNS", "120")
    cli.main()
    out, err = capsys.readouterr()
    assert all(f"model-{name}" in out for name in siblings) and "…" not in out
    assert "Hint:" in err


@pytest.mark.parametrize(
    "gt,ocr,expected",
    [
        ("supposed", "fuppofed extra", 1),
        ("a supposed", "fupposed", 1),
        ("ſuppoſed", "new fuppofed word", 1),
        ("soft fast", "foft fast", 1),
        ("soft fast", "soft sast", 0),
        ("supposed", "fuppofed fuppofed", 1),
        ("supposed", "fuppofing", 0),
        ("see", "fee see", 0),
        ("see", "see fee", 0),
    ],
)
def test_long_s_f_count_aligns_around_token_insertions_and_deletions(gt, ocr, expected):
    assert _long_s_f_count(gt.split(), ocr.split()) == expected


def test_score_seeded_document_intervals_ignore_parquet_page_order(tmp_path):
    ws = make_workspace(tmp_path, ["abc"] * 3, docs=["leaf", "book", "book"])
    add(ws, "abc", "axc", "abc extra")
    before = score_workspace(ws, n_bootstrap=5)["overall"]
    pq.write_table(ws.read_pages().take([2, 1, 0]), tmp_path / "pages/metadata.parquet")
    assert score_workspace(ws, n_bootstrap=5)["overall"] == before
