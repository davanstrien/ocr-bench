"""The v0.1 CLI has one workspace workflow, including in human-readable mode."""

import argparse
import json
import shlex
import subprocess
import sys

import pytest

from ocr_bench import cli
from tests.test_score import add, make_workspace
from tests.test_workspace import run_cli

COMMANDS = (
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
)
REMOVED_FLAGS = (
    "--from-prs",
    "--merge",
    "--configs",
    "--columns",
    "--no-adaptive",
    "--no-publish",
    "--full-rejudge",
    "--save-results",
)


def test_only_workspace_commands_and_parseable_examples():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert tuple(sub.choices) == COMMANDS
    for name, cmd in sub.choices.items():
        help_text = cmd.format_help()
        assert not any(flag in help_text for flag in REMOVED_FLAGS)
        example = help_text.split("Example: ")[1].strip()
        prog, *args = shlex.split(example)
        assert prog == "ocr-bench"
        parsed = parser.parse_args(args)
        assert parsed.command == name and parsed.json


@pytest.mark.parametrize("flag", REMOVED_FLAGS)
def test_removed_options_are_usage_errors_before_io(monkeypatch, capsys, flag):
    monkeypatch.setattr(cli, "open_store", lambda _: pytest.fail("unexpected workspace access"))
    monkeypatch.setattr(sys, "argv", ["ocr-bench", "--json", "judge", "org/example", flag])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["type"] == "UsageError"
    assert flag in payload["error"]["message"]


@pytest.mark.parametrize("command", ["audit", "judge", "share"])
def test_relative_workspace_never_needs_json_for_dispatch(command, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ws = make_workspace(tmp_path / "org" / "example", ["some text"])
    for run in ("a", "b"):
        add(ws, "some text", run=run)
    flags = {
        "audit": [],
        "judge": ["--dry-run"],
        "share": ["me/board", "--alias", "books", "--lanes", "gt", "--dry-run"],
    }
    args = ["ocr-bench", command, "org/example", *flags[command]]
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    assert f"{command}: OK" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["ocr-bench", "--json", *args[1:]])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["command"] == command and result["workspace"] == "org/example"
    assert result["data"]["split"] == "dev"


@pytest.mark.parametrize("module", ["ocr_bench.cli", "ocr_bench"])
def test_module_help(module):
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"], capture_output=True, text=True, check=True
    )
    assert "usage: ocr-bench" in result.stdout and "Workflow:" in result.stdout
    assert not result.stderr


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize(
    "private",
    [
        "https://private.host/?api-key=SECRET",
        "hf_SECRET123",
        "HF_TOKEN=SECRET",
        "token=SECRET",
        "api_key=SECRET",
        "access-token=SECRET",
        "secret=SECRET",
        "password=SECRET",
        "Bearer SECRET",
    ],
)
def test_argparse_usage_error_redacts_credentials(monkeypatch, capsys, as_json, private):
    argv = ["ocr-bench", "judge", "./ws", "--judge-url", private]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert "SECRET" not in out + err and "private.host" not in out + err
    assert "<redacted>" in out + err
    if as_json:
        assert json.loads(out)["error"]["type"] == "UsageError"


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize(
    "argv",
    [
        ["ocr-bench", "judge", "./ws", "--api-key", "SECRET"],
        ["ocr-bench", "judge", "--api-key", "SECRET", "./ws"],
        ["ocr-bench", "--api-key", "SECRET", "judge", "./ws"],
        ["ocr-bench", "judge", "./ws", "--auth", "Bearer SECRET"],
        ["ocr-bench", "judge", "./ws", "--auth=Bearer SECRET"],
    ],
)
def test_argparse_usage_error_redacts_option_value_pairs(monkeypatch, capsys, as_json, argv):
    args = [*argv, "--json"] if as_json else list(argv)
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert "SECRET" not in out + err
    assert "<redacted>" in out + err
    if as_json:
        payload = json.loads(out)
        assert payload["error"]["type"] == "UsageError"
        assert payload["workspace"] != "SECRET"


def test_argparse_redacts_json_envelope_fields(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ocr-bench", "hf_SECRET", "https://private.host", "--json"])
    with pytest.raises(SystemExit):
        cli.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == payload["workspace"] == "<redacted>"
    assert "SECRET" not in str(payload) and "private.host" not in str(payload)


def test_inspect_next_steps_follow_output_availability(tmp_path, capsys):
    path = tmp_path / "my work"
    ws = make_workspace(path, ["a", "b"], splits=["dev set", "test"])
    before = run_cli(capsys, "inspect", path, envelope=True)["next_steps"]
    assert [shlex.split(step["command"])[1] for step in before] == ["add-output"]
    # 1 output: suggest add-output, score (GT exists on dev set) and rules — never audit.
    add(ws, "a", "b", run="a")
    one = run_cli(capsys, "inspect", path, envelope=True)["next_steps"]
    assert [shlex.split(step["command"])[1] for step in one] == ["add-output", "score", "rules"]
    # 2 outputs: suggest audit (without --screen), score and rules.
    add(ws, "a", "b", run="b")
    two = run_cli(capsys, "inspect", path, envelope=True)["next_steps"]
    assert [shlex.split(step["command"]) for step in two] == [
        ["ocr-bench", command, str(path), "--split", "dev set", "--json"]
        for command in ("audit", "score", "rules")
    ]
    # 3 outputs: audit includes --screen.
    add(ws, "a", "b", run="c")
    three = run_cli(capsys, "inspect", path, envelope=True)["next_steps"]
    assert "--screen" in three[0]["command"]

    # Workspace without GT never suggests score.
    no_gt_path = tmp_path / "no-gt"
    ws_no_gt = make_workspace(no_gt_path, [None, None], splits=["dev", "test"])
    add(ws_no_gt, "hello", "world", run="a")
    add(ws_no_gt, "hello", "world", run="b")
    inspected = run_cli(capsys, "inspect", no_gt_path, envelope=True)
    assert inspected["data"]["gt_counts_by_split"] == {"dev": 0, "test": 0}
    assert [shlex.split(step["command"])[1] for step in inspected["next_steps"]] == [
        "audit",
        "rules",
    ]
    # audit -> rules -> judge --dry-run (never loops back to audit --screen with 2 models).
    audited = run_cli(capsys, "audit", no_gt_path, "--split", "dev", envelope=True)
    assert [shlex.split(step["command"])[1] for step in audited["next_steps"]] == ["rules", "judge"]
    ruled = run_cli(capsys, "rules", no_gt_path, "--split", "dev", envelope=True)
    assert [shlex.split(step["command"])[1] for step in ruled["next_steps"]] == ["judge"]


def test_audit_and_rules_do_not_read_corrupt_gt(tmp_path, capsys):
    path = tmp_path / "ws"
    ws = make_workspace(path, ["reference text"])
    add(ws, "candidate one", run="a")
    add(ws, "candidate two", run="b")
    # Corrupt gt/gt.parquet on disk; independent audit and rules must still succeed cleanly.
    (path / "gt/gt.parquet").write_bytes(b"corrupt parquet bytes")
    audited = run_cli(capsys, "audit", path, envelope=True)
    assert audited["ok"]
    ruled = run_cli(capsys, "rules", path, envelope=True)
    assert ruled["ok"]


def test_audit_screen_attaches_page_ids(tmp_path, capsys):
    ws = make_workspace(tmp_path / "ws", [None, None])
    add(ws, "Normal page one text.", "Normal page two text.", run="a")
    add(ws, "Normal page one text.", "Normal page two text.", run="b")
    add(ws, "Normal page one text.", "repeat line\n" * 60, run="c")
    data = run_cli(capsys, "audit", tmp_path / "ws", "--screen")
    model_c = next(m for m in data["screen"]["models"] if m["name"] == "c")
    assert model_c["loop"]["page_ids"] == ["1"]
    assert model_c["flagged"][0]["page_id"] == "1"


def test_agent_env_autodetect_format_modes_and_untruncated_tables(tmp_path, monkeypatch, capsys):
    ws = make_workspace(tmp_path / "ws", ["the quick brown fox"])
    add(ws, "the quick brown fox", run="lightonocr-3-0.8b-2026")
    add(ws, "the quick brown fox", run="lightonocr-3-4b-2026")

    # Auto-detect agent mode from env vars without --json.
    for env_var in ("AI_AGENT", "CLAUDECODE", "CODEX_SANDBOX", "PI_SESSION_ID"):
        monkeypatch.setenv(env_var, "1")
        monkeypatch.setattr(sys, "argv", ["ocr-bench", "audit", str(tmp_path / "ws")])
        cli.main()
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] and payload["command"] == "audit"
        # Usage errors also emit structured JSON automatically in agent mode.
        monkeypatch.setattr(sys, "argv", ["ocr-bench", "audit", str(tmp_path / "ws"), "--bogus"])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        assert json.loads(capsys.readouterr().out)["error"]["type"] == "UsageError"
        monkeypatch.delenv(env_var)

    # AI_AGENT=0 opts out even with a harness var; human mode prints untruncated plain tables.
    monkeypatch.setenv("PI_SESSION_ID", "sess-1")
    monkeypatch.setenv("AI_AGENT", "0")
    monkeypatch.setattr(sys, "argv", ["ocr-bench", "audit", str(tmp_path / "ws")])
    cli.main()
    out, err = capsys.readouterr()
    assert "lightonocr-3-0.8b-2026" in out and "lightonocr-3-4b-2026" in out
    assert "…" not in out and "┏" not in out and "│" not in out
    assert "Hint:" in err and "--json" not in err

    # --format quiet prints bare run IDs and zero stderr hints.
    monkeypatch.setattr(
        sys, "argv", ["ocr-bench", "audit", str(tmp_path / "ws"), "--format", "quiet"]
    )
    cli.main()
    out, err = capsys.readouterr()
    assert out.splitlines() == ["lightonocr-3-0.8b-2026", "lightonocr-3-4b-2026"]
    assert err == ""

    # Conflicting --json and --format human fails fast.
    monkeypatch.setattr(
        sys, "argv", ["ocr-bench", "audit", str(tmp_path / "ws"), "--json", "--format", "human"]
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_merged_stdout_flushes_before_stderr_hints(tmp_path):
    ws = make_workspace(tmp_path / "ws", ["text"])
    add(ws, "text", run="alpha-model")
    add(ws, "text", run="beta-model")
    env = {
        k: v
        for k, v in dict(
            __import__("os").environ,
            PYTHONPATH=str(tmp_path.parent.parent),
            HF_HUB_OFFLINE="1",
            AI_AGENT="0",
        ).items()
    }
    env["PYTHONPATH"] = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "ocr_bench.cli", "audit", str(tmp_path / "ws")],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        check=True,
    )
    assert proc.stdout.index("alpha-model") < proc.stdout.index("Hint:")


def test_schema_pages_slice_columns_describes_names_and_values(capsys):
    pages = run_cli(capsys, "schema", "pages")["pages"]
    assert pages["slice_columns"]["type"] == "list[string]"
    assert pages["slice_columns"]["value_field"]["type"] == "string"
    assert pages["slice_columns"]["value_field"]["nullable"]
