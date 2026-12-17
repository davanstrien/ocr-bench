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
def test_argparse_usage_error_redacts_option_value_pairs(monkeypatch, capsys, as_json):
    argv = ["ocr-bench", "judge", "./ws", "--api-key", "SECRET"]
    if as_json:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert "SECRET" not in out + err
    assert "<redacted>" in out + err
    if as_json:
        assert json.loads(out)["error"]["type"] == "UsageError"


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
    add(ws, "a", "b")
    after = run_cli(capsys, "inspect", path, envelope=True)["next_steps"]
    assert [shlex.split(step["command"]) for step in after] == [
        ["ocr-bench", command, str(path), "--split", "dev set", "--json"]
        for command in ("audit", "score", "rules")
    ]


def test_schema_pages_slice_columns_describes_names_and_values(capsys):
    pages = run_cli(capsys, "schema", "pages")["pages"]
    assert pages["slice_columns"]["type"] == "list[string]"
    assert pages["slice_columns"]["value_field"]["type"] == "string"
    assert pages["slice_columns"]["value_field"]["nullable"]
