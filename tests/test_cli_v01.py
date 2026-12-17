"""The v0.1 CLI has one workspace workflow, including in human-readable mode."""

import argparse
import json
import shlex
import sys

import pytest

from ocr_bench import cli
from tests.test_score import add, make_workspace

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
