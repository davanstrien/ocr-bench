"""Parser-driven docs/skill drift checks and offline README quickstart smoke test."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from ocr_bench import cli

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    ROOT / "README.md",
    ROOT / "docs/private-eval.md",
    ROOT / "skills/ocr-bench-private-eval/SKILL.md",
]
FENCE = re.compile(r"```(?:bash|sh)\n(.*?)```", re.DOTALL)
INLINE = re.compile(r"`(ocr-bench [^`]+)`")


def _extract_ocr_bench_commands(text: str) -> list[str]:
    commands: list[str] = []
    for block in FENCE.findall(text):
        joined = block.replace("\\\n", " ")
        for raw in joined.splitlines():
            line = raw.strip()
            if line.startswith("ocr-bench "):
                commands.append(line)
    for snippet in INLINE.findall(text):
        stripped = snippet.strip()
        if any(token in stripped for token in ("...", "<command>", "|", "→")):
            continue
        # Skip bare prose references like "`ocr-bench judge`" (no arguments or flags).
        if len(shlex.split(stripped)) <= 2 and "--help" not in stripped:
            continue
        commands.append(stripped)
    return commands


def _substitute_placeholders(cmd: str) -> list[str]:
    text = cmd.replace('"$W"', "./work").replace("$W", "./work")
    text = text.replace("<plan_sha256>", "a" * 64)
    text = text.replace("<job-id>", "job123")
    tokens = shlex.split(text)
    assert tokens[0] == "ocr-bench"
    return tokens[1:]


@pytest.mark.parametrize("doc_path", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_documented_cli_examples_parse_against_live_parser(doc_path: Path):
    parser = cli.build_parser()
    text = doc_path.read_text(encoding="utf-8")
    commands = _extract_ocr_bench_commands(text)
    assert commands, f"Expected ocr-bench CLI examples in {doc_path}"
    for cmd in commands:
        argv = _substitute_placeholders(cmd)
        if argv == ["--help"] or argv[-1] == "--help":
            continue
        parsed = parser.parse_args(argv)
        assert parsed.command is not None, f"Failed to parse command in {doc_path}: {cmd}"


def test_every_cli_subcommand_is_documented_in_readme_and_skill():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    commands = set(sub.choices)
    for path in (ROOT / "README.md", ROOT / "skills/ocr-bench-private-eval/SKILL.md"):
        text = path.read_text(encoding="utf-8")
        missing = sorted(cmd for cmd in commands if cmd not in text)
        assert not missing, f"{path.relative_to(ROOT)} missing subcommands: {missing}"


def test_readme_offline_quickstart_runs_end_to_end(tmp_path: Path):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = FENCE.findall(text)
    quickstart = next(b for b in blocks if "The library opened in 1892." in b)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        HF_HUB_OFFLINE="1",
        AI_AGENT="0",
    )
    # Run the exact README bash quickstart using the current interpreter for python & ocr-bench.
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    ocr_bench_bin = shim_dir / "ocr-bench"
    ocr_bench_bin.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" -m ocr_bench.cli "$@"\n', encoding="utf-8"
    )
    ocr_bench_bin.chmod(0o755)
    python_bin = shim_dir / "python"
    python_bin.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    python_bin.chmod(0o755)
    env["PATH"] = f"{shim_dir}:{env.get('PATH', '')}"

    work = tmp_path / "run"
    work.mkdir()
    proc = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", quickstart],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert (work / "ocr-bench-share-library" / "board.json").is_file()
    assert (work / "ocr-bench-share-library" / "README.md").is_file()
