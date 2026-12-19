"""Shared, conservative regex validation for workspace ingestion and rule execution."""

from __future__ import annotations

import re
from re import _parser as sre  # ty: ignore[import-not-found]
from typing import Any

from ocr_bench.agent_io import SchemaValidationError

MAX_REGEX_CHARS = 200_000
_MAX_PATHS = 1024
_REPEATS = (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT)
# Compare ASCII literals exactly (modulo case), and other characters by category.
# Unknown classes conservatively overlap every other class.
_DIGITS = frozenset("0123456789")
_WORD = _DIGITS | frozenset("abcdefghijklmnopqrstuvwxyz_")
_SPACE = frozenset(" \t\r\n\f\v")
_ALL = frozenset(chr(i).lower() for i in range(128))
_CATEGORIES = {
    sre.CATEGORY_DIGIT: _DIGITS,
    sre.CATEGORY_NOT_DIGIT: _ALL - _DIGITS,
    sre.CATEGORY_WORD: _WORD,
    sre.CATEGORY_NOT_WORD: _ALL - _WORD,
    sre.CATEGORY_SPACE: _SPACE,
    sre.CATEGORY_NOT_SPACE: _ALL - _SPACE,
}


def _characters(op: Any, arg: Any) -> frozenset[str]:
    if op is sre.LITERAL:
        char = chr(arg)
        if char.isascii():
            return frozenset(char.lower())
        if char.isspace():
            return _SPACE
        if char.isdecimal():
            return _DIGITS
        return _WORD if char.isalnum() else _ALL - _WORD - _SPACE
    if op is sre.RANGE and arg[1] < 128:
        return frozenset(chr(i).lower() for i in range(arg[0], arg[1] + 1))
    if op is sre.CATEGORY:
        return _CATEGORIES.get(arg, _ALL)
    if op is sre.IN:
        return frozenset().union(*(_characters(*item) for item in arg))
    if op is sre.SUBPATTERN:
        return frozenset().union(*(_characters(*item) for item in arg[-1])) if arg[-1] else _ALL
    return _ALL


def _check_regex(
    nodes: sre.SubPattern,
    previous: frozenset[str] = frozenset(),
    *,
    repeat_limit: int | None = None,
) -> tuple[frozenset[str], int]:
    """Track adjacent unbounded runs across groups and bound finite backtracking paths."""
    paths = 1
    for op, arg in nodes:
        if op in (sre.GROUPREF, sre.GROUPREF_EXISTS):
            raise ValueError("backreferences")
        if op in _REPEATS:
            if repeat_limit is not None:
                raise ValueError("nested quantifiers")
            minimum, maximum, body = arg
            _, choices = _check_regex(body, repeat_limit=maximum)
            if not body.getwidth()[0]:
                raise ValueError("repeats of empty matches")
            chars = _characters(*body[0])
            if maximum == sre.MAXREPEAT:
                if body.getwidth() != (1, 1):
                    raise ValueError("multi-character unbounded repeats")
                if previous & chars:
                    raise ValueError("overlapping unbounded repeats")
                previous = chars if minimum else previous | chars
            else:
                if maximum > MAX_REGEX_CHARS:
                    raise ValueError("excessive repeat counts")
                paths *= maximum - minimum + 1
                if choices > 1:
                    paths *= choices ** min(maximum, _MAX_PATHS.bit_length())
                if minimum and not previous & chars:
                    previous = frozenset()
        elif op in (sre.SUBPATTERN, sre.ATOMIC_GROUP):
            body = arg[-1] if op is sre.SUBPATTERN else arg
            previous, choices = _check_regex(body, previous, repeat_limit=repeat_limit)
            paths *= choices
        elif op is sre.BRANCH:
            if repeat_limit == sre.MAXREPEAT:
                raise ValueError("alternation inside an unbounded repeat")
            branches = [
                _check_regex(branch, previous, repeat_limit=repeat_limit) for branch in arg[1]
            ]
            previous = frozenset().union(*(chars for chars, _ in branches))
            paths *= sum(choices for _, choices in branches)
        elif op in (sre.ASSERT, sre.ASSERT_NOT):
            if repeat_limit is not None:
                raise ValueError("lookarounds inside a repeat")
            _check_regex(arg[1])
        elif previous and op is not sre.AT and not previous & _characters(op, arg):
            # Only a disjoint separator prevents repartitioning, e.g. a+a+a+.
            previous = frozenset()
        if paths > _MAX_PATHS:
            raise ValueError("too many backtracking paths")
    return previous, paths


def compile_rule_regex(pattern: str, flags: int, rule_id: str, key: str) -> re.Pattern[str]:
    try:
        if len(pattern) > 500:
            raise ValueError("patterns over 500 characters")
        _check_regex(sre.parse(pattern, flags))
        return re.compile(pattern, flags)
    except (re.error, OverflowError, RecursionError, ValueError) as exc:
        reason = str(exc) if type(exc) is ValueError else "invalid regex syntax"
        raise SchemaValidationError(
            f"Invalid regex in {key} on rule {rule_id!r}: {reason}.",
            hint=f"Avoid {reason}; simplify the expression or set regex to false for literal text.",
            remediation_command="ocr-bench schema rules --json",
        ) from exc
