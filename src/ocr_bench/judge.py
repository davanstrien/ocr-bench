"""Pairwise VLM judge — prompt templates, structured output schema, comparison building."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import logging
import random
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from itertools import combinations
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# --- Error sentinels ---
#
# OCR scripts write a placeholder string when a page fails (e.g. an image that
# won't decode, or a model crash mid-batch) rather than aborting the whole job.
# The job then "completes" with sentinel strings sitting in the output column.
# These are NOT transcriptions and must never be scored as such — a job that
# emitted only sentinels is a *failed run*, not a bad model (see issue #46).
KNOWN_SENTINELS: frozenset[str] = frozenset({"[OCR ERROR]", "[OCR FAILED]"})

# Bounds for the generic bracketed-token match. A genuine error placeholder is a
# terse token (a few ALL-CAPS words ending in ERROR/FAILED), never a heading or
# a paragraph — so anything longer or wordier is treated as real text. These
# bounds keep archival ALL-CAPS headings like "[SECTION FAILED BANKS 1866]" from
# being mistaken for sentinels.
_MAX_SENTINEL_LEN = 40
_MAX_SENTINEL_WORDS = 4

# A bracketed ALL-CAPS token whose FINAL word (before the closing bracket) is
# ERROR or FAILED, e.g. "[OCR ERROR]", "[SURYA LAYOUT ERROR]", "[GOT-OCR FAILED]".
# Requiring the keyword to be terminal (not just present) is what excludes
# archival headings that merely contain the word, e.g. "[SECTION FAILED BANKS
# 1866]". The whole stripped string must be this single token.
_SENTINEL_TOKEN_RE = re.compile(r"^\[[A-Z0-9 ._/-]{0,30}(?:ERROR|FAILED)\]$")


def ocr_text(value: object) -> str:
    """Return one OCR output cell as text. A value that is not a string counts as missing.

    The judge, the audit and the screen read every OCR output cell through this
    function. A string is returned unchanged. Any other value (``None``, a
    number, a float NaN, a list) becomes ``""``, so it is counted and judged as
    an empty output.

    A non-string cell is treated as missing, not converted with ``str()``,
    because ``str()`` would give the judge text that is not on the page: a NaN
    from a pandas export becomes ``"nan"``, and a list of lines becomes its
    Python repr. As an empty output it shows in the audit's Empty column, and
    a column with no string values is reported as having no judgeable rows.
    """
    return value if isinstance(value, str) else ""


def is_sentinel(text: object) -> bool:
    """True if ``text`` is an OCR error sentinel rather than a transcription.

    Matches the known literals (case-insensitively) plus any short (≤40 char,
    ≤4 word) string that strips to a single bracketed ALL-CAPS token ending in
    ``ERROR``/``FAILED``. Empty or ``None`` values are *not* sentinels (they are
    handled as missing output on their own). Nor is any other value that is not
    a string (see :func:`ocr_text`).
    """
    if not isinstance(text, str) or not text:
        return False
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.upper() in KNOWN_SENTINELS:
        return True
    if len(stripped) > _MAX_SENTINEL_LEN:
        return False
    if not _SENTINEL_TOKEN_RE.match(stripped):
        return False
    return len(stripped[1:-1].split()) <= _MAX_SENTINEL_WORDS


# --- Judge prompt profiles ---
#
# Named criteria profiles select the pairwise judge prompt. "default" is tuned
# for prose corpora — it deliberately neutralises structure so cosmetic markup
# can't win. "table-fidelity" keeps criteria 1-4 identical but swaps criterion 5
# for an explicit table criterion, because on table-dense corpora the main
# quality signal is whether a pipeline preserves row/column cell association
# rather than flattening it. Add a profile by adding a key here; the CLI exposes
# them via ``--criteria`` and records the chosen profile + a prompt hash in the
# results metadata so two boards judged under different prompts are
# distinguishable. See GitHub issue #44.

# The profile chosen when ``--criteria`` is not given (and the default template
# for direct callers of ``build_prompt`` / ``build_comparisons``).
DEFAULT_CRITERIA = "default"

_DEFAULT_PROMPT = """\
You are an expert OCR quality evaluator. You are given a document image and \
TWO OCR outputs (A and B) extracted from that same image.

Inspect the image directly to verify both outputs against what is actually printed \
or written on the page. Do not assume that more fluent, cleaner, or modernized text \
is better — check numbers, spellings, abbreviations, and completeness against the \
image before deciding which extraction is better overall.

Evaluation criteria (in priority order):

1. Faithfulness: The output must ONLY contain text actually visible in the document, \
preserving visible words, spellings, abbreviations, and numbers as printed or written. \
Hallucinating text that is not in the image (garbled strings, repeated tokens, \
nonsensical output) is the most serious error. Silently rewriting, modernizing, or \
altering visible words, abbreviations, or numbers is also a faithfulness error. Added \
commentary or notes (e.g. "it appears the text says...") is also an error, but less \
severe than hallucination. If a page is blank or has minimal text, saying so is \
acceptable — fabricating content is always worse.

2. Completeness: ALL visible text must be captured — headers, footers, marginalia, \
stamps, handwritten notes. Missing any section of text is a significant penalty.

3. Accuracy: Correct characters, no garbled or fabricated words.

4. Reading order: Text flows naturally as a human would read the document.

5. Formatting: Clean structure. Ignore bounding box tags like <|ref|> <|det|> \
if present. Markdown formatting markers (#, **, *, etc.) are neutral — do not \
penalise or reward their presence. Judge only on the actual text content, not \
on whether it is wrapped in markup. Plain text and markdown-formatted text that \
contain the same words are equivalent.

If both outputs capture the same text with similar accuracy, respond with "tie". \
Only pick a winner when there is a clear quality difference.

Output A:
<output_a>
{ocr_text_a}
</output_a>

Output B:
<output_b>
{ocr_text_b}
</output_b>

Respond with JSON only (no markdown fences, no extra text):
{{"reason": "brief image-grounded explanation", "winner": "A"}}
In "reason", cite concrete visual differences verified against the image before \
stating the verdict. Use "A", "B", or "tie" for the winner field."""

_TABLE_FIDELITY_PROMPT = """\
You are an expert OCR quality evaluator. You are given a document image and \
TWO OCR outputs (A and B) extracted from that same image.

Inspect the image directly to verify both outputs against what is actually printed \
or written on the page. Do not assume that more fluent, cleaner, or modernized text \
is better — check numbers, spellings, abbreviations, and completeness against the \
image before deciding which extraction is better overall.

Evaluation criteria (in priority order):

1. Faithfulness: The output must ONLY contain text actually visible in the document, \
preserving visible words, spellings, abbreviations, and numbers as printed or written. \
Hallucinating text that is not in the image (garbled strings, repeated tokens, \
nonsensical output) is the most serious error. Silently rewriting, modernizing, or \
altering visible words, abbreviations, or numbers is also a faithfulness error. Added \
commentary or notes (e.g. "it appears the text says...") is also an error, but less \
severe than hallucination. If a page is blank or has minimal text, saying so is \
acceptable — fabricating content is always worse.

2. Completeness: ALL visible text must be captured — headers, footers, marginalia, \
stamps, handwritten notes. Missing any section of text is a significant penalty.

3. Table fidelity: When the document contains tabular data, the extraction must \
preserve the table's row and column structure — each value must stay associated \
with its correct row and column headers. A flattened table that runs cells \
together so it is no longer clear which value belongs to which row or column is a \
significant error. Markup style is neutral: a well-aligned plain-text table \
(using spacing or simple separators) that preserves the cell relationships is just \
as good as a markdown or HTML table — judge the preserved row/column relationships, \
not the syntax used to express them.

4. Accuracy: Correct characters, no garbled or fabricated words.

5. Reading order: Text flows naturally as a human would read the document.

Ignore bounding box tags like <|ref|> <|det|> if present. For non-tabular text, \
do not penalise or reward markdown formatting markers (#, **, *, etc.) — plain \
text and markdown-formatted text that contain the same words are equivalent.

If both outputs capture the same text — including, where tables are present, the \
same table structure — with similar accuracy, respond with "tie". Only pick a \
winner when there is a clear quality difference.

Output A:
<output_a>
{ocr_text_a}
</output_a>

Output B:
<output_b>
{ocr_text_b}
</output_b>

Respond with JSON only (no markdown fences, no extra text):
{{"reason": "brief image-grounded explanation", "winner": "A"}}
In "reason", cite concrete visual differences verified against the image before \
stating the verdict. Use "A", "B", or "tie" for the winner field."""

# "body-text" is the default prompt with criterion 2 changed: the main text,
# headings, footnotes and captions must be complete, and page furniture
# (running headers, page numbers, signature marks, catchwords) is neutral. Use
# it when the downstream use is reading or searching the text, or when the
# board is compared with a ground truth that leaves furniture out.
_DEFAULT_COMPLETENESS = """\
2. Completeness: ALL visible text must be captured — headers, footers, marginalia, \
stamps, handwritten notes. Missing any section of text is a significant penalty.
"""
_BODY_TEXT_COMPLETENESS = """\
2. Completeness of the page content: all main text, section headings, footnotes and \
figure captions must be captured. Missing any of these is a significant penalty. \
Running headers, page numbers, signature marks and catchwords (page furniture) are \
optional: do not penalise an output for leaving them out, and do not reward an \
output for including them.
"""
if _DEFAULT_PROMPT.count(_DEFAULT_COMPLETENESS) != 1:
    raise RuntimeError("body-text profile: criterion 2 not found in the default prompt")
_BODY_TEXT_PROMPT = _DEFAULT_PROMPT.replace(_DEFAULT_COMPLETENESS, _BODY_TEXT_COMPLETENESS)

_HISTORICAL_PRINT_PROMPT = _BODY_TEXT_PROMPT.replace(
    _BODY_TEXT_COMPLETENESS,
    "Historical-print exception to the modernization rule: for the long-s (ſ), both "
    "preserving Unicode ſ and modernizing ſ → s are acceptable. Misreading ſ as f "
    "(e.g. fuppofed, fubduplicate, glafs) is a faithfulness and accuracy error. "
    "Verify each ambiguous letter against the image.\n\n"
    + _BODY_TEXT_COMPLETENESS.rstrip()
    + " Page furniture must not decide a winner.\n",
)

CRITERIA_PROFILES: dict[str, str] = {
    "default": _DEFAULT_PROMPT,
    "table-fidelity": _TABLE_FIDELITY_PROMPT,
    "body-text": _BODY_TEXT_PROMPT,
    "historical-print": _HISTORICAL_PRINT_PROMPT,
}


def prompt_hash(prompt_template: str) -> str:
    """Stable 12-hex-char sha256 fingerprint of a judge prompt template.

    Hashes the template (with its ``{ocr_text_a}`` placeholders intact), not a
    formatted instance, so every run using the same profile yields the same
    hash. Recorded in the results metadata for provenance.
    """
    return hashlib.sha256(prompt_template.encode()).hexdigest()[:12]


def validate_prompt_template(template: str) -> None:
    """Raise ``ValueError`` if a prompt template won't work with ``build_prompt``.

    A valid template must contain both ``{ocr_text_a}`` and ``{ocr_text_b}`` and
    no other format fields — any unknown ``{field}`` or a stray unescaped brace
    would crash ``str.format`` at judge time. This mirrors how ``build_prompt``
    formats the template, so a template that passes here is safe to judge with.
    Used to vet user-supplied ``--criteria-file`` templates before a run starts.
    """
    try:
        template.format(ocr_text_a="A", ocr_text_b="B")
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(
            f"template is not a valid format string ({exc!s}). Only "
            "{ocr_text_a} and {ocr_text_b} may appear as placeholders; escape "
            "any literal brace as {{ or }}"
        ) from exc
    missing = [f for f in ("{ocr_text_a}", "{ocr_text_b}") if f not in template]
    if missing:
        raise ValueError(
            f"template is missing required placeholder(s): {', '.join(missing)} "
            "(see the default profile for the expected shape)"
        )


JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
    },
    "required": ["reason", "winner"],
    "additionalProperties": False,
}

# Max characters of OCR text to include per output in the prompt.
MAX_OCR_TEXT_LENGTH = 8000

# Max image dimension (longer side) before resizing.
MAX_IMAGE_DIM = 1536

# Default minimum stripped-text length for a pair to be worth judging. A pair
# where BOTH outputs fall below this is skipped — neither model produced
# meaningful text, so the comparison would only add noise to the ELO.
DEFAULT_MIN_CHARS = 20

# Judge-shaped verdict for two identical outputs. Recorded as a tie without
# spending a judge call; ``agreement="auto"`` marks it as machine-decided.
_AUTO_TIE_RESULT: dict[str, str] = {
    "winner": "tie",
    "reason": "identical outputs — auto-tie",
    "agreement": "auto",
}


# --- HTML normalization (format-neutral length budget) ---
#
# Verbose formats (HTML tables) spend many characters on markup, so the
# MAX_OCR_TEXT_LENGTH cap amputates them mid-content while compact markdown
# fits whole — biasing the judge before it ever reads the words. Flattening
# HTML to bare text makes the cap apply to content chars across all formats.

# Cell boundary marker inside a flattened table row. Pipe (with spaces) keeps
# cell boundaries visible and reads like a markdown table row — the judge is
# told markdown formatting is neutral, so this carries table structure without
# adding penalisable markup.
_CELL_DELIM = " | "

# Known HTML tag names. The normalizer only enters the HTML path when one of
# THESE is present, and inside that path only these are treated as markup —
# any other ``<name>`` (a GLAM transcription token like <torn>/<illegible>/
# <gap>, or a markdown autolink <https://…>) is re-emitted verbatim, never
# dropped. Names must be lowercase (HTMLParser lowercases tags before dispatch).
_KNOWN_HTML_TAGS = frozenset(
    {
        # tables
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "td",
        "th",
        "caption",
        "colgroup",
        "col",
        # blocks
        "p",
        "div",
        "span",
        "br",
        "hr",
        "pre",
        "code",
        "blockquote",
        "figure",
        "figcaption",
        "section",
        "article",
        "header",
        "footer",
        "nav",
        "aside",
        "main",
        "address",
        # lists
        "ul",
        "ol",
        "li",
        "dl",
        "dt",
        "dd",
        # headings
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        # inline
        "b",
        "i",
        "u",
        "s",
        "em",
        "strong",
        "small",
        "sub",
        "sup",
        "mark",
        "del",
        "ins",
        "a",
        "img",
        "abbr",
        "cite",
        "q",
        "label",
        "font",
        "center",
        "wbr",
        "big",
        "tt",
        # document / non-visible
        "html",
        "head",
        "body",
        "script",
        "style",
        "template",
        "title",
        "meta",
        "link",
    }
)

# Tags whose boundaries start a new line in the flattened text.
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "tr",
        "li",
        "br",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "ul",
        "ol",
        "dl",
        "dt",
        "dd",
        "section",
        "article",
        "header",
        "footer",
        "nav",
        "aside",
        "main",
        "blockquote",
        "pre",
        "figure",
        "figcaption",
        "hr",
        "caption",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    }
)

# Cell tags whose boundaries insert a cell delimiter within a row.
_CELL_TAGS = frozenset({"td", "th"})

# Table-row container tags that reset the cell counter and end any open cell.
_ROW_RESET_TAGS = frozenset({"tr", "table", "thead", "tbody", "tfoot"})

# Tags whose *content* is not visible document text — stripped in matched pairs
# before parsing, then any stray unclosed/unmatched tag is stripped too so
# HTMLParser never enters CDATA mode on a hallucinated <style>/<script>.
# Uses a single forward-only O(n) scan (quote-aware for openers, exact ASCII
# tag terminators for openers/closers) so uncapped OCR repetition loops cannot
# trigger quadratic backtracking.
_SKIP_CONTENT_TAGS = frozenset({"script", "style", "template"})
_SKIP_TAG_HEAD_RE = re.compile(
    r"<(/?)(script|style|template)(?=[\s/>])",
    re.IGNORECASE | re.ASCII,
)
_SKIP_CLOSE_END_RE = re.compile(r"\s*>")


def _find_tag_end(text: str, start: int) -> int:
    """Return index right after the closing ``>`` of a tag, quote-aware, or ``-1``."""
    quote = ""
    first_gt = -1
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if quote:
            if ch == quote:
                quote = ""
            elif ch == ">" and first_gt == -1:
                first_gt = i + 1
        elif ch in ('"', "'"):
            quote = ch
        elif ch == ">":
            return i + 1
        i += 1
    return first_gt


def _strip_skip_blocks(text: str) -> str:
    """Strip matched <script>/<style>/<template> blocks and stray tags in O(n) time."""
    tokens: list[tuple[bool, str, int, int]] = []
    pos = 0
    while True:
        m = _SKIP_TAG_HEAD_RE.search(text, pos)
        if m is None:
            break
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        if is_close:
            end_m = _SKIP_CLOSE_END_RE.match(text, m.end())
            if end_m is None:
                pos = m.end()
                continue
            end = end_m.end()
        else:
            end = _find_tag_end(text, m.end())
            if end == -1:
                # No '>' anywhere in the remainder: no complete skip tag can follow.
                break
        tokens.append((is_close, tag, m.start(), end))
        pos = end

    if not tokens:
        return text

    stacks: dict[str, list[tuple[int, int]]] = {"script": [], "style": [], "template": []}
    remove: list[tuple[int, int]] = []
    for is_close, tag, start, end in tokens:
        if not is_close:
            stacks[tag].append((start, end))
        elif stacks[tag]:
            open_start, _ = stacks[tag].pop()
            remove.append((open_start, end))
        else:
            # Stray closing tag: strip only the tag itself.
            remove.append((start, end))
    for unmatched in stacks.values():
        # Stray unclosed opening tags: strip only each tag, keeping text after it.
        remove.extend(unmatched)

    remove.sort()
    parts: list[str] = []
    cursor = 0
    for start, end in remove:
        if start > cursor:
            parts.append(text[cursor:start])
        if end > cursor:
            cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


# Escape single-letter math inequalities (e.g. "0<p < 1", "x<b + c",
# "x<b and y>z") before feeding mixed math+HTML text into HTMLParser. A genuine
# single-letter HTML start tag (<p>, <b>, <a href="...">) is immediately closed
# by ">" / "/>" or followed by an "attr=" attribute; anything else is math and
# would otherwise make HTMLParser swallow subsequent markup up to the next ">".
_SINGLE_LETTER_MATH_LT_RE = re.compile(
    r"<([a-z])(?![a-zA-Z0-9_:-])(?!\s*(?:/?>|[a-zA-Z_:][\w:.-]*\s*=))",
    re.IGNORECASE,
)

# Multi-letter known HTML tags (excludes single-letter tags a/b/i/p/q/s/u whose
# opening forms collide with math inequalities like "x<b + c" or "0<p < 1").
_MULTI_LETTER_HTML_TAGS = sorted(
    (t for t in _KNOWN_HTML_TAGS if len(t) >= 2),
    key=len,
    reverse=True,
)
_ALL_HTML_TAGS_BY_LEN = sorted(_KNOWN_HTML_TAGS, key=len, reverse=True)

# Enter the HTML path only when text contains either a closing known HTML tag
# (e.g. "</b>", "</p>") or an opening/self-closing multi-letter HTML tag
# (e.g. "<table>", "<br>", "<div>"). Plain text, markdown, GLAM tokens
# (<torn>, <illegible>), and math inequalities ("x<b + c") pass through intact.
_KNOWN_TAG_RE = re.compile(
    r"</(?:"
    + "|".join(re.escape(t) for t in _ALL_HTML_TAGS_BY_LEN)
    + r")\s*>|<(?:"
    + "|".join(re.escape(t) for t in _MULTI_LETTER_HTML_TAGS)
    + r")(?=[\s/>])",
    re.IGNORECASE,
)

# Runs of horizontal whitespace, collapsed to a single space per line.
_HWS_RE = re.compile(r"[ \t\r\f\v]+")


class _JudgeTextExtractor(HTMLParser):
    """Flatten known HTML to bare content, preserving table cell/row boundaries.

    ``convert_charrefs=True`` (the default) means HTML entities arrive already
    unescaped in ``handle_data``, so no explicit entity handling is needed.
    Table cell delimiters are emitted *between* cells rather than before the
    first cell of a row, so Markdown pipe tables containing ``<br>`` keep their
    leading pipes, and block tags inside a ``<td>``/``<th>`` collapse to spaces
    instead of splitting the row across lines.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._cells_in_row = 0
        self._in_cell = False

    def _start_boundary(self, tag: str) -> None:
        if tag in _CELL_TAGS:
            if self._cells_in_row > 0:
                self._parts.append(_CELL_DELIM)
            self._cells_in_row += 1
            self._in_cell = True
        elif tag in _ROW_RESET_TAGS:
            self._cells_in_row = 0
            self._in_cell = False
            self._parts.append("\n")
        elif tag in _BLOCK_TAGS:
            self._parts.append(" " if self._in_cell else "\n")

    def set_cdata_mode(self, elem: str, *, escapable: bool = False) -> None:
        # Matched <script>/<style>/<template> blocks are stripped before parsing;
        # never enter CDATA mode on a stray or malformed opener.
        return

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in _SKIP_CONTENT_TAGS:
            return  # matched pairs already stripped; drop stray unclosed tag
        if tag in _KNOWN_HTML_TAGS:
            self._start_boundary(tag)
        else:
            # Unknown token (e.g. <torn>, <gap>, <https://…>) inside genuine
            # HTML — keep it verbatim rather than dropping it as markup.
            self._parts.append(self.get_starttag_text() or f"<{tag}>")

    def handle_startendtag(self, tag: str, attrs: Any) -> None:
        # Self-closing form, e.g. <br/> or <td/>.
        if tag in _SKIP_CONTENT_TAGS:
            return
        if tag in _KNOWN_HTML_TAGS:
            if tag in _CELL_TAGS:
                if self._cells_in_row > 0:
                    self._parts.append(_CELL_DELIM)
                self._cells_in_row += 1
            else:
                self._start_boundary(tag)
        else:
            self._parts.append(self.get_starttag_text() or f"<{tag}/>")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_CONTENT_TAGS:
            return
        if tag in _KNOWN_HTML_TAGS:
            if tag in _CELL_TAGS:
                self._in_cell = False
            elif tag in _ROW_RESET_TAGS:
                self._cells_in_row = 0
                self._in_cell = False
                self._parts.append("\n")
            elif tag in _BLOCK_TAGS:
                self._parts.append(" " if self._in_cell else "\n")
        else:
            self._parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = []
        for line in raw.split("\n"):
            line = _HWS_RE.sub(" ", line).strip()
            if line:
                lines.append(line)
        return "\n".join(lines)


def normalize_for_judge(text: str) -> str:
    """Flatten HTML markup to bare content for the judge's length budget.

    Only text containing an unambiguous HTML tag enters the HTML path; plain
    text, markdown, math inequalities (``x<b + c``), and unknown ``<tag>``
    tokens (``<torn>``, ``<illegible>``, ``<https://…>``) pass through
    unchanged. In the HTML path: table cells become ``' | '``-delimited lines,
    ``<br>`` becomes a newline (or space inside a table cell), matched
    ``<script>``/``<style>``/``<template>`` blocks are dropped (while stray
    unclosed tags do not eat the rest of the page), entities are unescaped, and
    whitespace is collapsed conservatively.

    Never raises — non-str input and malformed HTML degrade to best-effort
    text (the guards live inside the protected region so nothing before the
    return can throw).
    """
    try:
        if text is None:
            return ""
        if not isinstance(text, str):
            text = (
                text.decode("utf-8", "replace")
                if isinstance(text, (bytes, bytearray))
                else str(text)
            )
        if not text or not _KNOWN_TAG_RE.search(text):
            return text
        cleaned = _strip_skip_blocks(text)
        cleaned = _SINGLE_LETTER_MATH_LT_RE.sub(r"&lt;\1", cleaned)
        parser = _JudgeTextExtractor()
        # Any suffix after the last '>' has no complete HTML tags; bypass
        # HTMLParser on it so repeated unclosed start tags ("<script " * 5000)
        # cannot trigger quadratic scanning in stdlib HTMLParser.
        last_gt = cleaned.rfind(">")
        if last_gt == -1:
            parser.handle_data(html.unescape(cleaned))
        else:
            parser.feed(cleaned[: last_gt + 1])
            parser.close()
            tail = cleaned[last_gt + 1 :]
            if tail:
                parser.handle_data(html.unescape(tail))
        return parser.get_text()
    except Exception:
        # HTMLParser is lenient, but guarantee we never raise on garbage in.
        logger.warning("normalize_for_judge failed; passing text through unchanged")
        return text if isinstance(text, str) else ""


# Harness-voice note appended AFTER an output's block (never inside it) when the
# output was truncated — so the judge doesn't read the cut as the model's own
# incompleteness, and can't mistake a marker inside the fenced text for
# model-added commentary (which criterion 1 penalises).
def _truncation_note(label: str) -> str:
    return (
        f"(Evaluator note: Output {label} above was truncated for length by the "
        f"evaluation harness — judge only what is shown; do not penalise the cut "
        f"as incompleteness.)"
    )


# Anchor for inserting the note(s): the fixed response-format instruction that
# closes the built-in criteria prompts. Inserting before it places the note(s) after both
# output blocks and keeps the JSON instruction last, without editing the
# (byte-stable) prompt constant.
_JSON_INSTRUCTION_ANCHOR = "Respond with JSON only (no markdown fences"

# Escape literal opening/closing/unclosed delimiter tags inside OCR text so
# hostile or unusual document content cannot break out of or spoof
# <output_a>/<output_b>. Uses non-overlapping whitespace groups (<\s*(?:/\s*)?)
# and [^<>]* to stay strictly linear even on whitespace-padded OCR strings.
_XML_DELIM_RE = re.compile(
    r"<\s*(?:/\s*)?output_[ab](?=[\s/<>]|$)[^<>]*>?",
    re.IGNORECASE,
)


def _escape_xml_delimiters(text: str) -> str:
    """Escape literal ``<output_a>`` / ``</output_a>`` / ``<output_b>`` / ``</output_b>`` tags."""
    return _XML_DELIM_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"),
        text,
    )


def _apply_cap(text: str, max_len: int) -> tuple[str, bool]:
    """Truncate ``text`` to ``max_len`` chars. Returns (text, truncated).

    No marker is added to the text itself — truncation is disclosed to the
    judge via a harness-voice note composed in ``build_prompt`` and recorded as
    a ``truncated_a``/``truncated_b`` flag on the row.
    """
    if len(text) <= max_len:
        return text, False
    return text[:max_len], True


# --- Image helpers ---


# PIL greyscale modes that hold values above 255: 16-bit integer (in its four
# byte-order spellings), 32-bit integer and 32-bit float.
_WIDE_GREY_MODES = frozenset({"I;16", "I;16L", "I;16B", "I;16N", "I", "F"})


# Rows converted at a time. The page is scaled in strips, so the extra memory
# is the pixel array that numpy reads from the image, the 8-bit result and a
# strip or two in float64, not several full-size float copies.
_STRIP_ROWS = 256


def _finite_range(values: np.ndarray) -> tuple[float, float] | None:
    """The lowest and highest value of a pixel array, or None when it has none.

    A float image can hold pixels that are not a number, or infinite. They are
    left out of the range.
    """
    if values.dtype.kind != "f":
        # Exact for every integer mode. A 32-bit float cannot hold every 32-bit
        # integer, so the range is taken before any conversion.
        return float(values.min()), float(values.max())
    low: float | None = None
    high: float | None = None
    for first_row in range(0, values.shape[0], _STRIP_ROWS):
        strip = values[first_row : first_row + _STRIP_ROWS]
        finite = strip[np.isfinite(strip)]
        if finite.size == 0:
            continue
        strip_low = float(finite.min())
        strip_high = float(finite.max())
        low = strip_low if low is None else min(low, strip_low)
        high = strip_high if high is None else max(high, strip_high)
    if low is None or high is None:
        return None
    return low, high


def _wide_grey_to_8bit(image: Image.Image) -> Image.Image:
    """Bring a 16-bit, 32-bit or float greyscale image into the 8-bit range.

    ``Image.convert("RGB")`` clips these modes: every value above 255 becomes
    255. A 16-bit scan with paper near 30000 and ink near 2000, converted that
    way, is a white image with no text on it.

    When the image holds a value above 255, its values are divided by its
    largest value and spread over 0 to 255: the lightest pixel becomes white,
    and zero stays black. The darkest pixel is not stretched down to black, so
    a blank page stays a light page, and faint marks such as show-through
    stay faint. An image with values below zero uses its lowest value as
    black. The result is an ``L`` image.

    An image whose values are all 255 or below is already in the 8-bit range
    and is returned unchanged (this includes a float image with values from 0
    to 1). So is an image in any other mode.
    """
    if image.mode not in _WIDE_GREY_MODES:
        return image
    values = np.asarray(image)
    value_range = _finite_range(values)
    if value_range is None:
        return image
    low, high = value_range
    if high <= 255:
        return image
    black = min(low, 0.0)
    scale = 255.0 / (high - black)
    scaled = np.empty(values.shape, dtype=np.uint8)
    for first_row in range(0, values.shape[0], _STRIP_ROWS):
        # float64 holds every 32-bit integer exactly.
        strip = values[first_row : first_row + _STRIP_ROWS].astype(np.float64)
        strip -= black
        strip *= scale
        # A pixel that is not a number becomes black; an infinite one becomes
        # black or white.
        np.nan_to_num(strip, copy=False, nan=0.0, posinf=255.0, neginf=0.0)
        np.rint(strip, out=strip)
        np.clip(strip, 0.0, 255.0, out=strip)
        scaled[first_row : first_row + _STRIP_ROWS] = strip
    return Image.fromarray(scaled)


def image_to_base64(image: Image.Image, max_dim: int = MAX_IMAGE_DIM) -> str:
    """Convert a PIL image to a base64-encoded JPEG string, resizing if needed.

    16-bit, 32-bit and float greyscale images are scaled into the 8-bit range
    first (see :func:`_wide_grey_to_8bit`). Transparent images are composited
    onto a white background so transparent scans do not turn black in JPEG.
    """
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        image = bg
    elif image.mode != "RGB":
        image = _wide_grey_to_8bit(image).convert("RGB")
    if max(image.size) > max_dim:
        ratio = max_dim / max(image.size)
        new_size = (max(1, int(image.width * ratio)), max(1, int(image.height * ratio)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# --- Comparison ---


@dataclass
class Comparison:
    """A single pairwise comparison to evaluate."""

    sample_idx: int
    model_a: str
    model_b: str
    col_a: str
    col_b: str
    swapped: bool
    messages: list[dict[str, Any]]
    text_a: str = ""
    text_b: str = ""
    # Pre-decided verdict for pairs that never reach a judge (identical
    # outputs → auto-tie). ``None`` means the judge must score this pair.
    auto_result: dict[str, str] | None = None
    truncated_a: bool = False
    truncated_b: bool = False

    def __repr__(self) -> str:
        return (
            f"Comparison(sample_idx={self.sample_idx!r}, model_a={self.model_a!r}, "
            f"model_b={self.model_b!r}, swapped={self.swapped!r})"
        )


def build_prompt(
    text_a: str,
    text_b: str,
    swapped: bool,
    prompt_template: str = CRITERIA_PROFILES[DEFAULT_CRITERIA],
    max_len: int = MAX_OCR_TEXT_LENGTH,
    normalize: bool = True,
) -> tuple[str, bool, bool, bool]:
    """Build the selected criteria prompt, normalization, cap, and position swap.

    ``prompt_template`` supplies the judge rubric. When ``normalize`` is true,
    HTML is flattened before the character cap so markup verbosity cannot consume
    the content budget. When the template wraps outputs in ``<output_a>`` /
    ``<output_b>`` XML tags, literal opening, closing, malformed, and unclosed
    delimiter tags inside capped OCR text are escaped right before substitution
    so document text (including any prefix exposed by a cap cut) cannot break
    out of the XML output blocks while truncation stats stay aligned with
    ``audit`` / ``screen``. Truncation is disclosed in harness voice outside
    the OCR output text. Returned truncation flags always refer to the original
    A/B order.
    """
    norm_a = normalize_for_judge(text_a) if normalize else text_a
    norm_b = normalize_for_judge(text_b) if normalize else text_b
    a, trunc_a = _apply_cap(norm_a, max_len)
    b, trunc_b = _apply_cap(norm_b, max_len)
    # Map original-order truncation to judge-visible positions for the note.
    disp_a_truncated, disp_b_truncated = (trunc_b, trunc_a) if swapped else (trunc_a, trunc_b)
    if swapped:
        a, b = b, a
    # Insert any truncation notes into the template BEFORE substituting OCR
    # text so document content matching the JSON anchor cannot hijack placement.
    template = prompt_template
    notes = []
    if disp_a_truncated:
        notes.append(_truncation_note("A"))
    if disp_b_truncated:
        notes.append(_truncation_note("B"))
    if notes:
        note_block = "\n".join(notes) + "\n\n"
        if _JSON_INSTRUCTION_ANCHOR in template:
            template = template.replace(
                _JSON_INSTRUCTION_ANCHOR, note_block + _JSON_INSTRUCTION_ANCHOR, 1
            )
        else:
            # Custom criteria templates need not use the built-in JSON wording;
            # appending still keeps the harness note outside both OCR values.
            template = f"{template.rstrip()}\n\n{note_block.rstrip()}"

    if _XML_DELIM_RE.search(prompt_template):
        a = _escape_xml_delimiters(a)
        b = _escape_xml_delimiters(b)
    prompt = template.format(ocr_text_a=a, ocr_text_b=b)
    return prompt, swapped, trunc_a, trunc_b


def build_messages(image_b64: str, prompt: str) -> list[dict[str, Any]]:
    """Build chat messages for the judge (image + prompt)."""
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]


def _normalize_pair(a: str, b: str) -> tuple[str, str]:
    """Return a canonical (sorted) pair for symmetric lookup."""
    return (a, b) if a <= b else (b, a)


def sample_indices(dataset_len: int, max_samples: int | None = None, seed: int = 42) -> list[int]:
    """Return the evaluated sample: which rows are judged (cheap — no image loading).

    With ``max_samples`` below the dataset length, this is a seeded random sample.
    Otherwise it is every row, in dataset order.

    The page and OCR fingerprints hash rows in this order, and ``share`` recomputes
    it from the results metadata, so the output must stay the same for the same
    arguments. The order in which ``judge`` visits the rows is separate: see
    :func:`judging_order`.

    Args:
        dataset_len: Total number of rows in the dataset.
        max_samples: If set, randomly sample this many indices.
        seed: Random seed for reproducible sampling.

    Returns:
        List of integer indices into the dataset.
    """
    indices = list(range(dataset_len))
    if max_samples is not None and max_samples < len(indices):
        # A private generator gives the same sample as seeding the module-level
        # one, without changing the global random state for other callers.
        indices = random.Random(seed).sample(indices, max_samples)
    return indices


def judging_order(indices: list[int], seed: int = 42) -> list[int]:
    """Return ``indices`` in a seeded random order for judging.

    ``judge`` visits the sample in this order. A ``--max-comparisons`` budget or
    adaptive stopping can end a run before every row is visited, and datasets are
    often sorted (by collection, decade or document). In dataset order, an early
    stop would leave out whole groups. In a random order, the judged rows are a
    random subset of the sample.

    The sample itself, and so the fingerprints, does not change.

    The shuffle uses its own random stream, derived from ``seed``. Reusing the
    stream that drew the sample would correlate the two: in a 2-page sample of
    128 sorted rows, the first page visited would fall in the upper half 75% of
    the time, not 50%.
    """
    order = list(indices)
    random.Random(f"judging-order:{seed}").shuffle(order)
    return order


def display_swapped(seed: int, sample_idx: int, model_a: str, model_b: str) -> bool:
    """Whether the judge sees ``model_b``'s output first (as "Output A").

    A judge can favour one position, so each model must be shown first on about
    half of the pages of each pair. Each comparison is an independent even
    choice: the split is even in expectation, not forced to be exact.

    The order of one comparison depends only on the seed, the page and the two
    model names. It does not depend on which other comparisons are built in the
    same call, so a run that builds the grid in batches, or resumes, shows
    every comparison the same way round as a run that builds it in one pass.

    The model names are sorted first: the same pair on the same page gets the
    same model first whatever the column order.
    """
    first, second = _normalize_pair(model_a, model_b)
    key = json.dumps(["display-order", int(seed), int(sample_idx), first, second])
    shown_first = first if hashlib.sha256(key.encode()).digest()[0] % 2 == 0 else second
    return shown_first != model_a


def build_comparisons(
    dataset: Any,
    ocr_columns: dict[str, str],
    max_samples: int | None = None,
    seed: int = 42,
    skip_samples: dict[tuple[str, str], set[int]] | None = None,
    indices: list[int] | None = None,
    min_chars: int = DEFAULT_MIN_CHARS,
    prompt_template: str = CRITERIA_PROFILES[DEFAULT_CRITERIA],
    max_ocr_text_len: int = MAX_OCR_TEXT_LENGTH,
    judge_image_dim: int = MAX_IMAGE_DIM,
    normalize: bool = True,
    both_orders: bool = True,
    skip_orders: dict[tuple[str, str, int], set[str]] | None = None,
) -> list[Comparison]:
    """Build pairwise comparison prompts from a dataset.

    Args:
        dataset: HF dataset with an "image" column and OCR output columns.
        ocr_columns: Mapping of column_name -> model_name.
        max_samples: If set, randomly sample this many rows. Ignored when
            ``indices`` is provided.
        seed: Random seed for sampling and for the display order of each
            comparison when ``both_orders=False`` (see :func:`display_swapped`).
        skip_samples: Maps a (model_a, model_b) pair to the set of sample
            indices already judged for that pair; those exact (pair, sample)
            combinations are excluded. Pairs are normalized so (a, b) and
            (b, a) match. This is (pair, sample)-level, not pair-level: a pair
            judged on only some samples is still built for the rest, so a
            resumed run tops up partially-judged pairs. If None, nothing is
            skipped.
        indices: Explicit row indices to use. When provided, ``max_samples``
            and ``seed`` are not used for index selection (seed is still used
            for single-order display randomization).
        min_chars: Skip a pair when BOTH outputs are shorter than this (after
            HTML normalization when ``normalize=True``, and stripping) — neither
            model produced meaningful text. Set to 0 to disable the filter.
        prompt_template: Criteria profile template (see ``CRITERIA_PROFILES``)
            used to build each comparison prompt.
        max_ocr_text_len: Per-output character cap applied after HTML
            normalization when building each prompt.
        judge_image_dim: Longer-side pixel cap for the judge image.
        normalize: When True (default), flatten HTML to bare content before
            min-char filtering, auto-tie checks, and the length cap. When False,
            use raw text as-is.
        both_orders: When True (default), build two ``Comparison`` items for
            every non-skipped, non-auto-tie pair: ``swapped=False``
            (``shown_first="A"``) followed by ``swapped=True``
            (``shown_first="B"``). Identical-output auto-ties still emit a
            single row. When False, build a single seeded order per pair.
        skip_orders: Maps ``(model_a, model_b, sample_idx)`` (order-independent
            in the model pair) to the set of already-completed first-shown model
            names (or ``""`` when an auto-tie or whole pair is already done).
            Used on resume to skip already-judged presentation orders and top up
            only missing orders.

    Returns:
        List of Comparison objects. Pairs needing a judge carry pre-built chat
        messages; identical-output pairs carry ``auto_result`` (an auto-tie)
        and empty messages, and never reach the judge.
    """
    col_names = list(ocr_columns.keys())
    model_names = list(ocr_columns.values())
    # Comparisons, display order and ratings are keyed by model name. Two
    # columns with one name cannot be told apart (the dataset loaders rename
    # such columns before they get here).
    if len(set(model_names)) != len(model_names):
        repeated = sorted({name for name in model_names if model_names.count(name) > 1})
        raise ValueError(f"Two OCR columns have the same model name: {', '.join(repeated)}")
    pairs = list(combinations(range(len(col_names)), 2))

    # Normalize skip maps for symmetric (order-independent) pair lookup.
    normalized_skip: dict[tuple[str, str], set[int]] = {}
    if skip_samples:
        for (a, b), sample_ids in skip_samples.items():
            normalized_skip.setdefault(_normalize_pair(a, b), set()).update(sample_ids)

    normalized_skip_orders: dict[tuple[str, str, int], set[str]] = {}
    if skip_orders:
        for (a, b, sample_idx), done in skip_orders.items():
            p0, p1 = _normalize_pair(a, b)
            normalized_skip_orders.setdefault((p0, p1, sample_idx), set()).update(done)

    if indices is None:
        indices = sample_indices(len(dataset), max_samples, seed)

    comparisons: list[Comparison] = []

    # Pre-fetch text columns to avoid triggering image decode per row.
    # HF Dataset supports column access (dataset["col"]), plain lists don't.
    text_cols_data: dict[str, list] | None = None
    if hasattr(dataset, "column_names"):
        text_cols_data = {col: dataset[col] for col in col_names}

    for idx in indices:
        # Which pairs (and presentation orders) still need work for THIS sample.
        needed_pairs: list[tuple[int, int, list[bool], bool]] = []
        for i, j in pairs:
            p0, p1 = _normalize_pair(model_names[i], model_names[j])
            if idx in normalized_skip.get((p0, p1), ()):
                continue
            done_orders = normalized_skip_orders.get((p0, p1, idx), ())
            if "" in done_orders:
                continue
            if both_orders:
                candidates = [False, True]
            else:
                candidates = [display_swapped(seed, idx, model_names[i], model_names[j])]
            orders = [
                swapped
                for swapped in candidates
                if (model_names[j] if swapped else model_names[i]) not in done_orders
            ]
            if orders:
                needed_pairs.append((i, j, orders, bool(done_orders)))
        if not needed_pairs:
            continue  # Skip image encoding entirely

        # Fetch text once per row (avoids re-decoding the image on list-backed
        # datasets that key the row dict lazily). A cell that is not a string
        # is read as an empty output (see ocr_text).
        if text_cols_data is not None:
            texts = {col: ocr_text(text_cols_data[col][idx]) for col in col_names}
        else:
            row = dataset[idx]
            texts = {col: ocr_text(row[col]) for col in col_names}

        # Normalize once per column when normalize=True so min_chars, auto-tie,
        # and build_prompt all see the exact same normalized content.
        judged_texts = (
            {col: normalize_for_judge(val) for col, val in texts.items()} if normalize else texts
        )

        # Classify each pair before touching the image. Each entry is
        # (i, j, orders, raw_a, raw_b, judged_a, judged_b, auto_result).
        valid_pairs: list[
            tuple[int, int, list[bool], str, str, str, str, dict[str, str] | None]
        ] = []
        for i, j, orders, has_existing_order in needed_pairs:
            text_a = texts[col_names[i]]
            text_b = texts[col_names[j]]
            # A sentinel side is a failed output, not a transcription — exclude
            # the pair so an error string never competes (issue #46). Sentinels
            # are counted per model separately (integrity.compute_model_stats).
            if is_sentinel(text_a) or is_sentinel(text_b):
                continue
            judged_a = judged_texts[col_names[i]]
            judged_b = judged_texts[col_names[j]]
            stripped_a, stripped_b = judged_a.strip(), judged_b.strip()
            # Neither model produced meaningful text — a wasted judge call.
            if len(stripped_a) < min_chars and len(stripped_b) < min_chars:
                continue
            # Identical content is an unambiguous tie — record once without judging.
            if stripped_a == stripped_b:
                if not has_existing_order:
                    valid_pairs.append(
                        (i, j, orders, text_a, text_b, judged_a, judged_b, _AUTO_TIE_RESULT.copy())
                    )
            else:
                valid_pairs.append((i, j, orders, text_a, text_b, judged_a, judged_b, None))

        if not valid_pairs:
            continue

        # Only decode/encode the image if at least one pair needs the judge;
        # rows whose pairs are all auto-ties skip the image entirely.
        needs_judge = any(auto is None for (_, _, _, _, _, _, _, auto) in valid_pairs)
        image_b64 = (
            image_to_base64(dataset[idx]["image"], max_dim=judge_image_dim) if needs_judge else ""
        )

        for i, j, orders, text_a, text_b, judged_a, judged_b, auto in valid_pairs:
            if auto is not None:
                comparisons.append(
                    Comparison(
                        sample_idx=idx,
                        model_a=model_names[i],
                        model_b=model_names[j],
                        col_a=col_names[i],
                        col_b=col_names[j],
                        swapped=False,
                        messages=[],
                        text_a=text_a,
                        text_b=text_b,
                        auto_result=auto,
                    )
                )
                continue

            for swapped in orders:
                prompt, swapped, trunc_a, trunc_b = build_prompt(
                    judged_a,
                    judged_b,
                    swapped,
                    prompt_template=prompt_template,
                    max_len=max_ocr_text_len,
                    normalize=False,  # already normalized above when normalize=True
                )
                messages = build_messages(image_b64, prompt)

                comparisons.append(
                    Comparison(
                        sample_idx=idx,
                        model_a=model_names[i],
                        model_b=model_names[j],
                        col_a=col_names[i],
                        col_b=col_names[j],
                        swapped=swapped,
                        messages=messages,
                        text_a=text_a,
                        text_b=text_b,
                        truncated_a=trunc_a,
                        truncated_b=trunc_b,
                    )
                )

    return comparisons


# --- Output parsing ---

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_BARE_END_THINK_RE = re.compile(r"^.*</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"^\s*<think>.*$", re.IGNORECASE | re.DOTALL)
_FENCED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```", re.DOTALL)


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    """Parse a JSON object directly, from a markdown fence, or embedded in prose."""
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    fence = _FENCED_BLOCK_RE.search(text)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    pos = 0
    candidate: dict[str, Any] | None = None
    while (start := text.find("{", pos)) != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            if "winner" in obj:
                return obj
            if candidate is None:
                candidate = obj
        pos = end
    return candidate


def parse_judge_output(text: str) -> dict[str, str]:
    """Parse judge JSON output, handling thinking blocks, fences, and surrounding prose.

    Returns dict with "winner" and "reason" keys, or empty dict on failure.
    """
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    # If cleaned is not already a standalone JSON object, handle two reasoning-
    # model edge cases without clobbering literal "<think>"/"</think>" inside a
    # JSON reason: (1) prompt-prefilled thinking that emits only a closing
    # "</think>", and (2) truncated thinking that starts with "<think>" and
    # never closes.
    try:
        direct = json.loads(cleaned) if cleaned else None
    except json.JSONDecodeError:
        direct = None
    if not isinstance(direct, dict):
        cleaned = _BARE_END_THINK_RE.sub("", cleaned)
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
    if not cleaned:
        logger.warning("Failed to parse judge output (empty after cleanup, len=%d)", len(text))
        return {}
    result = _extract_json_dict(cleaned)
    if result is None:
        logger.warning("Failed to parse judge output (no JSON object found, len=%d)", len(cleaned))
        return {}
    winner = result.get("winner")
    if not isinstance(winner, str):
        logger.warning("Judge output has non-string winner (type=%s)", type(winner).__name__)
        return {}
    winner = winner.upper().strip()
    if winner == "TIE":
        winner = "tie"
    if winner not in ("A", "B", "tie"):
        logger.warning("Judge output has invalid winner (len=%d)", len(winner))
        return {}
    reason = result.get("reason", "")
    if not isinstance(reason, str):
        reason = json.dumps(reason)
    return {"winner": winner, "reason": reason}
