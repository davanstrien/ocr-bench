"""Free checks on OCR outputs before a paid judge run (``ocr-bench audit --screen``).

Each check compares one model's output on a page with the other models' outputs
on the same page. No judge and no ground truth are used. The checks find outputs
that a judge would score low anyway, so a weak model can be found, and dropped,
before the judge run:

- **loop**: the end of the output repeats itself (generation ran on to the token
  limit), the end of the output counts up (``- 1``, ``- 2``, ``- 3``, …), or one
  non-space character repeats 200 or more times;
- **long**: the output is more than five times as long as the median of the
  other models' outputs on the page;
- **text on a blank page**: most outputs on the page have almost no text, and
  this model outputs 100 or more characters;
- **empty on a text page**: most outputs on the page have 200 or more
  characters, and this model outputs almost nothing;
- **peer agreement**: how similar the output is to the other models' outputs
  (median normalised Levenshtein similarity). Loops are left out, so this score
  does not repeat the loop check.

These are signals, not verdicts. A model can transcribe faint text that the other
models leave out, and a page can have one correct model and several wrong ones.
The loop check measures how well the tail compresses. A counting list changes on
every line, so its tail does not compress; a second test finds a long run of
numbers that each count up by one, with the same text between them. A loop whose
text changes in other ways can still pass both tests. A real list of 50 or more
numbered items with the same text in each (``1 Ditto``, ``2 Ditto``, …, or folio
numbers with the same word between them) is also flagged as a counting loop; the
``--json`` report lists these rows under ``loop.counting_rows`` so that they can
be checked.
"""

from __future__ import annotations

import math
import re
import statistics
import zlib
from dataclasses import asdict, dataclass, field
from decimal import Decimal

from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from ocr_bench.judge import is_sentinel, normalize_for_judge, ocr_text

# A loop sits at the end of an output, so only the tail is compressed. Text
# shorter than LOOP_MIN_CHARS is too short to measure this way.
LOOP_TAIL_CHARS = 2000
LOOP_MIN_CHARS = 500
LOOP_TAIL_COMPRESSION = 0.15  # compressed size / original size of the tail
CHAR_RUN_LENGTH = 200
# One non-space character repeated CHAR_RUN_LENGTH times or more.
CHAR_RUN = re.compile(r"(\S)\1{" + str(CHAR_RUN_LENGTH - 1) + ",}")
# A counting list (``- 1``, ``- 2``, …) does not compress, because each line has
# a new number. The tail is a counting loop if it has COUNTING_RUN or more
# numbers in a row that each count up by one, with the same text between each
# number and the next. The same-text condition leaves out real numbered lists
# whose entries differ (a membership roll, a catalogue, numbered verse). In 2,230
# outputs from seven public ocr-bench collections, two of them full of numeric
# tables, the longest such run in a real transcription was 23 numbers. Counting
# loops had runs of 100 or more.
COUNTING_RUN = 50
NUMBER = re.compile(r"\d+(?:\.\d+)?")
# A digit string longer than this is not read as a number. It ends a counting
# run (and int()/Decimal() refuse or slow down on giant digit strings).
MAX_NUMBER_DIGITS = 9
_HORIZONTAL_SPACE = re.compile(r"[ \t]+")

LONG_RATIO = 5.0
# Floor for the others' median in the length ratio, so that a page where the
# others output a few characters does not flag every normal output as long.
LONG_MIN_PEER_CHARS = 50

NEAR_EMPTY_CHARS = 20  # the audit's "<20ch" threshold
TEXT_ON_BLANK_CHARS = 100
TEXT_PAGE_CHARS = 200

# Peer similarity cost grows with text length; loops are flagged on their own.
PEER_MAX_CHARS = 20_000

# The page checks need outputs from at least this many models on the page.
MIN_MODELS = 3

# The suggested --max-ocr-text-len is rounded up to a multiple of this.
CAP_STEP = 500

THRESHOLDS = {
    "loop_tail_chars": LOOP_TAIL_CHARS,
    "loop_min_chars": LOOP_MIN_CHARS,
    "loop_tail_compression": LOOP_TAIL_COMPRESSION,
    "char_run_length": CHAR_RUN_LENGTH,
    "counting_run": COUNTING_RUN,
    "long_ratio": LONG_RATIO,
    "long_min_peer_chars": LONG_MIN_PEER_CHARS,
    "near_empty_chars": NEAR_EMPTY_CHARS,
    "text_on_blank_chars": TEXT_ON_BLANK_CHARS,
    "text_page_chars": TEXT_PAGE_CHARS,
    "peer_max_chars": PEER_MAX_CHARS,
    "min_models": MIN_MODELS,
    "cap_step": CAP_STEP,
}


def visible_chars(text: str) -> int:
    """Count the characters that are not whitespace."""
    return len("".join(text.split()))


def _compression_ratio(text: str) -> float:
    # Collapse horizontal padding so legitimate fixed-width Markdown tables do
    # not compress like repetitive text loops.
    data = _HORIZONTAL_SPACE.sub(" ", text).encode()
    if not data:
        return 1.0
    return len(zlib.compress(data, 9)) / len(data)


def _gap_text(text: str) -> str:
    """The text between two numbers, with runs of whitespace collapsed and the ends stripped."""
    return " ".join(text.split())


def longest_counting_run(text: str) -> int:
    """Return the length of the longest monotonic constant-step number run with the same gap.

    Numbers are integer or decimal tokens (``\\d+(?:\\.\\d+)?``) read from left
    to right. In a run, consecutive numbers change by the same non-zero step
    (for example ``+1``, ``+10``, ``+0.5``, or ``-1``) and the text between each
    number and the next (the gap) is the same after whitespace is collapsed. So
    ``- 7\\n- 8\\n- 9``, ``1.0\\n2.0\\n3.0``, ``- 10\\n- 20\\n- 30``, and
    ``1000\\n999\\n998`` are runs of 3, while ``7. Abbott\\n8. Baker\\n9. Carter``
    has different gaps. A number with more than MAX_NUMBER_DIGITS digits ends the
    run.
    """
    longest = 0
    run = 0
    step: Decimal | None = None
    gap: str | None = None  # the gap of the current run, once it has two numbers
    previous: Decimal | None = None
    previous_end = 0
    for match in NUMBER.finditer(text):
        token = match.group()
        if len(token) > MAX_NUMBER_DIGITS + (1 if "." in token else 0):
            run = 0
            step = None
            gap = None
            previous = None
            continue
        number = Decimal(token)
        this_gap = _gap_text(text[previous_end : match.start()])
        diff = number - previous if previous is not None else None
        if diff is not None and diff != 0:
            if run >= 2 and diff == step and this_gap == gap:
                run += 1
            else:
                # Constant step or gap changed: a new run starts at the number before.
                run = 2
                step = diff
                gap = this_gap
        else:
            run = 1
            step = None
            gap = None
        previous = number
        previous_end = match.end()
        longest = max(longest, run)
    return longest


def loop_kind(text: str) -> str | None:
    """Return ``"repeat"``, ``"counting"`` or ``"char run"`` if the text looks like a loop.

    Returns None if it does not. The first two tests need an output of at least
    LOOP_MIN_CHARS characters and look at its last LOOP_TAIL_CHARS characters:

    - ``repeat``: the tail compresses to less than LOOP_TAIL_COMPRESSION of its size;
    - ``counting``: the tail has COUNTING_RUN or more numbers in a row that each
      count up by one, with the same text between them (see
      :func:`longest_counting_run`).

    ``char run``: one non-space character repeats CHAR_RUN_LENGTH times or more.
    """
    if len(text) >= LOOP_MIN_CHARS:
        tail = text[-LOOP_TAIL_CHARS:]
        if _compression_ratio(tail) < LOOP_TAIL_COMPRESSION:
            return "repeat"
        if longest_counting_run(tail) >= COUNTING_RUN:
            return "counting"
    if CHAR_RUN.search(text):
        return "char run"
    return None


def _peer_text(text: str) -> str:
    """Text for the peer similarity: case-folded, whitespace collapsed, capped."""
    return " ".join(text[: PEER_MAX_CHARS * 2].casefold().split())[:PEER_MAX_CHARS]


@dataclass
class FlaggedOutput:
    """One output that at least one check flagged, with the evidence."""

    row: int  # 0-based dataset row
    checks: list[str]  # "loop", "long", "text_on_blank", "empty_on_text"
    length: int  # characters of judge input (what --max-ocr-text-len caps)
    visible: int  # characters that are not whitespace
    others_median_visible: float | None  # None when the page checks did not run
    loop_kind: str | None = None


@dataclass
class ModelScreen:
    """Screen results for one model. Row numbers are 0-based dataset rows."""

    name: str  # config or column name
    model: str
    pages: int = 0  # rows with an output that is not an error sentinel
    checked_pages: int = 0  # of those, rows with outputs from MIN_MODELS or more models
    loop_rows: list[int] = field(default_factory=list)
    counting_rows: list[int] = field(default_factory=list)  # loops found by the counting test
    char_run_rows: list[int] = field(default_factory=list)  # loops found by CHAR_RUN only
    long_rows: list[int] = field(default_factory=list)
    blank_pages: int = 0  # checked rows where most outputs have almost no text
    text_on_blank_rows: list[int] = field(default_factory=list)
    text_pages: int = 0  # checked rows where most outputs have TEXT_PAGE_CHARS or more
    empty_on_text_rows: list[int] = field(default_factory=list)
    peer_pages: int = 0  # rows with a peer similarity (the output is not a loop)
    peer_agreement: float | None = None  # mean over rows of the median similarity
    flagged: list[FlaggedOutput] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "model": self.model,
            "pages": self.pages,
            "checked_pages": self.checked_pages,
            "loop": {
                "count": len(self.loop_rows),
                "pages": self.pages,
                "rows": self.loop_rows,
                "counting_rows": self.counting_rows,
                "char_run_rows": self.char_run_rows,
            },
            "long": {
                "count": len(self.long_rows),
                "pages": self.checked_pages,
                "rows": self.long_rows,
            },
            "text_on_blank": {
                "count": len(self.text_on_blank_rows),
                "pages": self.blank_pages,
                "rows": self.text_on_blank_rows,
            },
            "empty_on_text": {
                "count": len(self.empty_on_text_rows),
                "pages": self.text_pages,
                "rows": self.empty_on_text_rows,
            },
            "peer_agreement": self.peer_agreement,
            "peer_pages": self.peer_pages,
            "flagged": [asdict(f) for f in self.flagged],
        }


@dataclass
class ScreenReport:
    """Screen results for all models, plus a text-cap suggestion."""

    models: list[ModelScreen]
    rows: int
    max_ocr_text_len: int
    # Judge-input lengths of the outputs that no check flagged.
    unflagged_outputs: int = 0
    unflagged_median: int = 0
    unflagged_p95: int = 0
    longest_unflagged: int = 0
    unflagged_over_cap: int = 0  # unflagged outputs that the current cap truncates

    @property
    def suggested_max_ocr_text_len(self) -> int | None:
        """A cap that fits 95% of unflagged outputs, or None if the current cap does."""
        if self.unflagged_p95 <= self.max_ocr_text_len:
            return None
        return math.ceil(self.unflagged_p95 / CAP_STEP) * CAP_STEP

    def to_dict(self) -> dict:
        return {
            "rows": self.rows,
            "thresholds": dict(THRESHOLDS),
            "max_ocr_text_len": self.max_ocr_text_len,
            "unflagged_outputs": self.unflagged_outputs,
            "unflagged_median": self.unflagged_median,
            "unflagged_p95": self.unflagged_p95,
            "longest_unflagged": self.longest_unflagged,
            "unflagged_over_cap": self.unflagged_over_cap,
            "suggested_max_ocr_text_len": self.suggested_max_ocr_text_len,
            "models": [m.to_dict() for m in self.models],
        }


def _p95(values: list[int]) -> int:
    if len(values) < 2:
        return values[0] if values else 0
    return round(statistics.quantiles(values, n=20, method="inclusive")[-1])


def screen_outputs(
    texts: dict[str, list],
    models: dict[str, str],
    max_ocr_text_len: int,
    normalize: bool = True,
) -> ScreenReport:
    """Run the screen checks over row-aligned outputs.

    ``texts`` maps a config or column name to its outputs, one per row, in the
    same row order for every name. ``models`` maps the same names to model
    labels. Text is measured as the judge sees it: after HTML normalisation
    when ``normalize`` is true. Error sentinels are left out of every check,
    for the model itself and as a peer.
    """
    names = list(texts)
    if len(names) < MIN_MODELS:
        raise ValueError(f"the screen needs at least {MIN_MODELS} models, got {len(names)}")
    row_counts = {len(values) for values in texts.values()}
    if len(row_counts) != 1:
        raise ValueError("the screen needs the same number of rows for every model")
    n_rows = row_counts.pop()

    prepared: dict[str, list[str | None]] = {}
    for name in names:
        column: list[str | None] = []
        for value in texts[name]:
            raw = ocr_text(value)  # a value that is not a string counts as empty
            if is_sentinel(raw):
                column.append(None)
            else:
                column.append(normalize_for_judge(raw) if normalize else raw)
        prepared[name] = column

    results = {name: ModelScreen(name=name, model=models.get(name, name)) for name in names}
    peer_scores: dict[str, list[float]] = {name: [] for name in names}
    lengths: list[int] = []  # judge-input lengths of unflagged outputs

    for row in range(n_rows):
        page: dict[str, str] = {}
        for name in names:
            text = prepared[name][row]
            if text is not None:
                page[name] = text
        page_names = list(page)
        visible = {name: visible_chars(page[name]) for name in page_names}
        loops = {name: loop_kind(page[name]) for name in page_names}

        # Page checks: is this a blank page or a text page?
        checked = len(page_names) >= MIN_MODELS
        blank_page = False
        text_page = False
        if checked:
            near_empty = sum(1 for name in page_names if visible[name] < NEAR_EMPTY_CHARS)
            with_text = sum(
                1 for name in page_names if loops[name] is None and visible[name] >= TEXT_PAGE_CHARS
            )
            blank_page = near_empty * 2 > len(page_names)
            text_page = with_text * 2 > len(page_names)

        # Peer similarity among the outputs that are not loops.
        similarity: dict[str, float] = {}
        peer_names = [name for name in page_names if loops[name] is None]
        if len(peer_names) >= MIN_MODELS:
            docs = [_peer_text(page[name]) for name in peer_names]
            matrix = cdist(docs, docs, scorer=Levenshtein.normalized_similarity, workers=1)
            for i, name in enumerate(peer_names):
                scores = [float(matrix[i][j]) for j in range(len(peer_names)) if j != i]
                similarity[name] = statistics.median(scores)

        for name in page_names:
            text = page[name]
            result = results[name]
            result.pages += 1
            checks: list[str] = []
            kind = loops[name]
            if kind is not None:
                checks.append("loop")
                result.loop_rows.append(row)
                if kind == "counting":
                    result.counting_rows.append(row)
                if kind == "char run":
                    result.char_run_rows.append(row)

            others_median: float | None = None
            if checked:
                result.checked_pages += 1
                other_non_loop = [
                    visible[other] for other in page_names if other != name and loops[other] is None
                ]
                if other_non_loop:
                    others_median = statistics.median(other_non_loop)
                    if visible[name] > LONG_RATIO * max(others_median, LONG_MIN_PEER_CHARS):
                        checks.append("long")
                        result.long_rows.append(row)
                if blank_page:
                    result.blank_pages += 1
                    if visible[name] >= TEXT_ON_BLANK_CHARS:
                        checks.append("text_on_blank")
                        result.text_on_blank_rows.append(row)
                if text_page:
                    result.text_pages += 1
                    if visible[name] < NEAR_EMPTY_CHARS:
                        checks.append("empty_on_text")
                        result.empty_on_text_rows.append(row)

            if name in similarity:
                peer_scores[name].append(similarity[name])

            if checks:
                result.flagged.append(
                    FlaggedOutput(
                        row=row,
                        checks=checks,
                        length=len(text),
                        visible=visible[name],
                        others_median_visible=others_median,
                        loop_kind=kind,
                    )
                )
            else:
                lengths.append(len(text))

    for name, scores in peer_scores.items():
        if scores:
            results[name].peer_pages = len(scores)
            results[name].peer_agreement = statistics.fmean(scores)

    return ScreenReport(
        models=[results[name] for name in names],
        rows=n_rows,
        max_ocr_text_len=max_ocr_text_len,
        unflagged_outputs=len(lengths),
        unflagged_median=round(statistics.median(lengths)) if lengths else 0,
        unflagged_p95=_p95(lengths),
        longest_unflagged=max(lengths, default=0),
        unflagged_over_cap=sum(1 for length in lengths if length > max_ocr_text_len),
    )
