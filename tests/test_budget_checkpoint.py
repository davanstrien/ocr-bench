"""Tests for --max-comparisons budget and --checkpoint-every checkpointing.

These drive ``cli.cmd_judge`` end-to-end with a fake dataset + fake judge and
mocked Hub publish/checkpoint, so they exercise the real budget-trim, chunked
checkpoint, and resume-skip control flow without any network I/O.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from unittest.mock import patch

import pytest
from datasets import Dataset
from PIL import Image

from ocr_bench import cli
from ocr_bench.cli import build_parser
from ocr_bench.elo import ComparisonResult
from ocr_bench.judge import CRITERIA_PROFILES, _normalize_pair, prompt_hash
from ocr_bench.publish import build_metadata_row


class FakeDataset:
    """Minimal stand-in for an HF Dataset: image column + OCR text columns."""

    def __init__(self, n: int, columns: dict[str, list[str]]):
        self._n = n
        self._columns = columns
        self._img = Image.new("RGB", (8, 8), "white")
        # cmd_judge requires the same stable identity real HF Datasets expose.
        self._fingerprint = f"fake-{n}-{'-'.join(columns)}"

    def __len__(self) -> int:
        return self._n

    @property
    def column_names(self) -> list[str]:
        return [*self._columns, "image"]

    features: dict = {}

    def select_columns(self, _columns: list[str]):
        return self

    def select(self, indices: list[int]):
        return FakeDataset(
            len(indices),
            {column: [values[i] for i in indices] for column, values in self._columns.items()},
        )

    def __getitem__(self, key):
        if isinstance(key, str):
            if key == "image":
                return [self._img] * self._n
            return self._columns[key]
        row = {c: self._columns[c][key] for c in self._columns}
        row["image"] = self._img
        return row


class FakeJudge:
    """Judge backend recording how many comparisons (and which pairs) it saw."""

    def __init__(self, name: str = "fake-judge", winner: str = "A"):
        self.name = name
        self.winner = winner
        self.judged = 0
        self.pairs_seen: list[tuple[str, str]] = []
        self.pair_samples: set[tuple[tuple[str, str], int]] = set()

    def judge(self, comparisons):
        self.judged += len(comparisons)
        for comp in comparisons:
            pair = _normalize_pair(comp.model_a, comp.model_b)
            self.pairs_seen.append(pair)
            self.pair_samples.add((pair, comp.sample_idx))
        return [{"winner": self.winner, "reason": "r"} for _ in comparisons]


def make_ds(n: int = 10, models: tuple[str, ...] = ("a", "b", "c")):
    """Build a FakeDataset with `n` rows and one text column per model.

    Text is kept well above the default ``--min-chars`` threshold and distinct
    per (model, sample) so every pair is judged — these tests exercise budget /
    checkpoint / resume mechanics, not the blank-pair or auto-tie filters.
    """
    cols = {
        f"col_{m}": [f"OCR transcription output for model {m}, sample {i}" for i in range(n)]
        for m in models
    }
    ocr_columns = {f"col_{m}": f"model-{m}" for m in models}
    return FakeDataset(n, cols), ocr_columns


def _run_judge(
    argv_extra: list[str],
    ds: FakeDataset,
    ocr_columns: dict[str, str],
    *,
    existing: list[ComparisonResult] | None = None,
    judge: FakeJudge | None = None,
    checkpoint_side_effect=None,
    stamp_existing_provenance: bool = True,
    checkpoint_resume: bool = False,
    existing_meta_override: list[dict] | None = None,
    config_datasets: dict[str, Dataset] | None = None,
):
    """Run cmd_judge with dataset load, judge, and Hub calls patched out."""
    judge = judge or FakeJudge()
    argv = [
        "judge",
        "user/ds",
        "--configs" if config_datasets is not None else "--columns",
        *(config_datasets if config_datasets is not None else ocr_columns),
        "--save-results",
        "user/results",
        *argv_extra,
    ]
    args = build_parser().parse_args(argv)
    if existing and stamp_existing_provenance:
        model_to_column = {model: column for column, model in ocr_columns.items()}
        for result in existing:
            if result.model_a in model_to_column and result.model_b in model_to_column:
                result.col_a = result.col_a or model_to_column[result.model_a]
                result.col_b = result.col_b or model_to_column[result.model_b]
            result.provenance_hash = result.provenance_hash or "matching-test-provenance"
    existing_meta = []
    if existing and not checkpoint_resume:
        existing_meta = [
            {
                "criteria": "default",
                "prompt_hash": prompt_hash(CRITERIA_PROFILES["default"]),
                "judge_text_mode": "normalized",
                "max_ocr_text_len": 8000,
                "judge_image_dim": 1536,
            }
        ]
    if existing_meta_override is not None:
        existing_meta = existing_meta_override
    provenance_patch = (
        patch.object(
            cli,
            "evaluation_provenance_hash",
            return_value="matching-test-provenance",
        )
        if stamp_existing_provenance
        else nullcontext()
    )

    with (
        patch.object(cli, "load_flat_dataset", return_value=(ds, ocr_columns)),
        patch(
            "ocr_bench.dataset.load_dataset",
            side_effect=lambda path, name, **kwargs: config_datasets[name],
        )
        if config_datasets is not None
        else nullcontext(),
        patch.object(cli, "parse_judge_spec", return_value=judge),
        patch.object(cli, "load_existing_comparisons", return_value=existing or []),
        patch.object(cli, "load_existing_metadata", return_value=existing_meta),
        provenance_patch,
        patch.object(cli, "publish_results") as m_publish,
        patch.object(cli, "publish_checkpoint") as m_checkpoint,
    ):
        if checkpoint_side_effect is not None:
            m_checkpoint.side_effect = checkpoint_side_effect
        cli.cmd_judge(args)

    return judge, m_publish, m_checkpoint


def _published_metadata(m_publish):
    """Extract the EvalMetadata passed to publish_results (3rd positional arg)."""
    return m_publish.call_args.args[2]


class TestParserFlags:
    def test_max_comparisons_default_none(self):
        args = build_parser().parse_args(["judge", "user/ds"])
        assert args.max_comparisons is None

    def test_checkpoint_every_default_none_sentinel(self):
        # Parser leaves it None (unspecified); cmd_judge resolves to 500, or 0
        # under --full-rejudge.
        args = build_parser().parse_args(["judge", "user/ds"])
        assert args.checkpoint_every is None

    def test_flags_parse_explicitly(self):
        args = build_parser().parse_args(
            ["judge", "user/ds", "--max-comparisons", "100", "--checkpoint-every", "0"]
        )
        assert args.max_comparisons == 100
        assert args.checkpoint_every == 0


class TestArgValidators:
    @pytest.mark.parametrize("bad", ["0", "-1", "-100"])
    def test_max_comparisons_rejects_non_positive(self, bad):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["judge", "user/ds", "--max-comparisons", bad])

    @pytest.mark.parametrize("bad", ["-1", "-100"])
    def test_checkpoint_every_rejects_negative(self, bad):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["judge", "user/ds", "--checkpoint-every", bad])

    def test_checkpoint_every_zero_allowed(self):
        args = build_parser().parse_args(["judge", "user/ds", "--checkpoint-every", "0"])
        assert args.checkpoint_every == 0

    def test_max_comparisons_one_allowed(self):
        args = build_parser().parse_args(["judge", "user/ds", "--max-comparisons", "1"])
        assert args.max_comparisons == 1


class NameOrderJudge(FakeJudge):
    """A judge that always prefers the model whose name sorts first."""

    def judge(self, comparisons):
        outputs = super().judge(comparisons)
        for comp, output in zip(comparisons, outputs, strict=True):
            model_a_is_better = comp.model_a < comp.model_b
            # The verdict names the displayed position. With ``swapped``, the
            # judge saw model_b's output as "Output A".
            model_a_shown_as_a = not comp.swapped
            output["winner"] = "A" if model_a_is_better == model_a_shown_as_a else "B"
        return outputs


class TestBalancedRerun:
    """Balanced mode checks the stopping rule on the stored comparisons first."""

    FLAGS = ("--checkpoint-every", "0", "--single-order")

    @staticmethod
    def _stored_results(m_publish) -> list[ComparisonResult]:
        """The published comparisons, as a later run loads them."""
        return [
            ComparisonResult(
                sample_idx=row["sample_idx"],
                model_a=row["model_a"],
                model_b=row["model_b"],
                winner=row["winner"],
                shown_first=row.get("shown_first", ""),
                judge_model=row.get("judge_model", ""),
                finish_reason=row.get("finish_reason", ""),
            )
            for row in m_publish.call_args.args[1].comparison_log
        ]

    def _converged_board(self) -> list[ComparisonResult]:
        """Run three models to convergence: 2 of the 8 batches are enough."""
        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        judge, m_publish, _ = _run_judge([*self.FLAGS], ds, ocr, judge=NameOrderJudge())
        assert judge.judged == 30  # stopped by the rule, not at the end of the sample
        return self._stored_results(m_publish)

    def test_rerun_of_a_converged_board_makes_no_judge_call(self, capsys):
        existing = self._converged_board()
        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        capsys.readouterr()

        judge, m_publish, _ = _run_judge(
            [*self.FLAGS], ds, ocr, existing=existing, judge=NameOrderJudge()
        )

        assert judge.judged == 0
        out = " ".join(capsys.readouterr().out.split())  # undo console line wrapping
        assert "Existing comparisons already meet the adaptive stopping criteria." in out
        assert len(m_publish.call_args.args[1].comparison_log) == 30
        assert _published_metadata(m_publish).total_comparisons == 0

    def test_the_message_says_how_to_judge_more(self, capsys):
        existing = self._converged_board()
        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        capsys.readouterr()
        _run_judge([*self.FLAGS], ds, ocr, existing=existing, judge=NameOrderJudge())
        out = " ".join(capsys.readouterr().out.split())
        assert "To judge more pages anyway, run with --no-adaptive" in out

    def _published_row(self, m_publish) -> dict:
        """The metadata row a run published, as the next run loads it."""
        return build_metadata_row(_published_metadata(m_publish))

    # One batch of this board is 15 judge calls. The budgets include ones that
    # end at the end of a batch (3, 5, 15, 30), one that ends a comparison
    # before it (29), and 30, which is used up when the rule is met.
    @pytest.mark.parametrize("budget", [3, 4, 5, 7, 11, 14, 15, 29, 30])
    def test_runs_stopped_at_a_budget_stop_where_one_run_stops(self, budget):
        # One run with no budget meets the rule at the end of its second batch
        # (30 comparisons). Runs that each stop at a budget stop inside a
        # batch. The next run finishes that batch before it looks at the rule,
        # so the chain ends with the same 30 comparisons, not with fewer.
        one_run = self._converged_board()
        expected = sorted((r.sample_idx, r.model_a, r.model_b) for r in one_run)

        existing: list[ComparisonResult] = []
        meta_rows: list[dict] | None = None
        calls = []
        for _ in range(14):
            ds, ocr = make_ds(n=40, models=("a", "b", "c"))
            judge, m_publish, _ = _run_judge(
                [*self.FLAGS, "--max-comparisons", str(budget)],
                ds,
                ocr,
                existing=existing,
                judge=NameOrderJudge(),
                existing_meta_override=meta_rows,
            )
            calls.append(judge.judged)
            existing = self._stored_results(m_publish)
            meta_rows = [*(meta_rows or []), self._published_row(m_publish)]
            if judge.judged == 0:
                break
        assert calls[-1] == 0  # the last run found the rule met and judged nothing
        assert sum(calls) == 30, calls
        assert sorted((r.sample_idx, r.model_a, r.model_b) for r in existing) == expected

    def test_a_run_stopped_inside_a_batch_is_finished_before_the_rule_is_checked(self):
        # A Job killed after a checkpoint leaves comparisons that end inside a
        # batch, and no metadata row for that run. One comparison of the second
        # batch is missing: the run judges it, then stops at the end of the batch.
        stored = self._converged_board()[:-1]
        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        judge, m_publish, _ = _run_judge(
            [*self.FLAGS],
            ds,
            ocr,
            existing=stored,
            judge=NameOrderJudge(),
            checkpoint_resume=True,
        )
        assert judge.judged == 1
        assert len(m_publish.call_args.args[1].comparison_log) == 30

    @pytest.mark.parametrize("page_of_third_batch", [0, 1, 4])
    def test_a_stop_at_the_end_of_a_page_inside_a_batch_is_not_the_end_of_a_batch(
        self, page_of_third_batch
    ):
        # The board converged at the end of the second batch (30 rows). A later
        # run then judged one whole page of the third batch and stopped. The
        # stored comparisons end at the end of a page, inside a batch: the run
        # judges the other four pages of that batch before it checks the rule.
        converged = self._converged_board()
        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        _, m_publish, _ = _run_judge(
            [*self.FLAGS, "--no-adaptive"], ds, ocr, judge=NameOrderJudge()
        )
        order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        extra_page = order[10 + page_of_third_batch]
        one_more_page = [r for r in self._stored_results(m_publish) if r.sample_idx == extra_page]
        assert len(one_more_page) == 3

        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        judge, _, _ = _run_judge(
            [*self.FLAGS],
            ds,
            ocr,
            existing=[*converged, *one_more_page],
            judge=NameOrderJudge(),
        )
        assert judge.judged == 12
        assert {page for _, page in judge.pair_samples} == set(order[10:15]) - {extra_page}

    @pytest.mark.parametrize(("stored_batches", "calls"), [(2, 10), (3, 5)])
    def test_whole_batches_below_the_minimum_do_not_stop_a_two_model_board(
        self, stored_batches, calls
    ):
        # Two models: one batch is 5 comparisons, and the rule is not checked
        # before 20. Two or three stored batches, all won by one model, end at
        # the end of a batch, but they are too few to stop on.
        order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        existing = [
            ComparisonResult(sample_idx=page, model_a="model-a", model_b="model-b", winner="A")
            for page in order[: 5 * stored_batches]
        ]
        ds, ocr = make_ds(n=40, models=("a", "b"))
        judge, _, _ = _run_judge([*self.FLAGS], ds, ocr, existing=existing, judge=NameOrderJudge())
        assert judge.judged == calls

    def test_whole_batches_at_the_minimum_stop_a_two_model_board(self):
        # Exactly 20 stored comparisons, all won by one model: the minimum is
        # reached, the rule is met, and the run makes no judge call.
        order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        existing = [
            ComparisonResult(sample_idx=page, model_a="model-a", model_b="model-b", winner="A")
            for page in order[:20]
        ]
        ds, ocr = make_ds(n=40, models=("a", "b"))
        judge, _, _ = _run_judge([*self.FLAGS], ds, ocr, existing=existing, judge=NameOrderJudge())
        assert judge.judged == 0

    def test_the_stored_comparisons_are_looked_at_once(self):
        # The stored comparisons end inside the fifth batch (22 of 25 pages)
        # and meet the rule there. The run finishes that batch. The new
        # verdicts go the other way, so the rule is not met at the end of the
        # batch, and the run goes on to its budget. A second look at the
        # stored comparisons alone, at the next batch, would stop it there.
        order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        existing = [
            ComparisonResult(
                sample_idx=page,
                model_a="model-a",
                model_b="model-b",
                winner="B" if position in (0, 4, 8, 12, 16) else "A",
            )
            for position, page in enumerate(order[:22])
        ]

        class SecondNameWins(FakeJudge):
            """A judge that always prefers the model whose name sorts last."""

            def judge(self, comparisons):
                outputs = super().judge(comparisons)
                for comp, output in zip(comparisons, outputs, strict=True):
                    model_b_shown_as_a = comp.swapped
                    output["winner"] = "A" if model_b_shown_as_a else "B"
                return outputs

        ds, ocr = make_ds(n=40, models=("a", "b"))
        judge, m_publish, _ = _run_judge(
            [*self.FLAGS, "--max-comparisons", "8"],
            ds,
            ocr,
            existing=existing,
            judge=SecondNameWins(),
        )
        assert judge.judged == 8
        assert len(m_publish.call_args.args[1].comparison_log) == 30

    def test_rows_of_a_model_outside_the_grid_do_not_block_the_check(self):
        # A fourth model was judged earlier, on later pages, and is not in this
        # run. Its rows are kept and take no part in the check: the three
        # models of this run converged at the end of the second batch.
        converged = self._converged_board()
        order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        out_of_grid = [
            ComparisonResult(sample_idx=page, model_a="model-a", model_b="model-z", winner="A")
            for page in order[20:30]
        ]
        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        judge, m_publish, _ = _run_judge(
            [*self.FLAGS],
            ds,
            ocr,
            existing=[*converged, *out_of_grid],
            judge=NameOrderJudge(),
        )
        assert judge.judged == 0
        assert len(m_publish.call_args.kwargs["preserved_comparisons"]) == 10

    def test_stored_comparisons_after_an_unjudged_batch_are_not_a_finished_prefix(self):
        # The judge calls of the first batch all failed, so nothing is stored
        # for its pages. The second batch is stored, and the third stopped at a
        # budget one comparison short. The first batch has no stored
        # comparison, but the stored comparisons do not end at the end of a
        # batch: the run judges the first batch, then checks the rule.
        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        _, m_publish, _ = _run_judge(
            [*self.FLAGS, "--no-adaptive"], ds, ocr, judge=NameOrderJudge()
        )
        every_page = self._stored_results(m_publish)
        order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        second_and_third = set(order[5:15])
        stored = [r for r in every_page if r.sample_idx in second_and_third][:-1]
        assert len(stored) == 29

        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        judge, _, _ = _run_judge(
            [*self.FLAGS],
            ds,
            ocr,
            existing=stored,
            judge=NameOrderJudge(),
            checkpoint_resume=True,
        )
        assert judge.judged == 15
        assert {page for _, page in judge.pair_samples} == set(order[:5])

    def test_results_stored_in_another_visiting_order_get_no_early_check(self):
        # Results from a version that visited the pages in another order are on
        # pages that are not the first batches of this order. The run judges
        # its first batch before it checks the rule, as it always did.
        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        _, m_publish, _ = _run_judge(
            [*self.FLAGS, "--no-adaptive"], ds, ocr, judge=NameOrderJudge()
        )
        every_page = self._stored_results(m_publish)
        order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        last_two_batches = set(order[30:40])
        stored = [r for r in every_page if r.sample_idx in last_two_batches]
        assert len(stored) == 30

        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        judge, _, _ = _run_judge([*self.FLAGS], ds, ocr, existing=stored, judge=NameOrderJudge())
        assert judge.judged == 15

    @pytest.mark.parametrize("budget_exhausted", [True, False, None])
    def test_the_check_reads_the_stored_comparisons_not_the_last_metadata_row(
        self, budget_exhausted
    ):
        # The latest metadata row can describe an earlier run: a checkpoint
        # writes comparisons and no metadata. Whatever that row says, a board
        # whose comparisons end at the end of a batch and meet the rule makes
        # no judge call.
        ds, ocr = make_ds(n=40, models=("a", "b", "c"))
        meta_row = {
            "criteria": "default",
            "prompt_hash": prompt_hash(CRITERIA_PROFILES["default"]),
            "judge_text_mode": "normalized",
            "max_ocr_text_len": 8000,
            "judge_image_dim": 1536,
            "budget_exhausted": budget_exhausted,
        }
        judge, _, _ = _run_judge(
            [*self.FLAGS],
            ds,
            ocr,
            existing=self._converged_board(),
            judge=NameOrderJudge(),
            existing_meta_override=[meta_row],
        )
        assert judge.judged == 0

    def test_too_few_stored_comparisons_for_the_rule_still_judges(self):
        # Two models: the rule is not checked before 20 comparisons. Twelve
        # stored comparisons, however one-sided, do not stop the run.
        ds, ocr = make_ds(n=40, models=("a", "b"))
        order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        existing = [
            ComparisonResult(sample_idx=page, model_a="model-a", model_b="model-b", winner="A")
            for page in order[:12]
        ]
        judge, _, _ = _run_judge([*self.FLAGS], ds, ocr, existing=existing, judge=NameOrderJudge())
        assert judge.judged > 0

    def test_rerun_with_an_added_model_still_judges(self, capsys):
        # The stored board is converged for a, b and c. The new model d has no
        # comparisons and so no interval: the stopping rule is not met.
        existing = self._converged_board()
        ds, ocr = make_ds(n=40, models=("a", "b", "c", "d"))
        capsys.readouterr()

        judge, _, _ = _run_judge([*self.FLAGS], ds, ocr, existing=existing, judge=NameOrderJudge())

        assert judge.judged > 0
        assert all("model-d" in pair for pair in judge.pairs_seen[:15])
        assert "already meet the adaptive stopping criteria" not in capsys.readouterr().out

    def test_rerun_of_an_unresolved_board_still_judges(self):
        # All ties: the intervals overlap, so the rule is not met on the stored
        # comparisons and the run judges the pages that are left.
        ds, ocr = make_ds(n=10, models=("a", "b", "c"))
        existing = [
            ComparisonResult(sample_idx=page, model_a=left, model_b=right, winner="tie")
            for page in range(8)
            for left, right in (
                ("model-a", "model-b"),
                ("model-a", "model-c"),
                ("model-b", "model-c"),
            )
        ]

        judge, _, _ = _run_judge(
            [*self.FLAGS], ds, ocr, existing=existing, judge=FakeJudge(winner="tie")
        )

        assert judge.judged == 6  # the 2 pages not yet judged, 3 pairs each


class TestBudget:
    def test_budget_stops_at_n_and_publishes(self):
        # 10 samples x 3 pairs = 30 possible comparisons; cap at 12.
        # Ties never converge, so only the budget can stop the adaptive run.
        ds, ocr = make_ds(n=10)
        judge, m_publish, _ = _run_judge(
            ["--max-comparisons", "12", "--checkpoint-every", "0"],
            ds,
            ocr,
            judge=FakeJudge(winner="tie"),
        )
        assert judge.judged == 12
        m_publish.assert_called_once()
        meta = _published_metadata(m_publish)
        assert meta.budget_exhausted is True
        assert meta.max_comparisons == 12
        assert meta.total_comparisons == 12

    def test_budget_non_adaptive_trims(self):
        ds, ocr = make_ds(n=10)  # 30 possible
        judge, m_publish, _ = _run_judge(
            ["--no-adaptive", "--max-comparisons", "7", "--checkpoint-every", "0"],
            ds,
            ocr,
        )
        assert judge.judged == 7
        assert _published_metadata(m_publish).budget_exhausted is True

    @pytest.mark.parametrize("adaptive", [True, False])
    def test_budget_stop_reaches_both_halves_of_a_sorted_dataset(self, adaptive):
        # 40 pages x 3 pairs; a budget of 30 judges about 10 pages. Sorted
        # datasets (by collection or decade) are common, so the judged pages
        # must come from the whole sample, not only from its start.
        ds, ocr = make_ds(n=40)
        flags = ["--max-comparisons", "30", "--checkpoint-every", "0"]
        if not adaptive:
            flags.insert(0, "--no-adaptive")
        judge, _, _ = _run_judge(flags, ds, ocr, judge=FakeJudge(winner="tie"))
        assert judge.judged == 30
        pages = {sample for _, sample in judge.pair_samples}
        assert any(page < 20 for page in pages)
        assert any(page >= 20 for page in pages)

    @pytest.mark.parametrize("adaptive", [True, False])
    def test_budget_stop_keeps_no_auto_tie_from_later_pages(self, adaptive):
        # model-a and model-b give the same text on every second page of the
        # visiting order, so that pair is auto-tied there with no judge call.
        # A budget of 7 is used up on the third page visited:
        #   page 1: 3 judged; page 2: 1 auto-tie + 2 judged; page 3: 2 judged.
        ds, ocr = make_ds(n=40)
        order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        for page in order[1::2]:
            ds._columns["col_b"][page] = ds._columns["col_a"][page]
        flags = ["--single-order", "--max-comparisons", "7", "--checkpoint-every", "0"]
        if not adaptive:
            flags.insert(0, "--no-adaptive")

        judge, m_publish, _ = _run_judge(flags, ds, ocr, judge=FakeJudge(winner="tie"))

        assert judge.judged == 7
        position = {page: n for n, page in enumerate(order)}
        last_judged = max(position[page] for _, page in judge.pair_samples)
        assert last_judged == 2
        stored = m_publish.call_args.args[1].comparison_log
        assert len(stored) == 8
        assert all(position[row["sample_idx"]] <= last_judged for row in stored)
        auto_tied_pages = [row["sample_idx"] for row in stored if row["agreement"] == "auto"]
        assert auto_tied_pages == [order[1]]
        meta = _published_metadata(m_publish)
        assert meta.budget_exhausted is True
        assert meta.total_comparisons == 7
        assert meta.auto_tied == 1
        assert meta.valid_comparisons == 7

    @pytest.mark.parametrize("adaptive", [True, False])
    def test_runs_stopped_at_a_budget_end_with_the_comparisons_of_one_run(self, adaptive):
        # Auto-ties dropped at a budget stop are recorded by a later run: a
        # chain of budgeted runs ends with the rows of one run with no budget.
        def dataset():
            ds, ocr = make_ds(n=12)
            order = cli.judging_order(cli.sample_indices(12, None, 42), 42)
            for page in order[1::2]:
                ds._columns["col_b"][page] = ds._columns["col_a"][page]
            return ds, ocr

        def stored(m_publish):
            return [
                ComparisonResult(
                    sample_idx=row["sample_idx"],
                    model_a=row["model_a"],
                    model_b=row["model_b"],
                    winner=row["winner"],
                    agreement=row["agreement"],
                    shown_first=row.get("shown_first", ""),
                    judge_model=row.get("judge_model", ""),
                    finish_reason=row.get("finish_reason", ""),
                )
                for row in m_publish.call_args.args[1].comparison_log
            ]

        def keys(results):
            return sorted(
                (r.sample_idx, r.model_a, r.model_b, r.agreement, r.shown_first) for r in results
            )

        mode = [] if adaptive else ["--no-adaptive"]
        ds, ocr = dataset()
        _, one_run, _ = _run_judge(
            [*mode, "--checkpoint-every", "0"], ds, ocr, judge=FakeJudge(winner="tie")
        )
        expected = keys(stored(one_run))
        assert sum(1 for key in expected if key[3] == "auto") == 6

        existing: list[ComparisonResult] = []
        judge_calls = 0
        for _ in range(30):
            ds, ocr = dataset()
            judge, m_publish, _ = _run_judge(
                [*mode, "--max-comparisons", "4", "--checkpoint-every", "0"],
                ds,
                ocr,
                existing=existing,
                judge=FakeJudge(winner="tie"),
            )
            judge_calls += judge.judged
            existing = stored(m_publish)
            if judge.judged == 0:
                break
        assert keys(existing) == expected
        assert judge_calls == sum(1 for key in expected if key[3] != "auto")

    def test_no_budget_judges_everything(self):
        ds, ocr = make_ds(n=10)
        judge, m_publish, _ = _run_judge(
            ["--single-order", "--no-adaptive", "--checkpoint-every", "0"], ds, ocr
        )
        assert judge.judged == 30
        assert _published_metadata(m_publish).budget_exhausted is False

    def test_budget_equal_to_total_pairs_is_not_exhausted(self):
        # 5 samples x 3 pairs = 15 single-order comparisons total; cap = 15 judges
        # every pair without dropping anything, so budget_exhausted stays False.
        ds, ocr = make_ds(n=5)
        judge, m_publish, _ = _run_judge(
            ["--single-order", "--max-comparisons", "15", "--checkpoint-every", "0"], ds, ocr
        )
        assert judge.judged == 15
        assert _published_metadata(m_publish).budget_exhausted is False

    def test_budget_stops_before_second_batch_when_exhausted_between_batches(self):
        # 10 samples x 3 pairs = 30 comparisons; cap = 15 finishes batch 1 and
        # sees unjudged pairs in batch 2 → budget_exhausted is True.
        ds, ocr = make_ds(n=10)
        judge, m_publish, _ = _run_judge(
            ["--max-comparisons", "15", "--checkpoint-every", "0"],
            ds,
            ocr,
            judge=FakeJudge(winner="tie"),
        )
        assert judge.judged == 15
        assert _published_metadata(m_publish).budget_exhausted is True

    def test_budget_exhausted_across_intermediate_all_auto_tie_batch(self):
        # Batch 1 (5 pages) spends budget=5; batch 2 (5 pages) has only
        # auto-ties; batch 3 (5 pages) still has judgeable pairs. Must scan
        # past batch 2, mark budget_exhausted=True, and NOT harvest batch 2's
        # auto-ties.
        ds, ocr = make_ds(n=15, models=("a", "b"))
        order = cli.judging_order(cli.sample_indices(15, None, 42), 42)
        for page in order[5:10]:
            ds._columns["col_b"][page] = ds._columns["col_a"][page]

        judge, m_publish, _ = _run_judge(
            ["--max-comparisons", "5", "--checkpoint-every", "0"],
            ds,
            ocr,
            judge=FakeJudge(winner="tie"),
        )
        assert judge.judged == 5
        meta = _published_metadata(m_publish)
        assert meta.budget_exhausted is True
        assert meta.auto_tied == 0
        assert len(m_publish.call_args.args[1].comparison_log) == 5

    def test_budget_exact_with_only_trailing_auto_ties_is_not_exhausted(self):
        # Batch 1 (5 pages) spends budget=5; batch 2 (5 pages) has only
        # auto-ties and no judgeable pairs remain anywhere. Budget was not
        # exhausted, and the trailing auto-ties are recorded.
        ds, ocr = make_ds(n=10, models=("a", "b"))
        order = cli.judging_order(cli.sample_indices(10, None, 42), 42)
        for page in order[5:10]:
            ds._columns["col_b"][page] = ds._columns["col_a"][page]

        judge, m_publish, _ = _run_judge(
            ["--single-order", "--max-comparisons", "5", "--checkpoint-every", "0"],
            ds,
            ocr,
            judge=FakeJudge(winner="tie"),
        )
        assert judge.judged == 5
        meta = _published_metadata(m_publish)
        assert meta.budget_exhausted is False
        assert meta.auto_tied == 5
        assert len(m_publish.call_args.args[1].comparison_log) == 10

    def test_no_adaptive_uses_concurrency_for_batch_size(self):
        # With --no-adaptive and --concurrency 8 on 2 models (1 pair/page),
        # batch_samples scales up to 8 instead of staying stuck at 5.
        ds, ocr = make_ds(n=10, models=("a", "b"))
        batch_sizes: list[int] = []

        class _RecordingJudge(FakeJudge):
            def judge(self, comparisons):
                batch_sizes.append(len(comparisons))
                return super().judge(comparisons)

        judge, _, _ = _run_judge(
            ["--single-order", "--no-adaptive", "--concurrency", "8", "--checkpoint-every", "0"],
            ds,
            ocr,
            judge=_RecordingJudge(),
        )
        assert judge.judged == 10
        assert batch_sizes == [8, 2]

    def test_all_judge_failures_abort_without_publishing_even_with_auto_ties(self):
        # Page 0 is an auto-tie; page 1 is judgeable but the judge fails (returns {}).
        # Must abort with exit 1 instead of publishing an all-1500 auto-tie board.
        ds, ocr = make_ds(n=2, models=("a", "b"))
        ds._columns["col_a"][0] = ds._columns["col_b"][0]

        class _AlwaysEmptyJudge:
            name = "empty-judge"

            def judge(self, comps):
                return [{} for _ in comps]

        with pytest.raises(SystemExit) as exc:
            _run_judge(
                ["--no-adaptive", "--checkpoint-every", "0"],
                ds,
                ocr,
                judge=_AlwaysEmptyJudge(),
            )
        assert exc.value.code == 1

    def test_out_of_grid_rows_without_provenance_are_rejected(self):
        ds, ocr = make_ds(n=3, models=("a", "b"))
        stale_unhashed = ComparisonResult(0, "model-c", "model-d", "A", provenance_hash="")
        with pytest.raises(SystemExit) as exc:
            _run_judge(
                ["--no-adaptive", "--checkpoint-every", "0"],
                ds,
                ocr,
                existing=[stale_unhashed],
                stamp_existing_provenance=False,
            )
        assert exc.value.code == 1

    def test_out_of_grid_rows_with_mismatched_metadata_are_rejected(self):
        ds, ocr = make_ds(n=3, models=("a", "b"))
        stale = ComparisonResult(0, "model-c", "model-d", "A", provenance_hash="some-hash")
        wrong_meta = [
            {
                "source_dataset": "other/dataset",
                "source_split": "train",
                "source_fingerprint": "wrong",
                "judge_spec_hashes": '["wrong"]',
                "prompt_hash": "wrong",
                "judge_text_mode": "normalized",
                "max_ocr_text_len": 8000,
                "judge_image_dim": 1536,
                "min_chars": 20,
                "seed": 42,
                "max_samples": 3,
            }
        ]
        with pytest.raises(SystemExit) as exc:
            _run_judge(
                ["--no-adaptive", "--checkpoint-every", "0"],
                ds,
                ocr,
                existing=[stale],
                existing_meta_override=wrong_meta,
            )
        assert exc.value.code == 1


class TestFailedModelStatus:
    def test_fully_sentinel_model_is_marked_failed(self):
        ds, ocr = make_ds(n=10)
        ds._columns["col_a"] = ["[OCR ERROR]"] * 10

        _, m_publish, _ = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
        )

        board = m_publish.call_args.args[1]
        metadata = _published_metadata(m_publish)
        assert "model-a" not in board.elo
        assert metadata.failed_models == ["model-a"]
        assert metadata.failed_outputs == {"model-a": 10}

    @pytest.mark.parametrize("flags", [[], ["--max-samples", "10"], ["--max-samples", "50"]])
    def test_whole_dataset_run_counts_every_row(self, flags):
        # Without --max-samples below the dataset length, the judged sample is
        # every row, so the counts are those of the whole dataset.
        ds, ocr = make_ds(n=10)
        ds._columns["col_a"] = ["[OCR ERROR]"] * 10
        ds._columns["col_b"][3] = "[OCR ERROR]"
        ds._columns["col_b"][7] = "[OCR ERROR]"

        _, m_publish, _ = _run_judge(["--no-adaptive", "--checkpoint-every", "0", *flags], ds, ocr)

        metadata = _published_metadata(m_publish)
        assert metadata.failed_models == ["model-a"]
        assert metadata.failed_outputs == {"model-a": 10, "model-b": 2}

    def test_status_and_counts_follow_the_judged_sample(self, capsys):
        # 40 rows, 10 of them judged. model-x has an error sentinel on every
        # judged row and text on the others. model-y is the other way round.
        from ocr_bench.publish import build_leaderboard_rows

        ds, ocr = make_ds(n=40, models=("a", "b", "x", "y"))
        sample = set(cli.sample_indices(40, 10, 42))
        for row in range(40):
            failing_column = "col_x" if row in sample else "col_y"
            ds._columns[failing_column][row] = "[OCR ERROR]"

        _, m_publish, _ = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0", "--max-samples", "10"], ds, ocr
        )

        board = m_publish.call_args.args[1]
        metadata = _published_metadata(m_publish)
        assert metadata.failed_models == ["model-x"]
        assert metadata.failed_outputs == {"model-x": 10}
        assert metadata.failed_outputs_scope == "sample"
        assert "model-x" not in board.elo
        rows = {
            row["model"]: row
            for row in build_leaderboard_rows(
                board, metadata.failed_models, metadata.failed_outputs
            )
        }
        assert rows["model-x"]["status"] == "failed"
        assert rows["model-x"]["elo"] is None
        assert rows["model-y"]["status"] == "ranked"
        assert rows["model-y"]["failed_outputs"] == 0
        # 10 pages x 2 opponents x 2 presentation orders = 40 vote rows.
        assert rows["model-y"]["wins"] + rows["model-y"]["losses"] + rows["model-y"]["ties"] == 40
        # The counts agree with the coverage report, which is per sample.
        for model, entry in metadata.model_coverage.items():
            assert entry["sentinel_pages"] == metadata.failed_outputs.get(model, 0)
        assert metadata.model_coverage["model-x"]["ranked_pages"] == 0
        assert metadata.model_coverage["model-y"]["ranked_pages"] == 10
        out = " ".join(capsys.readouterr().out.split())  # undo console line wrapping
        assert "model-x: 10/10 outputs in the judged sample are error sentinels (100%)" in out
        assert "this run is marked FAILED" in out
        assert "model-y:" not in out

    def test_model_failed_on_the_sample_does_not_block_adaptive_stopping(self):
        # model-x has text only on rows outside the judged sample. In the model
        # grid it would have no comparison and no interval, and a model with no
        # interval keeps the adaptive stopping rule from being met.
        ds, ocr = make_ds(n=80, models=("a", "b", "c", "x"))
        for row in cli.sample_indices(80, 40, 42):
            ds._columns["col_x"][row] = "[OCR ERROR]"

        judge, m_publish, _ = _run_judge(
            ["--max-samples", "40", "--checkpoint-every", "0"], ds, ocr, judge=NameOrderJudge()
        )

        assert _published_metadata(m_publish).failed_models == ["model-x"]
        # Two batches of 5 pages x 3 pairs x 2 presentation orders, then the rule is met.
        assert judge.judged == 60


def _prose_ds(n: int, lengths: dict[str, int]):
    """A FakeDataset whose outputs are distinct prose of a set length per model."""
    import random
    import string

    cols = {}
    for m, length in lengths.items():
        rows = []
        for i in range(n):
            rng = random.Random(f"{m}-{i}")
            alphabet = string.ascii_lowercase + "     "
            rows.append("".join(rng.choice(alphabet) for _ in range(length)))
        cols[f"col_{m}"] = rows
    return FakeDataset(n, cols), {f"col_{m}": f"model-{m}" for m in lengths}


class TestCoverageReport:
    """judge reports on how many pages of the sample each model is ranked."""

    def test_metadata_records_ranked_pages_and_error_pages(self, capsys):
        ds, ocr = make_ds(n=10)
        ds._columns["col_b"][3] = "[OCR ERROR]"  # 10%: no warning, but a note

        _, m_publish, _ = _run_judge(["--no-adaptive", "--checkpoint-every", "0"], ds, ocr)

        metadata = _published_metadata(m_publish)
        assert metadata.model_coverage == {
            "model-a": {"sampled_pages": 10, "ranked_pages": 10, "sentinel_pages": 0},
            "model-b": {"sampled_pages": 10, "ranked_pages": 9, "sentinel_pages": 1},
            "model-c": {"sampled_pages": 10, "ranked_pages": 10, "sentinel_pages": 0},
        }
        out = " ".join(capsys.readouterr().out.split())  # undo console line wrapping
        assert "Note: model-b: 1/10 outputs in the judged sample are error sentinels (10.0%)" in out
        assert "its rank leaves out those pages" in out
        assert "9/10" in out  # the Pages column
        assert "model-b: ranked on 9 of 10 pages; 1 error sentinel(s) left out" in out

    def test_coverage_follows_max_samples(self):
        ds, ocr = make_ds(n=10)
        _, m_publish, _ = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0", "--max-samples", "4"], ds, ocr
        )
        coverage = _published_metadata(m_publish).model_coverage
        assert {entry["sampled_pages"] for entry in coverage.values()} == {4}
        assert {entry["ranked_pages"] for entry in coverage.values()} == {4}

    def test_failed_model_is_ranked_on_no_pages(self):
        ds, ocr = make_ds(n=10)
        ds._columns["col_a"] = ["[OCR ERROR]"] * 10
        _, m_publish, _ = _run_judge(["--no-adaptive", "--checkpoint-every", "0"], ds, ocr)
        coverage = _published_metadata(m_publish).model_coverage
        assert coverage["model-a"] == {
            "sampled_pages": 10,
            "ranked_pages": 0,
            "sentinel_pages": 10,
        }

    def test_high_sentinel_rate_keeps_the_warning_not_the_note(self, capsys):
        ds, ocr = make_ds(n=10)
        ds._columns["col_b"][0] = "[OCR ERROR]"
        ds._columns["col_b"][1] = "[OCR ERROR]"  # 20%
        _run_judge(["--no-adaptive", "--checkpoint-every", "0"], ds, ocr)
        out = " ".join(capsys.readouterr().out.split())
        assert "model-b: 2/10 outputs in the judged sample are error sentinels (20%)" in out
        assert "Note: model-b" not in out


class TestTextCapWarning:
    """judge warns, before judging, when the cap truncates over half the outputs."""

    def test_warns_with_the_screen_suggestion(self, capsys):
        ds, ocr = _prose_ds(10, {"a": 300, "b": 320, "c": 340})
        _, m_publish, _ = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0", "--max-ocr-text-len", "100"], ds, ocr
        )
        out = " ".join(capsys.readouterr().out.split())
        assert "--max-ocr-text-len 100 truncates 30 of 30 outputs (100%)" in out
        assert "Over half are truncated for: model-a (100%), model-b (100%), model-c (100%)" in out
        # The screen rounds the longest unflagged output (340) up to 500.
        assert "--max-ocr-text-len 500 fits every output" in out
        assert "This run keeps 100." in out
        # The default and this run's cap are unchanged.
        assert _published_metadata(m_publish).max_ocr_text_len == 100

    def test_one_model_over_half_is_enough(self, capsys):
        ds, ocr = _prose_ds(10, {"a": 60, "b": 60, "c": 60, "d": 300})
        _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0", "--max-ocr-text-len", "100"], ds, ocr
        )
        out = " ".join(capsys.readouterr().out.split())
        assert "truncates 10 of 40 outputs (25%)" in out
        assert "Over half are truncated for: model-d (100%)" in out

    def test_no_warning_when_half_or_fewer_are_truncated(self, capsys):
        ds, ocr = _prose_ds(10, {"a": 60, "b": 60, "c": 60})
        long_ds, _ = _prose_ds(10, {"b": 300})
        # Exactly half of model-b's outputs are over the cap: not more than half.
        ds._columns["col_b"][:5] = long_ds._columns["col_b"][:5]
        _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0", "--max-ocr-text-len", "100"], ds, ocr
        )
        assert "Text cap" not in capsys.readouterr().out

    def test_flagged_long_output_does_not_claim_a_higher_cap_cannot_help(self, capsys):
        # One complete 9,000-character transcription next to two 1,000-character
        # partial ones: the screen flags the complete one as >5x length, so it
        # suggests no cap. That flag is a lead, not proof that the text is wrong.
        ds, ocr = _prose_ds(5, {"a": 9000, "b": 1000, "c": 1000})
        _run_judge(["--no-adaptive", "--checkpoint-every", "0"], ds, ocr)
        out = " ".join(capsys.readouterr().out.split())
        assert "--max-ocr-text-len 8000 truncates 5 of 15 outputs (33%)" in out
        assert "Over half are truncated for: model-a (100%)" in out
        assert "--max-ocr-text-len 8000 fits every output that the `audit --screen` checks" in out
        assert "Every output over the cap is flagged" in out
        assert "`ocr-bench audit --screen --json` lists the flagged rows" in out
        assert "would not help" not in out

    def test_two_models_get_no_suggestion(self, capsys):
        ds, ocr = _prose_ds(10, {"a": 300, "b": 320})
        _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0", "--max-ocr-text-len", "100"], ds, ocr
        )
        out = " ".join(capsys.readouterr().out.split())
        assert "truncates 20 of 20 outputs" in out
        assert "No cap is suggested: the screen checks need outputs from 3 or more models" in out

    def test_p95_warning_does_not_claim_every_output_when_outliers_exceed_p95(self, capsys):
        from ocr_bench.screen import ScreenReport

        ds, ocr = _prose_ds(5, {"a": 300, "b": 320, "c": 340})
        # Case 1: suggested cap (3500) is below longest_unflagged (9000).
        screen_suggest = ScreenReport(
            models=[],
            rows=5,
            max_ocr_text_len=100,
            unflagged_p95=3100,
            longest_unflagged=9000,
            unflagged_outputs=15,
            unflagged_over_cap=15,
        )
        with patch.object(cli, "suggest_text_cap", return_value=screen_suggest):
            cli._warn_text_cap(ds, ocr, list(range(5)), 100, normalize=True)
        out = " ".join(capsys.readouterr().out.split())
        assert "--max-ocr-text-len 3500 fits at least 95% of outputs" in out
        assert "fits every output" not in out

        # Case 2: p95 fits current cap, but unflagged outliers exceed it.
        screen_fit_p95 = ScreenReport(
            models=[],
            rows=5,
            max_ocr_text_len=100,
            unflagged_p95=90,
            longest_unflagged=9000,
            unflagged_outputs=15,
            unflagged_over_cap=2,
        )
        with patch.object(cli, "suggest_text_cap", return_value=screen_fit_p95):
            cli._warn_text_cap(ds, ocr, list(range(5)), 100, normalize=True)
        out2 = " ".join(capsys.readouterr().out.split())
        assert "--max-ocr-text-len 100 fits at least 95% of outputs" in out2
        assert "2 longer, up to 9000 characters" in out2
        assert "Every output over the cap is flagged" not in out2


class TestCheckpointFullRejudge:
    def test_default_disabled_under_full_rejudge(self, capsys):
        # No explicit --checkpoint-every + --full-rejudge -> checkpointing off,
        # with an explanatory message (avoids clobbering complete published data).
        ds, ocr = make_ds(n=10)
        _, _, m_checkpoint = _run_judge(["--no-adaptive", "--full-rejudge"], ds, ocr)
        m_checkpoint.assert_not_called()
        assert "Checkpointing off under --full-rejudge" in capsys.readouterr().out

    def test_default_enabled_without_full_rejudge(self, capsys):
        # Sanity: the disabled message is specific to --full-rejudge.
        ds, ocr = make_ds(n=10)
        _run_judge(["--no-adaptive"], ds, ocr)
        assert "Checkpointing off under --full-rejudge" not in capsys.readouterr().out

    def test_explicit_override_honored_with_warning(self, capsys):
        # Explicit --checkpoint-every N>0 with --full-rejudge is honored but warns.
        ds, ocr = make_ds(n=10)
        _, _, m_checkpoint = _run_judge(
            ["--no-adaptive", "--full-rejudge", "--checkpoint-every", "10"], ds, ocr
        )
        assert m_checkpoint.call_count >= 2  # honored despite full-rejudge
        assert "WARNING" in capsys.readouterr().out

    def test_explicit_zero_no_warning_under_full_rejudge(self, capsys):
        ds, ocr = make_ds(n=10)
        _, _, m_checkpoint = _run_judge(
            ["--no-adaptive", "--full-rejudge", "--checkpoint-every", "0"], ds, ocr
        )
        m_checkpoint.assert_not_called()
        assert "WARNING" not in capsys.readouterr().out


class TestCheckpointing:
    def test_checkpoints_fire_every_k(self):
        # 30 single-order comparisons with --checkpoint-every 10 -> pushes at 10, 20, and 30.
        ds, ocr = make_ds(n=10)
        judge, m_publish, m_checkpoint = _run_judge(
            ["--single-order", "--no-adaptive", "--checkpoint-every", "10"], ds, ocr
        )
        assert judge.judged == 30
        assert m_checkpoint.call_count == 3
        m_publish.assert_called_once()

    def test_fatal_judge_error_mid_run_checkpoints_completed_results(self):
        # If a fatal auth/404 error fires mid-run before the next periodic
        # checkpoint, completed results are flushed via a best-effort checkpoint.
        from ocr_bench.backends import FatalJudgeError

        ds, ocr = make_ds(n=10, models=("a", "b"))
        saved: list[list[ComparisonResult]] = []

        class _ExpireAfterBatch1Judge(FakeJudge):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def judge(self, comparisons):
                self.calls += 1
                if self.calls == 2:
                    raise FatalJudgeError("fatal: HTTP 401")
                return super().judge(comparisons)

        with pytest.raises(FatalJudgeError, match="HTTP 401"):
            _run_judge(
                ["--single-order", "--checkpoint-every", "500"],
                ds,
                ocr,
                judge=_ExpireAfterBatch1Judge(),
                checkpoint_side_effect=lambda _repo, results, _models: saved.append(list(results)),
            )
        assert len(saved) == 1
        assert len(saved[0]) == 5

    def test_checkpoint_off_never_pushes(self):
        ds, ocr = make_ds(n=10)
        _, _, m_checkpoint = _run_judge(["--no-adaptive", "--checkpoint-every", "0"], ds, ocr)
        m_checkpoint.assert_not_called()

    def test_checkpoint_failure_does_not_abort_and_retries_next_chunk(self):
        # Every checkpoint push raises; the run must still judge all pairs,
        # retry on subsequent chunks (not advance last_checkpoint), and reach publish.
        ds, ocr = make_ds(n=10)
        judge, m_publish, m_checkpoint = _run_judge(
            ["--single-order", "--no-adaptive", "--checkpoint-every", "10"],
            ds,
            ocr,
            checkpoint_side_effect=RuntimeError("hub down"),
        )
        assert judge.judged == 30
        assert m_checkpoint.call_count == 4  # retries after each failed attempt
        m_publish.assert_called_once()

    def test_subset_run_preserves_out_of_grid_history_in_checkpoints_and_final_publish(self):
        ds, ocr = make_ds(n=3, models=("a", "b"))
        current = ComparisonResult(0, "model-a", "model-b", "A")
        stale = ComparisonResult(0, "model-a", "retired-model", "B")

        _, m_publish, m_checkpoint = _run_judge(
            ["--single-order", "--no-adaptive", "--checkpoint-every", "1"],
            ds,
            ocr,
            existing=[current, stale],
        )

        assert m_checkpoint.call_count == 2
        for call in m_checkpoint.call_args_list:
            checkpoint_results = call.args[1]
            assert stale in checkpoint_results
            assert "retired-model" in call.args[2]
        assert m_publish.call_args.kwargs["preserved_comparisons"] == [stale]
        board = m_publish.call_args.args[1]
        assert all(
            row["model_a"] != "retired-model" and row["model_b"] != "retired-model"
            for row in board.comparison_log
        )

    def test_failed_model_history_is_preserved_but_excluded_from_fit(self):
        ds, ocr = make_ds(n=3, models=("a", "b", "c"))
        ds._columns["col_c"] = ["[OCR ERROR]"] * 3
        current = ComparisonResult(0, "model-a", "model-b", "A")
        historical_failed = ComparisonResult(0, "model-a", "model-c", "B")

        _, m_publish, m_checkpoint = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "1"],
            ds,
            ocr,
            existing=[current, historical_failed],
        )

        assert all(historical_failed in call.args[1] for call in m_checkpoint.call_args_list)
        assert m_publish.call_args.kwargs["preserved_comparisons"] == [historical_failed]
        board = m_publish.call_args.args[1]
        assert "model-c" not in board.elo
        assert all(
            row["model_a"] != "model-c" and row["model_b"] != "model-c"
            for row in board.comparison_log
        )

    def test_checkpoints_fire_in_adaptive_mode(self):
        # Adaptive checkpoints at batch boundaries: batch of 5 samples x 3 pairs
        # = 15 comparisons; with K=5 each batch crosses the threshold once.
        ds, ocr = make_ds(n=10)
        _, _, m_checkpoint = _run_judge(
            ["--checkpoint-every", "5"], ds, ocr, judge=FakeJudge(winner="tie")
        )
        assert m_checkpoint.call_count >= 1


class TestResume:
    @staticmethod
    def _saved_results(published):
        return [
            ComparisonResult(
                sample_idx=row["sample_idx"],
                model_a=row["model_a"],
                model_b=row["model_b"],
                winner=row["winner"],
                shown_first=row.get("shown_first", ""),
                judge_model=row.get("judge_model", ""),
                finish_reason=row.get("finish_reason", ""),
                col_a=row["col_a"],
                col_b=row["col_b"],
                provenance_hash=row["provenance_hash"],
            )
            for row in published.call_args.args[1].comparison_log
        ]

    @staticmethod
    def _configs(ds, ocr, *, output_column="old_ocr", incomplete=False):
        configs = {}
        for column, model in ocr.items():
            entries = [{"column_name": output_column, "model_id": model}]
            if incomplete:
                entries.append({"model_id": "org/unfinished"})
            configs[column] = Dataset.from_dict(
                {
                    "id": list(range(len(ds))),
                    "image": ds["image"],
                    # Equal contents make the original column name the only change.
                    "old_ocr": ds[column],
                    "new_ocr": ds[column],
                    "inference_info": [json.dumps(entries)] * len(ds),
                }
            )
        return configs

    @pytest.mark.parametrize("change", ["unchanged", "output_column", "incomplete_entry"])
    def test_config_resolution_controls_resume_provenance(self, change, capsys):
        ds, ocr = make_ds(n=2, models=("a", "b"))
        flags = ["--no-adaptive", "--checkpoint-every", "0"]
        _, published, _ = _run_judge(
            flags,
            ds,
            ocr,
            stamp_existing_provenance=False,
            config_datasets=self._configs(ds, ocr),
        )
        assert _published_metadata(published).source_output_columns == {
            column: "old_ocr" for column in ocr
        }
        configs = self._configs(
            ds,
            ocr,
            output_column="new_ocr" if change == "output_column" else "old_ocr",
            incomplete=change == "incomplete_entry",
        )
        judge = FakeJudge()
        with pytest.raises(SystemExit) if change == "output_column" else nullcontext():
            _run_judge(
                flags,
                ds,
                ocr,
                existing=self._saved_results(published),
                judge=judge,
                stamp_existing_provenance=False,
                checkpoint_resume=True,
                config_datasets=configs,
            )
        assert judge.judged == 0
        if change == "output_column":
            assert "resume provenance mismatch" in capsys.readouterr().out

    def test_new_config_reuses_unchanged_pair_with_real_provenance(self):
        ds, ocr = make_ds(n=2, models=("a", "b"))
        flags = ["--no-adaptive", "--checkpoint-every", "0"]
        _, published, _ = _run_judge(
            flags,
            ds,
            ocr,
            stamp_existing_provenance=False,
            config_datasets=self._configs(ds, ocr),
        )
        ds, ocr = make_ds(n=2, models=("a", "b", "c"))
        judge, _, _ = _run_judge(
            flags,
            ds,
            ocr,
            existing=self._saved_results(published),
            stamp_existing_provenance=False,
            checkpoint_resume=True,
            config_datasets=self._configs(ds, ocr),
        )
        assert judge.judged == 8  # 2 samples x 2 new pairs x 2 presentation orders
        assert all("model-c" in pair for pair in judge.pairs_seen)

    @pytest.mark.parametrize(
        "change",
        [
            "ocr_text",
            "judge",
            "split",
            "criteria",
            "criteria_file",
            "text_cap",
            "text_mode",
            "image_dim",
        ],
    )
    def test_changed_inputs_reject_real_checkpoint_provenance(self, change, capsys, tmp_path):
        ds, ocr = make_ds(n=2, models=("a", "b"))
        flags = ["--no-adaptive", "--checkpoint-every", "0"]
        rubric = tmp_path / "rubric.txt"
        if change == "criteria_file":
            rubric.write_text("Custom rubric. A={ocr_text_a} B={ocr_text_b}")
            flags += ["--criteria-file", str(rubric)]
        _, published, _ = _run_judge(flags, ds, ocr, stamp_existing_provenance=False)
        if change == "ocr_text":
            ds._columns["col_a"][0] = "Changed OCR transcription for the same source page"
        elif change == "judge":
            flags += ["--model", "different-judge"]
        elif change == "criteria":
            flags += ["--criteria", "table-fidelity"]
        elif change == "criteria_file":
            # Same file name, new content: the prompt hash changes.
            rubric.write_text("A NEW rubric. A={ocr_text_a} B={ocr_text_b}")
        elif change == "text_cap":
            flags += ["--max-ocr-text-len", "5000"]
        elif change == "text_mode":
            flags += ["--judge-text-mode", "raw"]
        elif change == "image_dim":
            flags += ["--judge-image-dim", "2048"]
        else:
            flags += ["--split", "validation"]
        judge = FakeJudge()
        with pytest.raises(SystemExit):
            _run_judge(
                flags,
                ds,
                ocr,
                existing=self._saved_results(published),
                judge=judge,
                stamp_existing_provenance=False,
                checkpoint_resume=True,
            )
        assert judge.judged == 0
        assert "resume provenance mismatch" in capsys.readouterr().out

    def test_default_judge_change_names_previous_judge(self, capsys):
        """A board judged with an earlier default fails closed and names that judge."""
        import json

        from ocr_bench.publish import hash_judge_specs

        old = "novita:org/old-default"
        ds, ocr = make_ds(n=2, models=("a", "b"))
        flags = ["--no-adaptive", "--checkpoint-every", "0"]
        _, published, _ = _run_judge(
            [*flags, "--model", old], ds, ocr, stamp_existing_provenance=False
        )
        judge = FakeJudge()
        with pytest.raises(SystemExit):
            _run_judge(
                flags,
                ds,
                ocr,
                existing=self._saved_results(published),
                judge=judge,
                stamp_existing_provenance=False,
                checkpoint_resume=True,
                existing_meta_override=[
                    {
                        "judge_models": json.dumps([old]),
                        "judge_spec_hashes": json.dumps(hash_judge_specs([old])),
                    }
                ],
            )
        assert judge.judged == 0
        out = " ".join(capsys.readouterr().out.split())  # undo console line wrapping
        assert "resume provenance mismatch" in out
        assert f"--model {old}" in out
        assert f"--judge-model {old}" in out

    def test_comparisons_only_checkpoint_resumes_from_row_provenance(self):
        ds, ocr = make_ds(n=4, models=("a", "b"))
        _, first_publish, _ = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            stamp_existing_provenance=False,
        )
        rows = first_publish.call_args.args[1].comparison_log[:2]
        existing = [
            ComparisonResult(
                sample_idx=row["sample_idx"],
                model_a=row["model_a"],
                model_b=row["model_b"],
                winner=row["winner"],
                shown_first=row.get("shown_first", ""),
                judge_model=row.get("judge_model", ""),
                finish_reason=row.get("finish_reason", ""),
                col_a=row["col_a"],
                col_b=row["col_b"],
                provenance_hash=row["provenance_hash"],
            )
            for row in rows
        ]

        judge, _, _ = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            existing=existing,
            stamp_existing_provenance=False,
            checkpoint_resume=True,
        )
        # 4 samples x 2 orders = 8 total; 2 already checkpointed -> 6 remaining.
        assert judge.judged == 6

    def test_missing_provenance_requires_full_rejudge(self, capsys):
        ds, ocr = make_ds(n=2, models=("a", "b"))
        existing = [
            ComparisonResult(
                sample_idx=0,
                model_a="model-a",
                model_b="model-b",
                winner="A",
                col_a="col_a",
                col_b="col_b",
            )
        ]
        with pytest.raises(SystemExit) as exc:
            _run_judge(
                ["--no-adaptive", "--checkpoint-every", "0"],
                ds,
                ocr,
                existing=existing,
                stamp_existing_provenance=False,
            )
        assert exc.value.code == 1
        assert "lack resume provenance" in capsys.readouterr().out

    def test_mismatched_provenance_requires_full_rejudge(self, capsys):
        ds, ocr = make_ds(n=2, models=("a", "b"))
        existing = [
            ComparisonResult(
                sample_idx=0,
                model_a="model-a",
                model_b="model-b",
                winner="A",
                col_a="col_a",
                col_b="col_b",
                provenance_hash="different-run",
            )
        ]
        with pytest.raises(SystemExit) as exc:
            _run_judge(
                ["--no-adaptive", "--checkpoint-every", "0"],
                ds,
                ocr,
                existing=existing,
                stamp_existing_provenance=False,
            )
        assert exc.value.code == 1
        assert "resume provenance mismatch" in capsys.readouterr().out

    def test_matching_checkpoint_hash_overrides_stale_completed_metadata(self):
        ds, ocr = make_ds(n=2, models=("a", "b"))
        existing = [
            ComparisonResult(
                sample_idx=0,
                model_a="model-a",
                model_b="model-b",
                winner="A",
                col_a="col_a",
                col_b="col_b",
            )
        ]
        stale_metadata = [
            {
                "criteria": "default",
                "prompt_hash": prompt_hash(CRITERIA_PROFILES["default"]),
                "judge_text_mode": "raw",
                "max_ocr_text_len": 1000,
                "judge_image_dim": 512,
            }
        ]

        judge, m_publish, _ = _run_judge(
            [
                "--single-order",
                "--criteria",
                "table-fidelity",
                "--no-adaptive",
                "--checkpoint-every",
                "0",
            ],
            ds,
            ocr,
            existing=existing,
            existing_meta_override=stale_metadata,
        )

        assert judge.judged == 1
        m_publish.assert_called_once()

    def test_resume_tops_up_partial_pairs(self):
        # A prior (checkpointed) run judged (model-a, model-b) on samples 0-3
        # only. Relaunch WITHOUT --full-rejudge: (pair, sample)-level skip means
        # (a,b) is topped up on samples 4-9, and (a,c)/(b,c) run on all 10.
        ds, ocr = make_ds(n=10)
        existing = [
            ComparisonResult(sample_idx=i, model_a="model-a", model_b="model-b", winner="A")
            for i in range(4)
        ]
        judge, m_publish, _ = _run_judge(
            ["--single-order", "--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            existing=existing,
        )
        # (a,b): 6 remaining samples + (a,c),(b,c): 10 each = 26.
        assert judge.judged == 26
        # (a,b) is topped up, not frozen — but only on the not-yet-judged samples.
        ab = ("model-a", "model-b")
        ab_samples = {s for (pair, s) in judge.pair_samples if pair == ab}
        assert ab_samples == {4, 5, 6, 7, 8, 9}
        m_publish.assert_called_once()

    def test_resume_fully_judged_pair_not_rejudged(self):
        # A pair judged on ALL samples is skipped entirely (nothing to top up).
        ds, ocr = make_ds(n=10)
        existing = [
            ComparisonResult(sample_idx=i, model_a="model-a", model_b="model-b", winner="A")
            for i in range(10)
        ]
        judge, _, _ = _run_judge(
            ["--single-order", "--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            existing=existing,
        )
        # Only (a,c) and (b,c) remain: 20.
        assert judge.judged == 20
        assert ("model-a", "model-b") not in judge.pairs_seen

    def test_full_rejudge_ignores_existing(self):
        ds, ocr = make_ds(n=10)
        existing = [
            ComparisonResult(sample_idx=i, model_a="model-a", model_b="model-b", winner="A")
            for i in range(4)
        ]
        judge, _, _ = _run_judge(
            ["--single-order", "--no-adaptive", "--full-rejudge", "--checkpoint-every", "0"],
            ds,
            ocr,
            existing=existing,
        )
        # --full-rejudge drops the skip map, so all 3 pairs x 10 samples = 30.
        assert judge.judged == 30
        assert ("model-a", "model-b") in judge.pairs_seen


class TestFullRejudge:
    """--full-rejudge never loads existing results, so changed settings run."""

    _DEFAULT_HASH = prompt_hash(CRITERIA_PROFILES["default"])

    def _run(self, argv_extra, *, existing, existing_meta):
        """Drive cmd_judge with a 2-model dataset, catching a guard SystemExit."""
        ds, ocr = make_ds(n=4, models=("a", "b"))
        judge = FakeJudge()
        argv = [
            "judge",
            "user/ds",
            "--columns",
            *ocr.keys(),
            "--save-results",
            "user/results",
            "--no-adaptive",
            "--checkpoint-every",
            "0",
            *argv_extra,
        ]
        args = build_parser().parse_args(argv)
        for result in existing:
            result.col_a = result.col_a or "col_a"
            result.col_b = result.col_b or "col_b"
        exit_code: int | str | None = None
        with (
            patch.object(cli, "load_flat_dataset", return_value=(ds, ocr)),
            patch.object(cli, "parse_judge_spec", return_value=judge),
            patch.object(cli, "load_existing_comparisons", return_value=existing),
            patch.object(cli, "load_existing_metadata", return_value=existing_meta),
            patch.object(cli, "publish_results") as m_publish,
            patch.object(cli, "publish_checkpoint"),
        ):
            try:
                cli.cmd_judge(args)
            except SystemExit as exc:
                exit_code = exc.code
        return judge, m_publish, exit_code

    def _existing_one_pair(self):
        # (model-a, model-b) judged on sample 0 only.
        return [ComparisonResult(sample_idx=0, model_a="model-a", model_b="model-b", winner="A")]

    def test_full_rejudge_bypasses_guard(self):
        # Metadata says default, run requests table-fidelity — normally blocked,
        # but --full-rejudge never loads existing results, so no guard fires.
        _, m_publish, code = self._run(
            ["--criteria", "table-fidelity", "--full-rejudge"],
            existing=self._existing_one_pair(),
            existing_meta=[{"criteria": "default", "prompt_hash": self._DEFAULT_HASH}],
        )
        assert code is None
        m_publish.assert_called_once()
        assert m_publish.call_args.args[2].criteria == "table-fidelity"


class OrderRecordingJudge(FakeJudge):
    """A judge that records which way round it was shown each comparison."""

    def __init__(self):
        super().__init__(winner="tie")
        self.saw_model_b_first: dict[tuple[int, str, str], bool] = {}

    def judge(self, comparisons):
        for comp in comparisons:
            self.saw_model_b_first[(comp.sample_idx, comp.model_a, comp.model_b)] = comp.swapped
        return super().judge(comparisons)


def _published_display_order(m_publish) -> dict[tuple[int, str, str], str]:
    """The ``shown_first`` value of each comparison row passed to publish_results."""
    board = m_publish.call_args.args[1]
    return {
        (row["sample_idx"], row["model_a"], row["model_b"]): row["shown_first"]
        for row in board.comparison_log
    }


class TestDisplayOrderAcrossRuns:
    """The display order of a comparison does not depend on how the run was built."""

    MODELS = ("a", "b", "c", "d")

    def _run(self, flags, **kwargs):
        ds, ocr = make_ds(n=40, models=self.MODELS)
        judge = OrderRecordingJudge()
        _, m_publish, _ = _run_judge(
            ["--single-order", *flags, "--checkpoint-every", "0"], ds, ocr, judge=judge, **kwargs
        )
        return judge, m_publish

    def test_adaptive_batches_match_a_single_pass(self):
        adaptive_judge, adaptive_publish = self._run([])
        single_judge, single_publish = self._run(["--no-adaptive"])
        assert len(adaptive_judge.saw_model_b_first) == 40 * 6
        assert adaptive_judge.saw_model_b_first == single_judge.saw_model_b_first
        assert _published_display_order(adaptive_publish) == _published_display_order(
            single_publish
        )

    def test_published_rows_record_what_the_judge_saw(self):
        judge, m_publish = self._run([])
        published = _published_display_order(m_publish)
        assert set(published.values()) == {"A", "B"}
        assert published == {
            key: "B" if model_b_first else "A"
            for key, model_b_first in judge.saw_model_b_first.items()
        }

    def test_adaptive_batches_do_not_replay_one_order(self):
        # 8 batches of 5 pages. Replaying one order per batch shows each pair
        # the same way round on every 5th page: only 5 distinct decisions.
        judge, _ = self._run([])
        ds_order = cli.judging_order(cli.sample_indices(40, None, 42), 42)
        position_in_batch = {page: n % 5 for n, page in enumerate(ds_order)}
        replayed = 0
        for model_a, model_b in [("model-a", "model-b"), ("model-c", "model-d")]:
            by_position: dict[int, set[bool]] = {}
            for (page, a, b), model_b_first in judge.saw_model_b_first.items():
                if (a, b) == (model_a, model_b):
                    by_position.setdefault(position_in_batch[page], set()).add(model_b_first)
            replayed += all(len(seen) == 1 for seen in by_position.values())
        assert replayed == 0

    def test_resume_keeps_the_order_of_the_remaining_comparisons(self):
        full_judge, _ = self._run([])
        # A first run judged one pair on half of the pages.
        existing = [
            ComparisonResult(sample_idx=page, model_a="model-a", model_b="model-b", winner="tie")
            for page in range(20)
        ]
        resumed_judge, _ = self._run([], existing=existing)
        assert len(resumed_judge.saw_model_b_first) == 40 * 6 - 20
        assert all(
            full_judge.saw_model_b_first[key] == model_b_first
            for key, model_b_first in resumed_judge.saw_model_b_first.items()
        )

    @pytest.mark.parametrize(("flags", "adaptive"), [([], True), (["--no-adaptive"], False)])
    def test_metadata_records_run_mode_and_version(self, flags, adaptive):
        from ocr_bench import __version__

        _, m_publish = self._run(flags)
        metadata = _published_metadata(m_publish)
        assert metadata.adaptive is adaptive
        assert metadata.ocr_bench_version == __version__

    def test_a_refit_with_nothing_to_judge_also_records_run_mode_and_version(self):
        from ocr_bench import __version__

        ds, ocr = make_ds(n=4, models=("a", "b"))
        existing = [
            ComparisonResult(
                sample_idx=page, model_a="model-a", model_b="model-b", winner="A", shown_first="A"
            )
            for page in range(4)
        ]
        judge, m_publish, _ = _run_judge(
            ["--single-order", "--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            existing=existing,
        )
        assert judge.judged == 0
        metadata = _published_metadata(m_publish)
        assert metadata.adaptive is False
        assert metadata.ocr_bench_version == __version__

    def test_resume_says_when_stored_comparisons_have_no_display_order(self, capsys):
        # Rows from a version that did not record the order: the user cannot
        # see from the board that their order may be unbalanced.
        existing = [
            ComparisonResult(sample_idx=page, model_a="model-a", model_b="model-b", winner="tie")
            for page in range(20)
        ]
        self._run([], existing=existing)
        out = " ".join(capsys.readouterr().out.split())  # undo console line wrapping
        assert "20 of them have no recorded display order" in out
        assert "--full-rejudge" in out

    def test_resume_is_quiet_when_every_judged_comparison_has_its_display_order(self, capsys):
        existing = [
            ComparisonResult(
                sample_idx=page, model_a="model-a", model_b="model-b", winner="tie", shown_first="A"
            )
            for page in range(19)
        ]
        # An auto-tie has no display order and is not a row from an older version.
        existing.append(
            ComparisonResult(
                sample_idx=19, model_a="model-a", model_b="model-b", winner="tie", agreement="auto"
            )
        )
        self._run([], existing=existing)
        assert "no recorded display order" not in " ".join(capsys.readouterr().out.split())


class TestBothOrdersAndVoteRows:
    """End-to-end both-order judging, diagnostics, budget resume, and one-row-per-vote juries."""

    @staticmethod
    def _stored_results(m_publish) -> list[ComparisonResult]:
        return [
            ComparisonResult(
                sample_idx=row["sample_idx"],
                model_a=row["model_a"],
                model_b=row["model_b"],
                winner=row["winner"],
                reason=row["reason"],
                agreement=row["agreement"],
                shown_first=row["shown_first"],
                judge_model=row["judge_model"],
                finish_reason=row["finish_reason"],
                col_a=row["col_a"],
                col_b=row["col_b"],
                provenance_hash=row["provenance_hash"],
            )
            for row in m_publish.call_args.args[1].comparison_log
        ]

    def test_both_orders_cancels_position_bias_and_records_diagnostics(self, capsys):
        # FakeJudge(winner="A") ALWAYS picks Output A (whichever output is shown
        # first). In both-order mode every pair hard-flips, cancels to a tie, and
        # leaves both models at 1500 Elo with exact flip/bias diagnostics.
        ds, ocr = make_ds(n=5, models=("a", "b"))
        ds._columns["col_b"][4] = ds._columns["col_a"][4]  # 1 auto-tie on page 4

        class _FinishReasonJudge(FakeJudge):
            def judge(self, comparisons):
                outputs = super().judge(comparisons)
                for out in outputs:
                    out["finish_reason"] = "stop"
                return outputs

        judge, m_publish, _ = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            judge=_FinishReasonJudge(name="pos-biased-judge", winner="A"),
        )
        # 4 distinct pages x 2 orders = 8 judge calls; 1 auto-tie (single row).
        assert judge.judged == 8
        board = m_publish.call_args.args[1]
        assert len(board.comparison_log) == 9
        assert board.elo["model-a"] == pytest.approx(1500.0, abs=1e-6)
        assert board.elo["model-b"] == pytest.approx(1500.0, abs=1e-6)

        judged_rows = [r for r in board.comparison_log if r["agreement"] != "auto"]
        auto_rows = [r for r in board.comparison_log if r["agreement"] == "auto"]
        assert len(judged_rows) == 8
        assert len(auto_rows) == 1
        assert all(r["judge_model"] == "pos-biased-judge" for r in judged_rows)
        assert all(r["finish_reason"] == "stop" for r in judged_rows)
        assert auto_rows[0]["judge_model"] == ""
        assert auto_rows[0]["finish_reason"] == ""
        assert auto_rows[0]["shown_first"] == ""

        meta = _published_metadata(m_publish)
        assert meta.both_orders is True
        assert meta.both_order_pairs == 4
        assert meta.order_consistency == pytest.approx(0.0)
        assert meta.hard_flip_rate == pytest.approx(1.0)
        assert meta.first_shown_win_rate == pytest.approx(1.0)

        out = " ".join(capsys.readouterr().out.split())
        assert "Order bias: 4 both-order pairs" in out
        assert "hard flip rate 100.0%" in out
        assert "first-shown win rate 100.0%" in out

    @pytest.mark.parametrize("budget", [1, 3, 5, 7])
    def test_both_orders_odd_budget_no_dangling_auto_ties_and_resumes_cleanly(self, budget):
        # Mix judgeable pairs and auto-ties on 8 pages with 3 models; odd budgets
        # split both-order pairs mid-pair. Resuming must complete only the missing
        # second order and never leak dangling trailing auto-ties.
        def dataset():
            ds, ocr = make_ds(n=8, models=("a", "b", "c"))
            order = cli.judging_order(cli.sample_indices(8, None, 42), 42)
            for page in order[1::2]:
                ds._columns["col_b"][page] = ds._columns["col_a"][page]
            return ds, ocr

        def row_keys(results):
            return sorted(
                (r.sample_idx, r.model_a, r.model_b, r.shown_first, r.agreement, r.judge_model)
                for r in results
            )

        ds, ocr = dataset()
        _, one_run, _ = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            judge=NameOrderJudge(),
            stamp_existing_provenance=False,
        )
        expected = row_keys(self._stored_results(one_run))
        # 4 pages x 3 pairs x 2 orders + 4 pages x (2 pairs x 2 orders + 1 auto-tie)
        # = 40 judged + 4 auto-ties.
        assert sum(1 for k in expected if k[4] == "auto") == 4
        assert sum(1 for k in expected if k[4] != "auto") == 40

        existing: list[ComparisonResult] = []
        total_calls = 0
        for _ in range(50):
            ds, ocr = dataset()
            judge, m_publish, _ = _run_judge(
                ["--no-adaptive", "--max-comparisons", str(budget), "--checkpoint-every", "0"],
                ds,
                ocr,
                existing=existing,
                judge=NameOrderJudge(),
                stamp_existing_provenance=False,
                checkpoint_resume=True,
            )
            total_calls += judge.judged
            existing = self._stored_results(m_publish)
            if judge.judged == 0:
                break
        assert total_calls == 40
        assert row_keys(existing) == expected

    def test_both_orders_provenance_fails_closed_against_single_order_repo(self, capsys):
        ds, ocr = make_ds(n=2, models=("a", "b"))
        # 1) Create a single-order repo.
        _, single_publish, _ = _run_judge(
            ["--single-order", "--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            stamp_existing_provenance=False,
        )
        single_rows = self._stored_results(single_publish)
        single_meta = [build_metadata_row(_published_metadata(single_publish))]

        # 2) Resuming in default both-order mode fails closed with a clear hint.
        with pytest.raises(SystemExit) as exc:
            _run_judge(
                ["--no-adaptive", "--checkpoint-every", "0"],
                ds,
                ocr,
                existing=single_rows,
                existing_meta_override=single_meta,
                stamp_existing_provenance=False,
            )
        assert exc.value.code == 1
        out = " ".join(capsys.readouterr().out.split())
        assert "resume provenance mismatch" in out
        assert "--single-order" in out

        # 3) Resuming with --single-order succeeds with 0 judge calls.
        judge, _, _ = _run_judge(
            ["--single-order", "--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            existing=single_rows,
            existing_meta_override=single_meta,
            stamp_existing_provenance=False,
        )
        assert judge.judged == 0

        # 4) Conversely, resuming a both-order repo with --single-order fails closed.
        _, both_publish, _ = _run_judge(
            ["--no-adaptive", "--checkpoint-every", "0"],
            ds,
            ocr,
            stamp_existing_provenance=False,
        )
        both_rows = self._stored_results(both_publish)
        both_meta = [build_metadata_row(_published_metadata(both_publish))]
        with pytest.raises(SystemExit) as exc2:
            _run_judge(
                ["--single-order", "--no-adaptive", "--checkpoint-every", "0"],
                ds,
                ocr,
                existing=both_rows,
                existing_meta_override=both_meta,
                stamp_existing_provenance=False,
            )
        assert exc2.value.code == 1
        out2 = " ".join(capsys.readouterr().out.split())
        assert "resume provenance mismatch" in out2
        assert "--both-orders" in out2

    def test_jury_emits_one_row_per_vote_and_resumes_only_missing_judge_vote(self):
        ds, ocr = make_ds(n=2, models=("a", "b"))

        class _JudgeOne(FakeJudge):
            def __init__(self):
                super().__init__(name="org/judge-1", winner="A")

            def judge(self, comparisons):
                outputs = super().judge(comparisons)
                for comp, out in zip(comparisons, outputs, strict=True):
                    # Always picks model-a (canonical A)
                    out["winner"] = "B" if comp.swapped else "A"
                    out["reason"] = "j1 prefers model-a"
                    out["finish_reason"] = "stop"
                return outputs

        class _JudgeTwoPartialFail(FakeJudge):
            def __init__(self, fail_swapped_on_page_1: bool):
                super().__init__(name="org/judge-2", winner="A")
                self.fail_swapped_on_page_1 = fail_swapped_on_page_1

            def judge(self, comparisons):
                outputs = super().judge(comparisons)
                for comp, out in zip(comparisons, outputs, strict=True):
                    if self.fail_swapped_on_page_1 and comp.sample_idx == 1 and comp.swapped:
                        out.clear()
                        continue
                    # Disagrees on page 0 (picks model-b), agrees on page 1 (picks model-a).
                    if comp.sample_idx == 0:
                        out["winner"] = "A" if comp.swapped else "B"
                    else:
                        out["winner"] = "B" if comp.swapped else "A"
                    out["reason"] = "j2 verdict"
                    out["finish_reason"] = "stop"
                return outputs

        # Run 1: j2 fails on (page=1, swapped=True) -> 7 valid vote rows out of 8 calls.
        j1_run1 = _JudgeOne()
        j2_run1 = _JudgeTwoPartialFail(fail_swapped_on_page_1=True)
        judges_iter = iter([j1_run1, j2_run1])
        argv = [
            "judge",
            "user/ds",
            "--columns",
            *ocr,
            "--model",
            "org/judge-1",
            "--model",
            "org/judge-2",
            "--save-results",
            "user/results",
            "--no-adaptive",
            "--checkpoint-every",
            "0",
        ]
        with (
            patch.object(cli, "load_flat_dataset", return_value=(ds, ocr)),
            patch.object(cli, "parse_judge_spec", side_effect=lambda *_a, **_k: next(judges_iter)),
            patch.object(cli, "load_existing_comparisons", return_value=[]),
            patch.object(cli, "load_existing_metadata", return_value=[]),
            patch.object(cli, "publish_results") as m_pub1,
            patch.object(cli, "publish_checkpoint"),
        ):
            cli.cmd_judge(build_parser().parse_args(argv))

        assert j1_run1.judged == 4
        assert j2_run1.judged == 4
        run1_log = m_pub1.call_args.args[1].comparison_log
        assert len(run1_log) == 7  # one row per valid vote
        meta1 = _published_metadata(m_pub1)
        assert meta1.total_comparisons == 8
        assert meta1.valid_comparisons == 7
        # Page 0: j1 and j2 disagreed -> agreement "1/2" on each row.
        page0_rows = [r for r in run1_log if r["sample_idx"] == 0]
        assert len(page0_rows) == 4
        assert all(r["agreement"] == "1/2" for r in page0_rows)
        # Page 1, shown_first="A": j1 and j2 agreed -> "2/2".
        page1_a = [r for r in run1_log if r["sample_idx"] == 1 and r["shown_first"] == "A"]
        assert len(page1_a) == 2
        assert all(r["agreement"] == "2/2" for r in page1_a)

        # Run 2 (resume): j1 must NOT be called at all; j2 must be called ONLY once
        # for the single missing (page=1, shown_first="B") vote!
        existing_rows = self._stored_results(m_pub1)
        j1_run2 = _JudgeOne()
        j2_run2 = _JudgeTwoPartialFail(fail_swapped_on_page_1=False)
        judges_iter2 = iter([j1_run2, j2_run2])
        with (
            patch.object(cli, "load_flat_dataset", return_value=(ds, ocr)),
            patch.object(cli, "parse_judge_spec", side_effect=lambda *_a, **_k: next(judges_iter2)),
            patch.object(cli, "load_existing_comparisons", return_value=existing_rows),
            patch.object(cli, "load_existing_metadata", return_value=[build_metadata_row(meta1)]),
            patch.object(cli, "publish_results") as m_pub2,
            patch.object(cli, "publish_checkpoint"),
        ):
            cli.cmd_judge(build_parser().parse_args(argv))

        assert j1_run2.judged == 0
        assert j2_run2.judged == 1
        run2_log = m_pub2.call_args.args[1].comparison_log
        assert len(run2_log) == 8
        new_row = run2_log[-1]
        assert new_row["sample_idx"] == 1
        assert new_row["shown_first"] == "B"
        assert new_row["judge_model"] == "org/judge-2"
        assert new_row["agreement"] == "2/2"  # agreed with existing j1 vote on (page=1, B)
        # Previously stored j1 row on (page=1, B) must also refresh from "1/2" -> "2/2".
        page1_b = [r for r in run2_log if r["sample_idx"] == 1 and r["shown_first"] == "B"]
        assert len(page1_b) == 2
        assert all(r["agreement"] == "2/2" for r in page1_b)

    def test_fatal_jury_error_does_not_checkpoint_under_full_rejudge(self):
        """P0 regression: --full-rejudge disables checkpoints, even on fatal jury abort."""
        from ocr_bench.backends import FatalJudgeError

        ds = FakeDataset(
            2,
            {
                "model-a": [f"model-a text page {i}" * 3 for i in range(2)],
                "model-b": [f"model-b text page {i}" * 3 for i in range(2)],
            },
        )
        ocr = {"model-a": "model-a", "model-b": "model-b"}

        class _OkJudge(FakeJudge):
            def __init__(self):
                super().__init__(name="org/judge-1", winner="A")

        class _FatalJudge(FakeJudge):
            def __init__(self):
                super().__init__(name="org/judge-2", winner="A")

            def judge(self, comparisons):
                raise FatalJudgeError("org/judge-2: 401 unauthorized")

        for extra_flags, expect_checkpoint in [
            (["--full-rejudge"], False),
            (["--checkpoint-every", "0"], False),
            (["--checkpoint-every", "500"], True),
        ]:
            judges_iter = iter([_OkJudge(), _FatalJudge()])
            argv = [
                "judge",
                "user/ds",
                "--columns",
                *ocr,
                "--model",
                "org/judge-1",
                "--model",
                "org/judge-2",
                "--save-results",
                "user/results",
                "--no-adaptive",
                *extra_flags,
            ]
            with (
                patch.object(cli, "load_flat_dataset", return_value=(ds, ocr)),
                patch.object(
                    cli,
                    "parse_judge_spec",
                    side_effect=lambda *_a, _it=judges_iter, **_k: next(_it),
                ),
                patch.object(cli, "load_existing_comparisons", return_value=[]),
                patch.object(cli, "load_existing_metadata", return_value=[]),
                patch.object(cli, "publish_results") as m_pub,
                patch.object(cli, "publish_checkpoint") as m_ckpt,
                pytest.raises(FatalJudgeError),
            ):
                cli.cmd_judge(build_parser().parse_args(argv))
            assert m_pub.call_count == 0
            assert (m_ckpt.call_count > 0) is expect_checkpoint

    def test_exact_batch_boundary_budget_drops_trailing_auto_ties_when_more_work_exists(self):
        """Exact budget match on batch 1 drops trailing auto-ties if batch 2 needs calls."""
        from ocr_bench.judge import judging_order

        # Build 6 pages where in visiting order (seed=42, batch_size=5):
        # pages 0..1 are distinct (4 both-order calls == budget), pages 2..4 are
        # identical auto-ties in batch 1, and page 5 (batch 2) is distinct.
        n = 6
        order = judging_order(list(range(n)), seed=42)
        texts_a = [""] * n
        texts_b = [""] * n
        for pos, idx in enumerate(order):
            if pos in (0, 1, 5):
                texts_a[idx] = f"distinct alpha text on page {idx} " * 3
                texts_b[idx] = f"distinct beta text on page {idx} " * 3
            else:
                same = f"identical text on page {idx} " * 3
                texts_a[idx] = same
                texts_b[idx] = same

        ds = FakeDataset(n, {"model-a": texts_a, "model-b": texts_b})
        ocr = {"model-a": "model-a", "model-b": "model-b"}
        judge = FakeJudge(winner="A")
        argv = [
            "judge",
            "user/ds",
            "--columns",
            *ocr,
            "--model",
            "org/judge",
            "--seed",
            "42",
            "--concurrency",
            "5",
            "--no-adaptive",
            "--max-comparisons",
            "4",
            "--save-results",
            "user/results",
            "--checkpoint-every",
            "0",
        ]
        with (
            patch.object(cli, "load_flat_dataset", return_value=(ds, ocr)),
            patch.object(cli, "parse_judge_spec", return_value=judge),
            patch.object(cli, "load_existing_comparisons", return_value=[]),
            patch.object(cli, "load_existing_metadata", return_value=[]),
            patch.object(cli, "publish_results") as m_pub,
            patch.object(cli, "publish_checkpoint"),
        ):
            cli.cmd_judge(build_parser().parse_args(argv))

        assert judge.judged == 4
        meta = _published_metadata(m_pub)
        assert meta.budget_exhausted is True
        assert meta.auto_tied == 0
        published_log = m_pub.call_args.args[1].comparison_log
        assert len(published_log) == 4
        assert all(r["agreement"] != "auto" for r in published_log)

    def test_adaptive_resume_does_not_stop_before_repairing_later_incomplete_jury_pages(self):
        """Adaptive stopping must wait until later batches repair partial stored jury votes."""
        from ocr_bench.judge import judging_order

        n = 20
        order = judging_order(list(range(n)), seed=42)
        first_batch_pages = set(order[:5])
        ds = FakeDataset(
            n,
            {
                "model-a": [f"model-a text on page {i} " * 3 for i in range(n)],
                "model-b": [f"model-b text on page {i} " * 3 for i in range(n)],
            },
        )
        ocr = {"model-a": "model-a", "model-b": "model-b"}

        class _AlwaysModelA(FakeJudge):
            def __init__(self, name: str):
                super().__init__(name=name, winner="A")

            def judge(self, comparisons):
                outputs = super().judge(comparisons)
                for comp, out in zip(comparisons, outputs, strict=True):
                    out["winner"] = "B" if comp.swapped else "A"
                return outputs

        class _FailAll(FakeJudge):
            def __init__(self, name: str):
                super().__init__(name=name, winner="A")

            def judge(self, comparisons):
                self.judged += len(comparisons)
                return [{} for _ in comparisons]

        class _Batch1AThenB(FakeJudge):
            def __init__(self, name: str):
                super().__init__(name=name, winner="A")

            def judge(self, comparisons):
                outputs = super().judge(comparisons)
                for comp, out in zip(comparisons, outputs, strict=True):
                    pick_a = comp.sample_idx in first_batch_pages
                    if pick_a:
                        out["winner"] = "B" if comp.swapped else "A"
                    else:
                        out["winner"] = "A" if comp.swapped else "B"
                return outputs

        base_argv = [
            "judge",
            "user/ds",
            "--columns",
            *ocr,
            "--seed",
            "42",
            "--model",
            "org/j1",
            "--model",
            "org/j2",
            "--model",
            "org/j3",
            "--model",
            "org/j4",
            "--save-results",
            "user/results",
            "--checkpoint-every",
            "0",
        ]

        # Run 1 (--no-adaptive): j1 picks model-a on all 20 pages; j2..j4 fail.
        run1_judges = iter(
            [_AlwaysModelA("org/j1"), _FailAll("org/j2"), _FailAll("org/j3"), _FailAll("org/j4")]
        )
        with (
            patch.object(cli, "load_flat_dataset", return_value=(ds, ocr)),
            patch.object(
                cli, "parse_judge_spec", side_effect=lambda *_a, _it=run1_judges, **_k: next(_it)
            ),
            patch.object(cli, "load_existing_comparisons", return_value=[]),
            patch.object(cli, "load_existing_metadata", return_value=[]),
            patch.object(cli, "publish_results") as m_pub1,
            patch.object(cli, "publish_checkpoint"),
        ):
            cli.cmd_judge(build_parser().parse_args([*base_argv, "--no-adaptive"]))

        existing_rows = self._stored_results(m_pub1)
        meta1 = _published_metadata(m_pub1)
        assert len(existing_rows) == 40

        # Run 2 (adaptive resume): j2..j4 recover, pick model-a on batch 1, model-b on pages 6..20.
        # Must NOT stop after batch 1 — must repair all 20 pages so model-b wins.
        j1_r2 = _AlwaysModelA("org/j1")
        j2_r2 = _Batch1AThenB("org/j2")
        j3_r2 = _Batch1AThenB("org/j3")
        j4_r2 = _Batch1AThenB("org/j4")
        run2_judges = iter([j1_r2, j2_r2, j3_r2, j4_r2])
        with (
            patch.object(cli, "load_flat_dataset", return_value=(ds, ocr)),
            patch.object(
                cli, "parse_judge_spec", side_effect=lambda *_a, _it=run2_judges, **_k: next(_it)
            ),
            patch.object(cli, "load_existing_comparisons", return_value=existing_rows),
            patch.object(cli, "load_existing_metadata", return_value=[build_metadata_row(meta1)]),
            patch.object(cli, "publish_results") as m_pub2,
            patch.object(cli, "publish_checkpoint"),
        ):
            cli.cmd_judge(build_parser().parse_args(base_argv))

        assert j1_r2.judged == 0
        assert j2_r2.judged == 40
        assert j3_r2.judged == 40
        assert j4_r2.judged == 40
        final_board = m_pub2.call_args.args[1]
        assert final_board.elo["model-b"] > final_board.elo["model-a"]
