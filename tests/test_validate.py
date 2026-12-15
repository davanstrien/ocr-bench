"""Tests for ocr_bench.validate — agreement stats, comparison ordering, persistence."""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from ocr_bench.validate import (
    AgreementStats,
    _agreement_banner,
    _has_overlapping_cis,
    _is_split_jury,
    build_validation_comparisons,
    comparison_key,
    compute_agreement,
    compute_human_elo,
    load_annotations,
    save_annotations,
)


# --- Test data ---
def _make_comparison_row(
    idx: int = 0,
    model_a: str = "model-a",
    model_b: str = "model-b",
    winner: str = "A",
    agreement: str = "2/2",
) -> dict:
    return {
        "sample_idx": idx,
        "model_a": model_a,
        "model_b": model_b,
        "winner": winner,
        "reason": "Model A is better",
        "agreement": agreement,
        "text_a": f"Text from {model_a}",
        "text_b": f"Text from {model_b}",
        "col_a": "col_a",
        "col_b": "col_b",
    }


SAMPLE_ROWS = [
    _make_comparison_row(0, winner="A", agreement="2/2"),
    _make_comparison_row(1, winner="B", agreement="1/2"),  # split jury
    _make_comparison_row(2, winner="tie", agreement="2/2"),
    _make_comparison_row(3, winner="A", agreement="2/2"),
    _make_comparison_row(4, winner="B", agreement="1/2"),  # split jury
]


class TestIsSplitJury:
    def test_unanimous(self):
        assert not _is_split_jury("2/2")
        assert not _is_split_jury("3/3")

    def test_split(self):
        assert _is_split_jury("1/2")
        assert _is_split_jury("1/3")
        assert _is_split_jury("2/3")

    def test_single_judge(self):
        assert not _is_split_jury("1/1")

    def test_empty(self):
        assert not _is_split_jury("")

    def test_none(self):
        assert not _is_split_jury(None)


class TestAgreementStats:
    def test_agreement_rate(self):
        stats = AgreementStats(agree=7, soft_disagree=2, hard_disagree=1, total=10)
        assert stats.agreement_rate == pytest.approx(0.7)

    def test_soft_disagreements_are_not_agreement(self):
        stats = AgreementStats(agree=0, soft_disagree=20, hard_disagree=0, total=20)
        assert stats.agreement_rate == 0.0
        assert stats.soft_disagree_rate == 1.0

    def test_hard_disagree_rate(self):
        stats = AgreementStats(agree=7, soft_disagree=0, hard_disagree=3, total=10)
        assert stats.hard_disagree_rate == pytest.approx(0.3)

    def test_zero_total(self):
        stats = AgreementStats()
        assert stats.agreement_rate == 0.0
        assert stats.hard_disagree_rate == 0.0


class TestBuildValidationComparisons:
    def test_builds_correct_count(self):
        comps = build_validation_comparisons(SAMPLE_ROWS, n=3)
        assert len(comps) == 3

    def test_builds_all_when_no_limit(self):
        comps = build_validation_comparisons(SAMPLE_ROWS)
        assert len(comps) == 5

    def test_split_jury_first_when_prioritized(self):
        comps = build_validation_comparisons(SAMPLE_ROWS, prioritize_splits=True)
        # First two should be the split jury rows (indices 1 and 4 in original)
        split_ids = [i for i, c in enumerate(comps) if _is_split_jury(c.agreement)]
        non_split_ids = [i for i, c in enumerate(comps) if not _is_split_jury(c.agreement)]
        # All split-jury should come before non-split
        if split_ids and non_split_ids:
            assert max(split_ids) < min(non_split_ids)

    def test_comparison_ids_sequential(self):
        comps = build_validation_comparisons(SAMPLE_ROWS)
        ids = [c.comparison_id for c in comps]
        assert ids == list(range(len(comps)))

    def test_display_text_swapped(self):
        # With a fixed seed across 5 rows, we must get both swapped and unswapped comparisons
        comps = build_validation_comparisons(SAMPLE_ROWS, seed=42)
        swapped_count = sum(1 for c in comps if c.swapped)
        not_swapped_count = sum(1 for c in comps if not c.swapped)
        assert swapped_count > 0 and not_swapped_count > 0

    def test_swapped_text_matches(self):
        comps = build_validation_comparisons(SAMPLE_ROWS, seed=42)
        for c in comps:
            if c.swapped:
                assert c.display_text_a == c.text_b
                assert c.display_text_b == c.text_a
            else:
                assert c.display_text_a == c.text_a
                assert c.display_text_b == c.text_b

    def test_skips_auto_ties(self):
        rows = [
            _make_comparison_row(0, winner="A", agreement="2/2"),
            _make_comparison_row(1, winner="tie", agreement="auto"),
            _make_comparison_row(2, winner="B", agreement="1/2"),
        ]
        comps = build_validation_comparisons(rows)
        assert len(comps) == 2
        assert all(c.agreement != "auto" for c in comps)
        assert {c.sample_idx for c in comps} == {0, 2}

    def test_handles_none_agreement(self):
        row = _make_comparison_row(0, winner="A")
        row["agreement"] = None
        comps = build_validation_comparisons([row])
        assert len(comps) == 1
        assert comps[0].agreement == "1/1"

    def test_swaps_reason_references_for_display(self):
        rows = [
            {
                **_make_comparison_row(i, winner="A", agreement="2/2"),
                "reason": "Output A is sharper than Output B.",
            }
            for i in range(5)
        ]
        comps = build_validation_comparisons(rows, seed=42)
        swapped = [c for c in comps if c.swapped]
        unswapped = [c for c in comps if not c.swapped]
        assert swapped and unswapped
        assert swapped[0].display_reason == "Output B is sharper than Output A."
        assert swapped[0].reason == "Output A is sharper than Output B."
        assert unswapped[0].display_reason == "Output A is sharper than Output B."


class TestGroupedBothOrderAndJuryValidation:
    """Multiple vote rows for the same page-pair collapse to one validation card."""

    def test_both_order_consistent_emits_single_card_with_full_agreement(self):
        rows = [
            {
                **_make_comparison_row(0, winner="A", agreement="1/1"),
                "shown_first": "A",
                "judge_model": "org/j1",
                "reason": "Output A is cleaner.",
            },
            {
                **_make_comparison_row(0, winner="A", agreement="1/1"),
                "shown_first": "B",
                "judge_model": "org/j1",
                "reason": "Output A has fewer errors.",
            },
        ]
        comps = build_validation_comparisons(rows, seed=0)
        assert len(comps) == 1
        comp = comps[0]
        assert comp.winner == "A"
        assert comp.agreement == "2/2"
        assert not _is_split_jury(comp.agreement)
        assert "org/j1" in comp.reason
        assert "Output A is cleaner." in comp.reason
        assert "Output A has fewer errors." in comp.reason

    def test_both_order_hard_flip_resolves_to_tie_with_zero_agreement_and_prioritizes_split(self):
        rows = [
            # Page 0: consistent A win (2/2)
            {**_make_comparison_row(0, winner="A", agreement="1/1"), "shown_first": "A"},
            {**_make_comparison_row(0, winner="A", agreement="1/1"), "shown_first": "B"},
            # Page 1: hard flip (A then B) -> consensus tie, agreement 0/2 (prioritized!)
            {
                **_make_comparison_row(1, winner="A", agreement="1/1"),
                "shown_first": "A",
                "reason": "Preferred Output A when shown first.",
            },
            {
                **_make_comparison_row(1, winner="B", agreement="1/1"),
                "shown_first": "B",
                "reason": "Preferred Output B when shown first.",
            },
        ]
        comps = build_validation_comparisons(rows, prioritize_splits=True, seed=0)
        assert len(comps) == 2
        # Hard flip (0/2) is prioritized ahead of consistent (2/2)
        assert comps[0].sample_idx == 1
        assert comps[0].winner == "tie"
        assert comps[0].agreement == "0/2"
        assert _is_split_jury(comps[0].agreement)
        assert comps[1].sample_idx == 0
        assert comps[1].winner == "A"
        assert comps[1].agreement == "2/2"

        # Human voting "tie" on the hard-flip card agrees with the consensus!
        anns = [_make_annotation(comps[0], "tie", winner_model="tie")]
        stats = compute_agreement(anns, comps)
        assert stats.total == 1
        assert stats.agree == 1
        assert stats.hard_disagree == 0

    def test_both_order_soft_flip_resolves_to_winner_with_half_agreement(self):
        rows = [
            {**_make_comparison_row(0, winner="A", agreement="1/1"), "shown_first": "A"},
            {**_make_comparison_row(0, winner="tie", agreement="1/1"), "shown_first": "B"},
        ]
        comps = build_validation_comparisons(rows, seed=0)
        assert len(comps) == 1
        assert comps[0].winner == "A"
        assert comps[0].agreement == "1/2"
        assert _is_split_jury(comps[0].agreement)

    def test_three_judge_two_to_one_split_resolves_to_majority_and_grades_accurately(self):
        # 2-1 jury where the dissenting "B" row comes LAST — previously dict
        # overwrite silently graded human agreement against only the last row!
        rows = [
            {
                **_make_comparison_row(0, winner="A", agreement="2/3"),
                "judge_model": "j1",
                "shown_first": "A",
                "reason": "j1 picked Output A.",
            },
            {
                **_make_comparison_row(0, winner="A", agreement="2/3"),
                "judge_model": "j2",
                "shown_first": "A",
                "reason": "j2 picked Output A.",
            },
            {
                **_make_comparison_row(0, winner="B", agreement="1/3"),
                "judge_model": "j3",
                "shown_first": "A",
                "reason": "j3 picked Output B.",
            },
        ]
        comps = build_validation_comparisons(rows, seed=0)
        assert len(comps) == 1
        comp = comps[0]
        assert comp.winner == "A"
        assert comp.agreement == "2/3"
        assert _is_split_jury(comp.agreement)
        assert all(j in comp.reason for j in ("j1", "j2", "j3"))

        # Human picks model-a -> must be counted as AGREE (not hard disagree against j3!)
        vote = "B" if comp.swapped else "A"
        stats = compute_agreement([_make_annotation(comp, vote, winner_model=comp.model_a)], comps)
        assert stats.total == 1
        assert stats.agree == 1
        assert stats.hard_disagree == 0

    def test_reversed_model_pair_rows_align_winner_and_reason_in_same_group(self):
        # Row 1 has (model-a, model-b) with winner="A" (model-a won).
        # Row 2 has reversed (model-b, model-a) with winner="B" (model-a ALSO won!).
        rows = [
            {
                **_make_comparison_row(
                    0, model_a="model-a", model_b="model-b", winner="A", agreement="1/1"
                ),
                "shown_first": "A",
                "reason": "Output A captures the header.",
            },
            {
                **_make_comparison_row(
                    0, model_a="model-b", model_b="model-a", winner="B", agreement="1/1"
                ),
                "shown_first": "A",  # model-b was shown first in row 2
                "reason": "Output B captures the header.",
            },
        ]
        comps = build_validation_comparisons(rows, seed=0)
        assert len(comps) == 1
        comp = comps[0]
        assert comp.model_a == "model-a"
        assert comp.model_b == "model-b"
        assert comp.winner == "A"
        assert comp.agreement == "2/2"
        # Row 2's reason was aligned to anchor (model-a = Output A) before combining
        assert comp.reason.count("Output A captures the header.") == 2
        assert "Output B first: Output A" in comp.reason
        if comp.swapped:
            assert comp.display_reason.count("Output B captures the header.") == 2
            assert "Output A first: Output B" in comp.display_reason


class TestFocusPairsPrioritization:
    """Focus-pairs: overlapping-CI comparisons should come first."""

    # Two models with overlapping CIs, two with resolved (non-overlapping)
    LEADERBOARD = [
        {"model": "model-a", "elo": 1600, "elo_low": 1550, "elo_high": 1650},
        {"model": "model-b", "elo": 1620, "elo_low": 1570, "elo_high": 1670},  # overlaps with a
        {"model": "model-c", "elo": 1400, "elo_low": 1380, "elo_high": 1420},  # resolved vs a,b
    ]

    def _rows_with_models(self) -> list[dict]:
        """Rows spanning overlapping (a vs b) and resolved (a vs c) pairs."""
        return [
            _make_comparison_row(0, model_a="model-a", model_b="model-c", agreement="2/2"),
            _make_comparison_row(1, model_a="model-a", model_b="model-b", agreement="2/2"),
            _make_comparison_row(2, model_a="model-a", model_b="model-c", agreement="1/2"),
            _make_comparison_row(3, model_a="model-a", model_b="model-b", agreement="1/2"),
        ]

    def test_overlapping_pairs_come_first(self):
        rows = self._rows_with_models()
        comps = build_validation_comparisons(
            rows, leaderboard_rows=self.LEADERBOARD, prioritize_splits=True
        )
        # Overlapping pair is a-vs-b. With 4-tier ordering:
        # tier 1: overlap+split (row 3: a-b, 1/2)
        # tier 2: overlap+unanimous (row 1: a-b, 2/2)
        # tier 3: resolved+split (row 2: a-c, 1/2)
        # tier 4: resolved+unanimous (row 0: a-c, 2/2)
        models = [(c.model_a, c.model_b) for c in comps]
        # First two should be a-vs-b (overlapping)
        assert models[0] == ("model-a", "model-b")
        assert models[1] == ("model-a", "model-b")
        # Last two should be a-vs-c (resolved)
        assert models[2] == ("model-a", "model-c")
        assert models[3] == ("model-a", "model-c")

    def test_split_jury_before_unanimous_within_overlap_tier(self):
        rows = self._rows_with_models()
        comps = build_validation_comparisons(
            rows, leaderboard_rows=self.LEADERBOARD, prioritize_splits=True
        )
        # Within overlap tier: split (1/2) before unanimous (2/2)
        assert _is_split_jury(comps[0].agreement)
        assert not _is_split_jury(comps[1].agreement)
        # Within resolved tier: split before unanimous
        assert _is_split_jury(comps[2].agreement)
        assert not _is_split_jury(comps[3].agreement)

    def test_no_leaderboard_falls_back(self):
        """Without leaderboard data, ordering falls back to split-first only."""
        rows = self._rows_with_models()
        comps_with = build_validation_comparisons(
            rows, leaderboard_rows=self.LEADERBOARD, prioritize_splits=True
        )
        comps_without = build_validation_comparisons(
            rows, leaderboard_rows=None, prioritize_splits=True
        )
        # Without CI data, all splits come first regardless of model pair
        split_ids = [i for i, c in enumerate(comps_without) if _is_split_jury(c.agreement)]
        non_split_ids = [i for i, c in enumerate(comps_without) if not _is_split_jury(c.agreement)]
        assert max(split_ids) < min(non_split_ids)
        # With CI data, ordering is different (overlap takes precedence)
        models_with = [(c.model_a, c.model_b) for c in comps_with]
        models_without = [(c.model_a, c.model_b) for c in comps_without]
        assert models_with != models_without

    def test_leaderboard_without_ci_falls_back(self):
        """Leaderboard rows without elo_low/elo_high => no CI map => fallback."""
        rows = self._rows_with_models()
        leaderboard_no_ci = [
            {"model": "model-a", "elo": 1600},
            {"model": "model-b", "elo": 1620},
        ]
        comps = build_validation_comparisons(
            rows, leaderboard_rows=leaderboard_no_ci, prioritize_splits=True
        )
        # Should fall back to split-first ordering (no CI data extracted)
        split_ids = [i for i, c in enumerate(comps) if _is_split_jury(c.agreement)]
        non_split_ids = [i for i, c in enumerate(comps) if not _is_split_jury(c.agreement)]
        assert max(split_ids) < min(non_split_ids)


class TestHasOverlappingCIs:
    def test_overlapping(self):
        ci_map = {"a": (1550, 1650), "b": (1570, 1670)}
        assert _has_overlapping_cis("a", "b", ci_map)

    def test_non_overlapping(self):
        ci_map = {"a": (1550, 1650), "c": (1380, 1420)}
        assert not _has_overlapping_cis("a", "c", ci_map)

    def test_missing_model_assumes_overlapping(self):
        ci_map = {"a": (1550, 1650)}
        assert _has_overlapping_cis("a", "unknown", ci_map)

    def test_touching_boundary_is_overlapping(self):
        # Consistent with elo.rankings_resolved (hi_of_lower >= lo_of_higher)
        ci_map = {"a": (1500, 1600), "b": (1600, 1700)}
        assert _has_overlapping_cis("a", "b", ci_map)


class TestComparisonKey:
    def test_canonical_pair_order(self):
        assert comparison_key(5, "model-b", "model-a") == (5, "model-a", "model-b")
        assert comparison_key(5, "model-a", "model-b") == (5, "model-a", "model-b")


def _make_annotation(comp, human_vote: str, *, winner_model: str | None = None) -> dict:
    ann = {
        "comparison_id": comp.comparison_id,
        "sample_idx": comp.sample_idx,
        "model_a": comp.model_a,
        "model_b": comp.model_b,
        "swapped": comp.swapped,
        "winner": human_vote,
    }
    if winner_model is not None:
        ann["winner_model"] = winner_model
    return ann


class TestComputeAgreement:
    def _make_comps_and_anns(self):
        rows = [
            _make_comparison_row(0, winner="A"),
            _make_comparison_row(1, winner="B"),
            _make_comparison_row(2, winner="tie"),
        ]
        comps = build_validation_comparisons(rows, prioritize_splits=False, seed=0)
        return comps

    def test_perfect_agreement(self):
        comps = self._make_comps_and_anns()
        anns = []
        for c in comps:
            if c.swapped:
                if c.winner == "A":
                    human_vote = "B"
                elif c.winner == "B":
                    human_vote = "A"
                else:
                    human_vote = "tie"
            else:
                human_vote = c.winner
            anns.append(_make_annotation(c, human_vote))

        stats = compute_agreement(anns, comps)
        assert stats.agree == 3
        assert stats.soft_disagree == 0
        assert stats.hard_disagree == 0

    def test_soft_disagree(self):
        rows = [_make_comparison_row(0, winner="A")]
        comps = build_validation_comparisons(rows, prioritize_splits=False, seed=0)
        c = comps[0]
        anns = [_make_annotation(c, "tie", winner_model="tie")]
        stats = compute_agreement(anns, comps)
        assert stats.soft_disagree == 1
        assert stats.hard_disagree == 0

    def test_hard_disagree(self):
        rows = [_make_comparison_row(0, winner="A")]
        comps = build_validation_comparisons(rows, prioritize_splits=False, seed=0)
        c = comps[0]
        human_vote = "A" if c.swapped else "B"
        anns = [_make_annotation(c, human_vote, winner_model=c.model_b)]
        stats = compute_agreement(anns, comps)
        assert stats.hard_disagree == 1

    def test_empty_annotations(self):
        rows = [_make_comparison_row(0)]
        comps = build_validation_comparisons(rows)
        stats = compute_agreement([], comps)
        assert stats.total == 0

    def test_matches_by_content_key_across_reordering_and_swap_changes(self):
        rows = [
            _make_comparison_row(0, winner="A", agreement="2/2"),
            _make_comparison_row(1, winner="B", agreement="1/2"),
        ]
        comps_v1 = build_validation_comparisons(rows, prioritize_splits=False, seed=1)
        # Reordered with splits prioritized and a different seed (changes comparison_id & swapped)
        comps_v2 = build_validation_comparisons(rows, prioritize_splits=True, seed=99)

        # Human agrees with judge in v1's display order and saves winner_model
        anns = []
        for c in comps_v1:
            if c.winner == "A":
                winner_model = c.model_a
                vote = "B" if c.swapped else "A"
            else:
                winner_model = c.model_b
                vote = "A" if c.swapped else "B"
            anns.append(_make_annotation(c, vote, winner_model=winner_model))

        stats = compute_agreement(anns, comps_v2)
        assert stats.total == 2
        assert stats.agree == 2

    def test_ignores_invalid_winners_and_deduplicates_by_latest(self):
        rows = [_make_comparison_row(0, winner="A")]
        comps = build_validation_comparisons(rows, prioritize_splits=False, seed=0)
        c = comps[0]
        anns = [
            _make_annotation(c, "tie", winner_model="tie"),  # earlier soft disagree
            _make_annotation(c, "INVALID"),  # ignored
            _make_annotation(c, "B" if c.swapped else "A", winner_model=c.model_a),  # latest agrees
        ]
        stats = compute_agreement(anns, comps)
        assert stats.total == 1
        assert stats.agree == 1
        assert stats.soft_disagree == 0


class TestComputeHumanElo:
    def test_computes_elo_and_respects_n_bootstrap_zero(self):
        rows = [
            _make_comparison_row(0, model_a="alpha", model_b="beta", winner="A"),
            _make_comparison_row(1, model_a="alpha", model_b="beta", winner="A"),
            _make_comparison_row(2, model_a="alpha", model_b="beta", winner="B"),
        ]
        comps = build_validation_comparisons(rows, prioritize_splits=False, seed=42)
        # Human picks alpha on all 3 samples
        anns = [_make_annotation(c, "B" if c.swapped else "A", winner_model="alpha") for c in comps]

        board = compute_human_elo(anns, comps, n_bootstrap=0)
        assert board is not None
        assert board.elo["alpha"] > board.elo["beta"]
        assert board.wins["alpha"] == 3
        assert board.losses["beta"] == 3
        assert board.elo_ci == {}

    def test_stable_content_key_after_reordering(self):
        rows = [
            _make_comparison_row(10, model_a="alpha", model_b="beta", winner="A", agreement="2/2"),
            _make_comparison_row(11, model_a="alpha", model_b="beta", winner="B", agreement="1/2"),
        ]
        comps_initial = build_validation_comparisons(rows, prioritize_splits=False, seed=3)
        comps_reordered = build_validation_comparisons(rows, prioritize_splits=True, seed=77)
        assert comps_initial[0].sample_idx != comps_reordered[0].sample_idx

        anns = [
            _make_annotation(c, "B" if c.swapped else "A", winner_model="alpha")
            for c in comps_initial
        ]
        # Give stale/wrong comparison_id to prove matching ignores comparison_id
        for ann in anns:
            ann["comparison_id"] = 999

        board = compute_human_elo(anns, comps_reordered, n_bootstrap=0)
        assert board is not None
        assert board.wins["alpha"] == 2
        assert board.wins["beta"] == 0

    def test_ignores_invalid_winners_and_deduplicates_latest(self):
        rows = [_make_comparison_row(0, model_a="alpha", model_b="beta", winner="A")]
        comps = build_validation_comparisons(rows, prioritize_splits=False, seed=0)
        c = comps[0]
        anns = [
            _make_annotation(c, "B" if c.swapped else "A", winner_model="alpha"),
            _make_annotation(c, "BOGUS", winner_model="alpha"),
            _make_annotation(c, "A" if c.swapped else "B", winner_model="beta"),
        ]
        board = compute_human_elo(anns, comps, n_bootstrap=0)
        assert board is not None
        assert board.wins["beta"] == 1
        assert board.wins["alpha"] == 0

    def test_returns_none_when_no_valid_annotations(self):
        rows = [_make_comparison_row(0, model_a="alpha", model_b="beta", winner="A")]
        comps = build_validation_comparisons(rows, prioritize_splits=False, seed=0)
        assert compute_human_elo([], comps, n_bootstrap=0) is None
        assert (
            compute_human_elo([_make_annotation(comps[0], "invalid")], comps, n_bootstrap=0) is None
        )


class TestAnnotationPersistence:
    def test_save_load_roundtrip(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name

        try:
            metadata = {"test": True, "n": 5}
            annotations = [
                {"comparison_id": 0, "winner": "A", "timestamp": "2026-01-01T00:00:00Z"},
                {"comparison_id": 1, "winner": "B", "timestamp": "2026-01-01T00:01:00Z"},
            ]
            save_annotations(path, metadata, annotations)

            loaded_meta, loaded_anns = load_annotations(path)
            assert loaded_meta == metadata
            assert loaded_anns == annotations
        finally:
            os.unlink(path)

    def test_load_nonexistent_returns_empty(self):
        meta, anns = load_annotations("/tmp/nonexistent-file-abc123.json")
        assert meta == {}
        assert anns == []

    def test_atomic_write(self, tmp_path):
        path = tmp_path / "annotations.json"
        save_annotations(str(path), {"repo": "user/res"}, [{"id": 1}])

        # No temporary files left behind in directory
        assert [p.name for p in tmp_path.iterdir()] == ["annotations.json"]
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["annotations"] == [{"id": 1}]


class TestAgreementBanner:
    def test_empty_stats(self):
        stats = AgreementStats()
        assert _agreement_banner(stats) == ""

    def test_basic_stats(self):
        stats = AgreementStats(agree=5, soft_disagree=2, hard_disagree=1, total=8)
        banner = _agreement_banner(stats)
        assert "Agree: 5" in banner
        assert "Soft: 2" in banner
        assert "Hard: 1" in banner

    def test_confidence_message_for_high_disagreement(self):
        stats = AgreementStats(agree=5, soft_disagree=0, hard_disagree=10, total=15)
        banner = _agreement_banner(stats)
        assert "not be calibrated" in banner

    def test_no_reliability_claim_without_hard_disagreements(self):
        stats = AgreementStats(agree=0, soft_disagree=20, hard_disagree=0, total=20)
        banner = _agreement_banner(stats)
        assert "reliable" not in banner
        assert "trustworthy" not in banner


class TestUnevenOrderValidationConsensus:
    """Validation consensus matches Bradley-Terry order-balanced averaging."""

    def test_uneven_jury_votes_match_bt_tie_and_winner(self):
        # Order A: A, A, A (mean 1.0); Order B: B (mean 0.0) -> BT mean 0.5 -> tie.
        tie_rows = [
            {
                "sample_idx": 0,
                "model_a": "m1",
                "model_b": "m2",
                "winner": "A",
                "shown_first": "A",
                "judge_model": f"j{i}",
                "reason": "a",
                "text_a": "text a",
                "text_b": "text b",
            }
            for i in range(1, 4)
        ] + [
            {
                "sample_idx": 0,
                "model_a": "m1",
                "model_b": "m2",
                "winner": "B",
                "shown_first": "B",
                "judge_model": "j1",
                "reason": "b",
                "text_a": "text a",
                "text_b": "text b",
            }
        ]
        comps = build_validation_comparisons(tie_rows, seed=0)
        assert len(comps) == 1
        assert comps[0].winner == "tie"

        # Order A: A, A, tie (mean 5/6); Order B: B (mean 0.0) -> BT mean 5/12 -> B.
        flip_rows = [dict(r) for r in tie_rows]
        flip_rows[2]["winner"] = "tie"
        comps_flip = build_validation_comparisons(flip_rows, seed=0)
        assert len(comps_flip) == 1
        assert comps_flip[0].winner == "B"
