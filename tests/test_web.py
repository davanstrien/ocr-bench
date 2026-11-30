"""Tests for the FastAPI + HTMX viewer."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

SAMPLE_LEADERBOARD = [
    {"model": "DeepSeek-OCR", "elo": 1539, "wins": 5, "losses": 2, "ties": 1, "win_pct": 63},
    {"model": "LightOnOCR-2", "elo": 1530, "wins": 4, "losses": 3, "ties": 1, "win_pct": 50},
]

SAMPLE_COMPARISONS = [
    {
        "sample_idx": 0,
        "model_a": "DeepSeek-OCR",
        "model_b": "LightOnOCR-2",
        "winner": "A",
        "reason": "more complete",
        "agreement": "2/2",
        "text_a": "OCR text from DeepSeek",
        "text_b": "OCR text from LightOn",
        "col_a": "ocr_deepseek",
        "col_b": "ocr_lighton",
    },
    {
        "sample_idx": 1,
        "model_a": "DeepSeek-OCR",
        "model_b": "LightOnOCR-2",
        "winner": "tie",
        "reason": "similar quality",
        "agreement": "2/2",
        "text_a": "Same text A",
        "text_b": "Same text B",
        "col_a": "ocr_deepseek",
        "col_b": "ocr_lighton",
    },
    {
        "sample_idx": 2,
        "model_a": "DeepSeek-OCR",
        "model_b": "LightOnOCR-2",
        "winner": "B",
        "reason": "better formatting",
        "agreement": "1/2",
        "text_a": "Text A sample 2",
        "text_b": "Text B sample 2",
        "col_a": "ocr_deepseek",
        "col_b": "ocr_lighton",
    },
]


@pytest.fixture
def client(tmp_path):
    """Create a test client with mocked Hub data."""
    with (
        patch("ocr_bench.web._latest_revision", return_value="rev-abc"),
        patch("ocr_bench.web.load_results") as mock_load,
        patch("ocr_bench.web._load_source_metadata") as mock_meta,
        patch("ocr_bench.web.load_annotations") as mock_ann,
    ):
        mock_load.return_value = ([dict(r) for r in SAMPLE_LEADERBOARD], SAMPLE_COMPARISONS)
        mock_meta.return_value = {}
        mock_ann.return_value = ({}, [])

        from ocr_bench.web import create_app

        app = create_app(
            "user/test-results",
            output_path=str(tmp_path / "annotations.json"),
        )
        yield TestClient(app)


@pytest.fixture
def read_only_client():
    """Create a read-only Space-mode test client with mocked Hub data."""
    with (
        patch("ocr_bench.web._latest_revision", return_value="rev-abc"),
        patch("ocr_bench.web.load_results") as mock_load,
        patch("ocr_bench.web._load_source_metadata") as mock_meta,
        patch("ocr_bench.web.load_annotations") as mock_ann,
    ):
        mock_load.return_value = ([dict(r) for r in SAMPLE_LEADERBOARD], SAMPLE_COMPARISONS)
        mock_meta.return_value = {}
        mock_ann.return_value = ({}, [])

        from ocr_bench.web import create_app

        app = create_app("user/test-results", read_only=True)
        # Read-only mode must never touch local annotation files
        mock_ann.assert_not_called()
        yield TestClient(app)


class TestIndex:
    def test_redirects_to_leaderboard(self, client):
        resp = client.get("/", follow_redirects=False)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/leaderboard"


class TestLeaderboard:
    def test_renders_leaderboard(self, client):
        resp = client.get("/leaderboard")
        assert resp.status_code == 200
        assert "DeepSeek-OCR" in resp.text
        assert "LightOnOCR-2" in resp.text
        assert "1539" in resp.text

    def test_has_judge_elo_column(self, client):
        resp = client.get("/leaderboard")
        assert "Judge ELO" in resp.text

    def test_failed_model_is_visible_but_unranked(self, client):
        client.app.state.viewer.leaderboard_rows.append(
            {
                "model": "BrokenOCR",
                "elo": None,
                "wins": 0,
                "losses": 0,
                "ties": 0,
                "win_pct": None,
                "status": "failed",
                "failed_outputs": 10,
            }
        )
        resp = client.get("/leaderboard")
        assert resp.status_code == 200
        assert "BrokenOCR" in resp.text
        assert "FAILED" in resp.text
        assert "None" not in resp.text

    def test_parses_m_k_b_and_moe_params_for_chart_and_pins_cdn_and_light_colors(self, tmp_path):
        leaderboard = [
            {
                "model": "SmallOCR",
                "params": "34.5M",
                "elo": 1480,
                "wins": 2,
                "losses": 3,
                "ties": 0,
                "win_pct": 40,
            },
            {
                "model": "MidOCR",
                "params": "900M",
                "elo": 1510,
                "wins": 3,
                "losses": 2,
                "ties": 0,
                "win_pct": 60,
            },
            {
                "model": "MoEOCR",
                "params": "3B-A1B",
                "elo": 1540,
                "wins": 4,
                "losses": 1,
                "ties": 0,
                "win_pct": 80,
            },
            {
                "model": "TinyOCR",
                "params": "500K",
                "elo": 1450,
                "wins": 1,
                "losses": 4,
                "ties": 0,
                "win_pct": 20,
            },
        ]
        with (
            patch("ocr_bench.web._latest_revision", return_value="rev-1"),
            patch("ocr_bench.web.load_results", return_value=(leaderboard, SAMPLE_COMPARISONS)),
            patch("ocr_bench.web._load_source_metadata", return_value={}),
            patch("ocr_bench.web.load_annotations", return_value=({}, [])),
        ):
            from ocr_bench.web import _parse_params_billions, create_app

            assert _parse_params_billions("34.5M") == pytest.approx(0.0345)
            assert _parse_params_billions("900M") == pytest.approx(0.9)
            assert _parse_params_billions("500K") == pytest.approx(0.0005)
            assert _parse_params_billions("3B-A1B") == pytest.approx(3.0)
            assert _parse_params_billions("n/a") is None

            tc = TestClient(create_app("user/test", output_path=str(tmp_path / "ann.json")))
            resp = tc.get("/leaderboard")
            assert resp.status_code == 200
            assert "0.0345" in resp.text
            assert "0.9" in resp.text
            assert "0.0005" in resp.text
            assert "chart.js@4.4.8" in resp.text
            assert "chartjs-plugin-datalabels@2.2.0" in resp.text
            assert "rgba(0, 0, 0, 0.08)" in resp.text
            assert "rgba(255,255,255,0.1)" not in resp.text

    def test_leaderboard_computes_human_elo_without_bootstrap(self, client):
        with patch("ocr_bench.web.save_annotations"):
            client.post("/vote/0", data={"winner": "A"})

        with patch(
            "ocr_bench.web.compute_human_elo",
            wraps=__import__(
                "ocr_bench.validate", fromlist=["compute_human_elo"]
            ).compute_human_elo,
        ) as spy:
            resp = client.get("/leaderboard")

        assert resp.status_code == 200
        assert "Human ELO" in resp.text
        spy.assert_called_once()
        assert spy.call_args.kwargs.get("n_bootstrap") == 0


class TestComparisonsPage:
    def test_renders_page(self, client):
        resp = client.get("/comparisons")
        assert resp.status_code == 200
        # Should be in blind state — no model names visible as column headers
        assert "comparison-container" in resp.text

    def test_has_filter_dropdowns(self, client):
        resp = client.get("/comparisons")
        assert 'name="winner"' in resp.text
        assert 'name="model"' in resp.text

    def test_has_keyboard_data_attributes(self, client):
        resp = client.get("/comparisons")
        assert 'data-nav="prev"' in resp.text or 'data-nav="next"' in resp.text
        assert 'data-vote="A"' in resp.text
        assert 'data-vote="B"' in resp.text
        assert 'data-vote="tie"' in resp.text
        assert 'data-action="reveal"' in resp.text


class TestComparisonNavigation:
    def test_renders_first_comparison(self, client):
        resp = client.get("/comparisons/0")
        assert resp.status_code == 200
        assert "1 of" in resp.text

    def test_renders_second_comparison(self, client):
        resp = client.get("/comparisons/1")
        assert resp.status_code == 200
        assert "2 of" in resp.text

    def test_clamps_out_of_bounds(self, client):
        resp = client.get("/comparisons/999")
        assert resp.status_code == 200
        # Should clamp to last valid index (3 comparisons -> "3 of 3")
        assert "3 of 3" in resp.text

    def test_blind_state_no_model_names(self, client):
        resp = client.get("/comparisons/0")
        # In blind state, should show "A" and "B", not model names
        assert ">A</h3>" in resp.text
        assert ">B</h3>" in resp.text

    def test_keyboard_handler_ignores_modifiers_and_guards_active_element(self, client):
        resp = client.get("/comparisons")
        assert "e.ctrlKey || e.metaKey || e.altKey" in resp.text
        assert "active && active.tagName" in resp.text


class TestVote:
    def test_records_vote_returns_revealed(self, client):
        with patch("ocr_bench.web.save_annotations"):
            resp = client.post("/vote/0", data={"winner": "A"})
        assert resp.status_code == 200
        # Should now show model names (revealed)
        assert "DeepSeek-OCR" in resp.text and "LightOnOCR-2" in resp.text
        # Should have HX-Trigger for stats refresh
        assert resp.headers.get("HX-Trigger") == "vote-recorded"

    def test_vote_shows_agreement(self, client):
        comp = client.app.state.viewer.validation_comps[0]
        # Force deterministic unswapped state and vote matching comp.winner
        comp.swapped = False
        with patch("ocr_bench.web.save_annotations"):
            resp = client.post("/vote/0", data={"winner": comp.winner})
        assert resp.status_code == 200
        assert 'class="agreement agreed">agreed<' in resp.text
        assert "hard disagree" not in resp.text
        assert "soft disagree" not in resp.text

    def test_vote_shows_hard_disagree(self, client):
        comp = client.app.state.viewer.validation_comps[0]
        comp.swapped = False
        opposite = "B" if comp.winner == "A" else "A"
        with patch("ocr_bench.web.save_annotations"):
            resp = client.post("/vote/0", data={"winner": opposite})
        assert resp.status_code == 200
        assert 'class="agreement hard-disagree">hard disagree<' in resp.text

    def test_double_vote_is_idempotent(self, client):
        with patch("ocr_bench.web.save_annotations") as mock_save:
            resp1 = client.post("/vote/0", data={"winner": "A"})
            resp2 = client.post("/vote/0", data={"winner": "B"})
        assert resp1.status_code == 200
        assert resp2.status_code == 200
        # Must not persist a second time or overwrite the first recorded vote
        assert mock_save.call_count == 1
        assert len(client.app.state.viewer.annotations) == 1
        assert client.app.state.viewer.annotations[0]["winner"] == "A"
        assert "You: A" in resp2.text

    def test_vote_invalid_index(self, client):
        resp = client.post("/vote/999", data={"winner": "A"})
        assert resp.status_code == 404

    @pytest.mark.parametrize("bad_winner", ["C", "", "invalid", "a"])
    def test_vote_rejects_invalid_winner(self, client, bad_winner):
        with patch("ocr_bench.web.save_annotations") as mock_save:
            resp = client.post("/vote/0", data={"winner": bad_winner})
        assert resp.status_code == 400
        mock_save.assert_not_called()
        assert client.app.state.viewer.annotations == []

    def test_vote_rejects_cross_origin_origin_header(self, client):
        with patch("ocr_bench.web.save_annotations") as mock_save:
            resp = client.post(
                "/vote/0",
                data={"winner": "A"},
                headers={"Origin": "https://evil.example"},
            )
        assert resp.status_code == 403
        mock_save.assert_not_called()

    def test_vote_rejects_null_origin_and_cross_origin_referer(self, client):
        with patch("ocr_bench.web.save_annotations") as mock_save:
            r1 = client.post("/vote/0", data={"winner": "A"}, headers={"Origin": "null"})
            r2 = client.post(
                "/vote/0",
                data={"winner": "A"},
                headers={"Referer": "https://evil.example/form"},
            )
        assert r1.status_code == 403
        assert r2.status_code == 403
        mock_save.assert_not_called()

    def test_vote_allows_same_origin_header(self, client):
        with patch("ocr_bench.web.save_annotations") as mock_save:
            resp = client.post(
                "/vote/0",
                data={"winner": "A"},
                headers={"Origin": "http://testserver"},
            )
        assert resp.status_code == 200
        assert mock_save.call_count == 1

    def test_vote_unswaps_correctly(self, client):
        """Votes on unswapped vs swapped comparisons record exact winner_model."""
        comp0 = client.app.state.viewer.validation_comps[0]
        comp1 = client.app.state.viewer.validation_comps[1]
        comp0.swapped = False
        comp1.swapped = True

        with patch("ocr_bench.web.save_annotations") as mock_save:
            resp0 = client.post("/vote/0", data={"winner": "A"})
            resp1 = client.post("/vote/1", data={"winner": "A"})

        assert resp0.status_code == 200
        assert resp1.status_code == 200
        assert mock_save.call_count == 2
        _, _, annotations = mock_save.call_args[0]
        assert len(annotations) == 2
        # Unswapped: display A -> model_a
        assert annotations[0]["winner"] == "A"
        assert annotations[0]["winner_model"] == comp0.model_a
        # Swapped: display A -> model_b
        assert annotations[1]["winner"] == "A"
        assert annotations[1]["winner_model"] == comp1.model_b

    def test_resumed_annotation_matches_by_content_key(self, tmp_path):
        """Saved annotations with stale comparison_id still match by content key."""
        saved = [
            {
                "comparison_id": 999,  # stale index from an earlier sort
                "sample_idx": 0,
                "model_a": "DeepSeek-OCR",
                "model_b": "LightOnOCR-2",
                "swapped": False,
                "winner": "A",
                "winner_model": "DeepSeek-OCR",
            }
        ]
        with (
            patch("ocr_bench.web._latest_revision", return_value="rev-1"),
            patch(
                "ocr_bench.web.load_results", return_value=(SAMPLE_LEADERBOARD, SAMPLE_COMPARISONS)
            ),
            patch("ocr_bench.web._load_source_metadata", return_value={}),
            patch("ocr_bench.web.load_annotations", return_value=({}, saved)),
            patch("ocr_bench.web.save_annotations") as mock_save,
        ):
            from ocr_bench.web import create_app

            app = create_app("user/test-results", output_path=str(tmp_path / "ann.json"))
            tc = TestClient(app)
            # Find index of sample_idx=0
            idx = next(
                i for i, c in enumerate(app.state.viewer.validation_comps) if c.sample_idx == 0
            )
            resp = tc.post(f"/vote/{idx}", data={"winner": "B"})
            assert resp.status_code == 200
            # Already voted by content key -> must NOT save again
            mock_save.assert_not_called()


class TestReadOnlySpaceMode:
    def test_post_vote_rejected_with_403(self, read_only_client):
        with patch("ocr_bench.web.save_annotations") as mock_save:
            resp = read_only_client.post("/vote/0", data={"winner": "A"})
        assert resp.status_code == 403
        mock_save.assert_not_called()

    def test_comparisons_hides_vote_buttons_but_keeps_reveal(self, read_only_client):
        resp = read_only_client.get("/comparisons")
        assert resp.status_code == 200
        assert 'data-vote="A"' not in resp.text
        assert 'data-vote="B"' not in resp.text
        assert 'data-vote="tie"' not in resp.text
        assert 'data-action="reveal"' in resp.text

        reveal_resp = read_only_client.get("/reveal/0")
        assert reveal_resp.status_code == 200
        assert "DeepSeek-OCR" in reveal_resp.text
        assert "Judge:" in reveal_resp.text
        assert 'data-vote="A"' not in reveal_resp.text

    def test_leaderboard_subtitle_accurate_for_read_only(self, read_only_client):
        resp = read_only_client.get("/leaderboard")
        assert resp.status_code == 200
        assert "Human votes are stored locally for this session only" not in resp.text
        assert "vote yourself" not in resp.text


class TestReveal:
    def test_reveal_shows_verdict(self, client):
        resp = client.get("/reveal/0")
        assert resp.status_code == 200
        # Should show model names
        assert "DeepSeek-OCR" in resp.text or "LightOnOCR-2" in resp.text

    def test_reveal_keeps_vote_buttons(self, client):
        resp = client.get("/reveal/0")
        assert resp.status_code == 200
        assert 'data-vote="A"' in resp.text

    def test_reveal_invalid_index(self, client):
        resp = client.get("/reveal/999")
        assert resp.status_code == 404


class TestFilter:
    def test_filter_by_winner(self, client):
        resp = client.get("/comparisons/filter?winner=A")
        assert resp.status_code == 200
        assert "1 of 1" in resp.text
        assert "OCR text from DeepSeek" in resp.text
        assert "Text A sample 2" not in resp.text

    def test_filter_by_model(self, tmp_path):
        comparisons = [
            *SAMPLE_COMPARISONS,
            {
                "sample_idx": 3,
                "model_a": "ThirdModel",
                "model_b": "LightOnOCR-2",
                "winner": "A",
                "reason": "cleaner layout",
                "agreement": "2/2",
                "text_a": "Unique text from ThirdModel",
                "text_b": "LightOn text sample 3",
                "col_a": "ocr_third",
                "col_b": "ocr_lighton",
            },
        ]
        with (
            patch("ocr_bench.web._latest_revision", return_value="rev-1"),
            patch("ocr_bench.web.load_results", return_value=(SAMPLE_LEADERBOARD, comparisons)),
            patch("ocr_bench.web._load_source_metadata", return_value={}),
            patch("ocr_bench.web.load_annotations", return_value=({}, [])),
        ):
            from ocr_bench.web import create_app

            tc = TestClient(create_app("user/test", output_path=str(tmp_path / "ann.json")))
            resp = tc.get("/comparisons/filter?model=ThirdModel")
            assert resp.status_code == 200
            assert "1 of 1" in resp.text
            assert "Unique text from ThirdModel" in resp.text

    def test_filter_does_not_mutate_shared_state_between_requests(self, client):
        # Visitor A filters down to 1 item
        r_filtered = client.get("/comparisons/filter?winner=A")
        assert "1 of 1" in r_filtered.text
        # Visitor B navigates unfiltered — must still see all 3 items
        r_unfiltered = client.get("/comparisons/1")
        assert "2 of 3" in r_unfiltered.text

    def test_filter_url_encoding_and_forwarding_on_vote_and_reveal(self, tmp_path):
        special_model = "org/Model+v1&foo#2"
        comparisons = [
            {
                "sample_idx": 0,
                "model_a": special_model,
                "model_b": "LightOnOCR-2",
                "winner": "A",
                "reason": "clean",
                "agreement": "2/2",
                "text_a": "Text 0",
                "text_b": "Other 0",
                "col_a": "a",
                "col_b": "b",
            },
            {
                "sample_idx": 1,
                "model_a": special_model,
                "model_b": "LightOnOCR-2",
                "winner": "A",
                "reason": "clean",
                "agreement": "2/2",
                "text_a": "Text 1",
                "text_b": "Other 1",
                "col_a": "a",
                "col_b": "b",
            },
        ]
        with (
            patch("ocr_bench.web._latest_revision", return_value="rev-1"),
            patch("ocr_bench.web.load_results", return_value=(SAMPLE_LEADERBOARD, comparisons)),
            patch("ocr_bench.web._load_source_metadata", return_value={}),
            patch("ocr_bench.web.load_annotations", return_value=({}, [])),
            patch("ocr_bench.web.save_annotations"),
        ):
            from ocr_bench.web import create_app

            tc = TestClient(create_app("user/test", output_path=str(tmp_path / "ann.json")))
            # Jinja autoescapes & -> &amp; in HTML attributes while quote() encodes / + & #
            encoded_qs_html = "winner=A&amp;model=org%2FModel%2Bv1%26foo%232"
            resp = tc.get("/comparisons/filter", params={"winner": "A", "model": special_model})
            assert resp.status_code == 200
            assert "1 of 2" in resp.text
            assert f'hx-get="/comparisons/1?{encoded_qs_html}"' in resp.text
            assert f'hx-post="/vote/0?{encoded_qs_html}"' in resp.text
            assert f'hx-get="/reveal/0?{encoded_qs_html}"' in resp.text

            # Reveal forwards filters onto nav and vote links
            rev = tc.get("/reveal/0", params={"winner": "A", "model": special_model})
            assert rev.status_code == 200
            assert f'hx-get="/comparisons/1?{encoded_qs_html}"' in rev.text
            assert f'hx-post="/vote/0?{encoded_qs_html}"' in rev.text

            # Vote forwards filters onto auto-advance next_url
            voted = tc.post(
                "/vote/0",
                params={"winner": "A", "model": special_model},
                data={"winner": "A"},
            )
            assert voted.status_code == 200
            assert f'hx-get="/comparisons/1?{encoded_qs_html}"' in voted.text

            # Following the encoded link resolves the second filtered comparison
            next_resp = tc.get("/comparisons/1?winner=A&model=org%2FModel%2Bv1%26foo%232")
            assert next_resp.status_code == 200
            assert "2 of 2" in next_resp.text

    def test_filter_no_matches(self, client):
        resp = client.get("/comparisons/filter?model=NonexistentModel")
        assert resp.status_code == 200
        assert "No comparisons" in resp.text


class TestStats:
    def test_stats_empty(self, client):
        resp = client.get("/stats")
        assert resp.status_code == 200

    def test_stats_after_vote(self, client):
        with patch("ocr_bench.web.save_annotations"):
            client.post("/vote/0", data={"winner": "A"})
        resp = client.get("/stats")
        assert resp.status_code == 200
        assert "1 vote" in resp.text


class TestImage:
    def test_no_image_loader(self, client):
        resp = client.get("/image/0")
        assert resp.status_code == 404

    def test_image_with_loader(self, tmp_path):
        """Test image endpoint with a mock ImageLoader."""
        from PIL import Image

        mock_img = Image.new("RGB", (10, 10), color="red")

        with (
            patch("ocr_bench.web._latest_revision", return_value="rev-1"),
            patch("ocr_bench.web.load_results") as mock_load,
            patch("ocr_bench.web._load_source_metadata") as mock_meta,
            patch("ocr_bench.web.load_annotations") as mock_ann,
            patch("ocr_bench.web.ImageLoader") as MockLoader,
        ):
            mock_load.return_value = (SAMPLE_LEADERBOARD, SAMPLE_COMPARISONS)
            mock_meta.return_value = {"source_dataset": "user/source", "from_prs": False}
            mock_ann.return_value = ({}, [])
            loader_instance = MagicMock()
            loader_instance.get.return_value = mock_img
            MockLoader.return_value = loader_instance

            from ocr_bench.web import create_app

            app = create_app(
                "user/test-results",
                output_path=str(tmp_path / "ann.json"),
            )
            client = TestClient(app)
            resp = client.get("/image/0")
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "image/png"

            # Out-of-sample and negative indices are rejected before hitting loader
            loader_instance.get.reset_mock()
            assert client.get("/image/99").status_code == 404
            assert client.get("/image/-1").status_code == 404
            loader_instance.get.assert_not_called()

    def test_passes_recorded_source_split_to_image_loader(self, tmp_path):
        with (
            patch("ocr_bench.web._latest_revision", return_value="rev-1") as mock_rev,
            patch("ocr_bench.web.load_results") as mock_load,
            patch("ocr_bench.web._load_source_metadata") as mock_meta,
            patch("ocr_bench.web.load_annotations") as mock_ann,
            patch("ocr_bench.web.ImageLoader") as mock_loader,
        ):
            mock_load.return_value = (SAMPLE_LEADERBOARD, SAMPLE_COMPARISONS)
            mock_meta.return_value = {
                "source_dataset": "user/source",
                "source_split": "validation",
                "from_prs": False,
            }
            mock_ann.return_value = ({}, [])

            from ocr_bench.web import create_app

            create_app(
                "user/test-results",
                output_path=str(tmp_path / "ann.json"),
            )

            mock_rev.assert_called_once_with("user/test-results")
            mock_load.assert_called_once_with("user/test-results", revision="rev-1")
            mock_meta.assert_called_once_with("user/test-results", revision="rev-1")
            mock_loader.assert_called_once_with(
                "user/source",
                from_prs=False,
                source_split="validation",
                source_configs=[],
                source_revisions={},
                allowed_indices=frozenset({0, 1, 2}),
            )

    def test_old_metadata_defaults_source_split_to_train(self, tmp_path):
        with (
            patch("ocr_bench.web._latest_revision", return_value="rev-1"),
            patch("ocr_bench.web.load_results") as mock_load,
            patch("ocr_bench.web._load_source_metadata") as mock_meta,
            patch("ocr_bench.web.load_annotations") as mock_ann,
            patch("ocr_bench.web.ImageLoader") as mock_loader,
        ):
            mock_load.return_value = (SAMPLE_LEADERBOARD, SAMPLE_COMPARISONS)
            mock_meta.return_value = {
                "source_dataset": "user/source",
                "from_prs": False,
            }
            mock_ann.return_value = ({}, [])

            from ocr_bench.web import create_app

            create_app(
                "user/test-results",
                output_path=str(tmp_path / "ann.json"),
            )

            mock_loader.assert_called_once_with(
                "user/source",
                from_prs=False,
                source_split="train",
                source_configs=[],
                source_revisions={},
                allowed_indices=frozenset({0, 1, 2}),
            )

    def test_image_not_found(self, tmp_path):
        """Test image 404 when loader returns None for an allowed index."""
        with (
            patch("ocr_bench.web._latest_revision", return_value="rev-1"),
            patch("ocr_bench.web.load_results") as mock_load,
            patch("ocr_bench.web._load_source_metadata") as mock_meta,
            patch("ocr_bench.web.load_annotations") as mock_ann,
            patch("ocr_bench.web.ImageLoader") as MockLoader,
        ):
            mock_load.return_value = (SAMPLE_LEADERBOARD, SAMPLE_COMPARISONS)
            mock_meta.return_value = {"source_dataset": "user/source"}
            mock_ann.return_value = ({}, [])
            loader_instance = MagicMock()
            loader_instance.get.return_value = None
            MockLoader.return_value = loader_instance

            from ocr_bench.web import create_app

            app = create_app(
                "user/test-results",
                output_path=str(tmp_path / "ann.json"),
            )
            client = TestClient(app)
            resp = client.get("/image/0")
            assert resp.status_code == 404
            loader_instance.get.assert_called_once_with(0)


class TestPairSummaryEscaping:
    """Model names come from dataset columns and are rendered with `| safe`."""

    def test_html_in_model_names_is_escaped(self):
        from ocr_bench.web import _build_pair_summary_html

        comps = [
            {
                "model_a": '<img src=x onerror="alert(1)">',
                "model_b": "Model & Co<b>",
                "winner": "A",
            }
        ]
        out = _build_pair_summary_html(comps)
        assert "<img" not in out
        assert "&lt;img" in out
        assert "<b>" not in out
        assert "Model &amp; Co&lt;b&gt;" in out

    def test_plain_names_render_table(self):
        from ocr_bench.web import _build_pair_summary_html

        comps = [{"model_a": "ModelA", "model_b": "ModelB", "winner": "tie"}]
        out = _build_pair_summary_html(comps)
        assert "<td>ModelA</td>" in out
        assert "<td>ModelB</td>" in out
