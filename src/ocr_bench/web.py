"""FastAPI + HTMX viewer — unified browse + validate for OCR bench results."""

from __future__ import annotations

import html
import io
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urlparse

import structlog
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from ocr_bench.elo import VALID_WINNERS
from ocr_bench.validate import (
    ComparisonKey,
    ValidationComparison,
    _annotation_key,
    _resolve_human_winner,
    build_validation_comparisons,
    comparison_key,
    compute_agreement,
    compute_human_elo,
    load_annotations,
    save_annotations,
)
from ocr_bench.viewer import (
    ImageLoader,
    _latest_revision,
    _load_source_metadata,
    load_results,
)

logger = structlog.get_logger()

_PARAMS_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([KMB])(?:[-/].*)?\s*$", re.IGNORECASE)
_PARAMS_TO_BILLIONS = {"K": 1e-6, "M": 1e-3, "B": 1.0}


def _short_model(model: str) -> str:
    """Return just the model name after the org prefix."""
    return model.split("/")[-1] if "/" in model else model


def _parse_params_billions(params_str: str) -> float | None:
    """Parse parameter size labels like ``34.5M``, ``900M``, ``500K``, ``3B-A1B`` into billions."""
    match = _PARAMS_RE.match(params_str or "")
    if match is None:
        return None
    value = float(match.group(1))
    unit = match.group(2).upper()
    return value * _PARAMS_TO_BILLIONS[unit]


def _filter_query(winner_filter: str = "All", model_filter: str = "All") -> str:
    """Return a URL-encoded query string for active filters, or an empty string."""
    params: list[tuple[str, str]] = []
    if winner_filter and winner_filter != "All":
        params.append(("winner", winner_filter))
    if model_filter and model_filter != "All":
        params.append(("model", model_filter))
    return f"?{urlencode(params, quote_via=quote)}" if params else ""


def _normalize_origin(scheme: str, netloc: str) -> tuple[str, str]:
    scheme = scheme.lower()
    netloc = netloc.lower()
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]
    return scheme, netloc


def _is_same_origin(request: Request) -> bool:
    """Verify Origin/Referer matches the request target when present.

    Rejects cross-origin browser form POSTs while allowing direct local or test
    clients that omit Origin and Referer headers.
    """
    expected_scheme = (
        request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    )
    expected_host = (
        request.headers.get("x-forwarded-host", request.headers.get("host", request.url.netloc))
        .split(",")[0]
        .strip()
    )
    expected = _normalize_origin(expected_scheme, expected_host)

    origin = request.headers.get("origin")
    if origin is not None:
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        return _normalize_origin(parsed.scheme, parsed.netloc) == expected

    referer = request.headers.get("referer")
    if referer is not None:
        parsed = urlparse(referer)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        return _normalize_origin(parsed.scheme, parsed.netloc) == expected

    return True


def _load_image_png(loader: ImageLoader, sample_idx: int) -> bytes | None:
    """Fetch and PNG-encode a document image synchronously (for threadpool execution)."""
    img = loader.get(sample_idx)
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_pair_summary_html(comparisons: list[dict[str, Any]]) -> str:
    """Build a compact HTML table of head-to-head records."""
    from collections import Counter

    pair_counts: dict[tuple[str, str], Counter[str]] = {}
    for c in comparisons:
        ma = c.get("model_a", "")
        mb = c.get("model_b", "")
        winner = c.get("winner", "tie")
        key = (ma, mb) if ma <= mb else (mb, ma)
        if key not in pair_counts:
            pair_counts[key] = Counter()
        if winner == "A":
            actual_winner = ma
        elif winner == "B":
            actual_winner = mb
        else:
            actual_winner = "tie"
        if actual_winner == key[0]:
            pair_counts[key]["W"] += 1
        elif actual_winner == key[1]:
            pair_counts[key]["L"] += 1
        else:
            pair_counts[key]["T"] += 1

    if not pair_counts:
        return ""

    rows = []
    for (ma, mb), counts in sorted(pair_counts.items()):
        # Model names come from dataset columns — escape before embedding in
        # HTML that the template renders with `| safe`.
        short_a = html.escape(_short_model(ma))
        short_b = html.escape(_short_model(mb))
        wins, losses, ties = counts["W"], counts["L"], counts["T"]
        rows.append(
            f"<tr><td>{short_a}</td><td>{short_b}</td>"
            f"<td class='num'>{wins}</td><td class='num'>{losses}</td>"
            f"<td class='num'>{ties}</td></tr>"
        )
    return (
        '<table class="pair-table"><thead><tr>'
        "<th>Model A</th><th>Model B</th>"
        '<th class="num">W</th><th class="num">L</th><th class="num">T</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


PKG_DIR = Path(__file__).parent
TEMPLATES_DIR = PKG_DIR / "templates"
STATIC_DIR = PKG_DIR / "static"


@dataclass
class ViewerState:
    """In-memory state for the viewer."""

    repo_id: str
    leaderboard_rows: list[dict[str, Any]]
    comparison_rows: list[dict[str, Any]]
    validation_comps: list[ValidationComparison]
    models: list[str]
    img_loader: ImageLoader | None
    allowed_sample_indices: frozenset[int]
    save_path: str
    read_only: bool = False
    annotations: list[dict[str, Any]] = field(default_factory=list)
    completed_keys: set[ComparisonKey] = field(default_factory=set)


def _build_filtered_indices(
    state: ViewerState,
    winner_filter: str = "All",
    model_filter: str = "All",
) -> list[int]:
    """Map nav indices to validation_comps indices, respecting filters per-request."""
    indices: list[int] = []
    for i, vc in enumerate(state.validation_comps):
        if winner_filter and winner_filter != "All" and vc.winner != winner_filter:
            continue
        if (
            model_filter
            and model_filter != "All"
            and vc.model_a != model_filter
            and vc.model_b != model_filter
        ):
            continue
        indices.append(i)
    return indices


def create_app(
    repo_id: str,
    *,
    output_path: str | None = None,
    n_validate: int | None = None,
    read_only: bool = False,
) -> FastAPI:
    """Create the FastAPI app with all routes.

    Args:
        repo_id: HF dataset repo with published judge results.
        output_path: Path to save human annotations JSON (ignored when ``read_only=True``).
        n_validate: Max comparisons to include for validation (None = all).
        read_only: Disable server-side voting/annotation persistence (for public Spaces).
    """
    app = FastAPI(title=f"OCR Bench — {repo_id}")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    # --- Load data (resolve revision once so leaderboard, comparisons & metadata stay aligned) ---
    revision = _latest_revision(repo_id)
    leaderboard_rows, comparison_rows = load_results(repo_id, revision=revision)

    metadata = _load_source_metadata(repo_id, revision=revision)
    source_dataset = metadata.get("source_dataset", "")
    from_prs = metadata.get("from_prs", False)
    # Results written before source_split was recorded always came from train.
    source_split = metadata.get("source_split") or "train"

    source_configs = metadata.get("source_configs") or []
    if isinstance(source_configs, str):  # published as a JSON string
        try:
            source_configs = json.loads(source_configs)
        except json.JSONDecodeError:
            source_configs = []
    if not isinstance(source_configs, list):
        source_configs = []

    source_revisions = metadata.get("source_revisions") or {}
    if isinstance(source_revisions, str):  # published as a JSON string
        try:
            source_revisions = json.loads(source_revisions)
        except json.JSONDecodeError:
            source_revisions = {}
    if not isinstance(source_revisions, dict):
        source_revisions = {}

    allowed_sample_indices = frozenset(
        c["sample_idx"]
        for c in comparison_rows
        if isinstance(c.get("sample_idx"), int)
        and not isinstance(c.get("sample_idx"), bool)
        and c["sample_idx"] >= 0
    )

    img_loader: ImageLoader | None = None
    if source_dataset:
        img_loader = ImageLoader(
            source_dataset,
            from_prs=from_prs,
            source_split=source_split,
            source_configs=[c for c in source_configs if isinstance(c, str)],
            source_revisions={k: v for k, v in source_revisions.items() if isinstance(v, str)},
            allowed_indices=allowed_sample_indices,
        )

    validation_comps = build_validation_comparisons(
        comparison_rows,
        leaderboard_rows=leaderboard_rows,
        n=n_validate,
        prioritize_splits=True,
    )

    models = sorted(
        {c.get("model_a", "") for c in comparison_rows}
        | {c.get("model_b", "") for c in comparison_rows}
    )

    slug = repo_id.replace("/", "-")
    save_path = "" if read_only else (output_path or f"human-eval-{slug}.json")

    # Resume existing annotations only in local writable mode
    existing_annotations: list[dict[str, Any]] = []
    completed_keys: set[ComparisonKey] = set()
    if not read_only:
        _, existing_annotations = load_annotations(save_path)
        for ann in existing_annotations:
            key = _annotation_key(ann)
            if key is not None and ann.get("winner") in VALID_WINNERS:
                completed_keys.add(key)

    state = ViewerState(
        repo_id=repo_id,
        leaderboard_rows=leaderboard_rows,
        comparison_rows=comparison_rows,
        validation_comps=validation_comps,
        models=models,
        img_loader=img_loader,
        allowed_sample_indices=allowed_sample_indices,
        save_path=save_path,
        read_only=read_only,
        annotations=existing_annotations,
        completed_keys=completed_keys,
    )

    # Store state on app for access in routes
    app.state.viewer = state

    ann_metadata = {
        "results_repo": repo_id,
        "n_comparisons": len(validation_comps),
        "models": models,
        "started_at": datetime.now(UTC).isoformat(),
    }

    # --- Helpers ---

    def _get_comp_context(
        indices: list[int],
        nav_idx: int,
        *,
        revealed: bool = False,
        voted: bool = False,
        human_vote: str = "",
        winner_filter: str = "All",
        model_filter: str = "All",
    ) -> dict[str, Any]:
        """Build template context for a comparison card."""
        filter_query = _filter_query(winner_filter, model_filter)
        if nav_idx < 0 or nav_idx >= len(indices):
            return {
                "comp": None,
                "nav_idx": nav_idx,
                "nav_total": len(indices),
                "read_only": state.read_only,
                "filter_query": filter_query,
                "winner_filter": winner_filter,
                "model_filter": model_filter,
            }

        comp_idx = indices[nav_idx]
        comp = state.validation_comps[comp_idx]
        comp_key = comparison_key(comp.sample_idx, comp.model_a, comp.model_b)

        # Check if already voted (matched by stable content key)
        canonical_human: str | None = None
        if not state.read_only and comp_key in state.completed_keys:
            for ann in reversed(state.annotations):
                if _annotation_key(ann) == comp_key:
                    resolved = _resolve_human_winner(ann, comp)
                    if resolved is not None:
                        canonical_human = resolved
                        voted = True
                        revealed = True
                        break

        if canonical_human is not None:
            # Map canonical human winner into the current card's display A/B slots
            if comp.swapped:
                if canonical_human == "A":
                    human_vote = "B"
                elif canonical_human == "B":
                    human_vote = "A"
                else:
                    human_vote = "tie"
            else:
                human_vote = canonical_human

        # Model names — short form for clean headers
        model_a_name = _short_model(comp.model_a)
        model_b_name = _short_model(comp.model_b)
        if comp.swapped:
            model_a_name, model_b_name = model_b_name, model_a_name

        # Judge verdict (canonical → display)
        judge_winner = comp.winner
        if comp.swapped:
            if judge_winner == "A":
                judge_verdict = "B"
            elif judge_winner == "B":
                judge_verdict = "A"
            else:
                judge_verdict = "tie"
        else:
            judge_verdict = judge_winner

        # Agreement
        agreement_word = ""
        agreement_class = ""
        if voted and human_vote:
            unswapped_human = canonical_human
            if unswapped_human is None:
                unswapped_human = human_vote
                if comp.swapped:
                    if human_vote == "A":
                        unswapped_human = "B"
                    elif human_vote == "B":
                        unswapped_human = "A"

            if unswapped_human == comp.winner:
                agreement_word = "agreed"
                agreement_class = "agreed"
            elif unswapped_human == "tie" or comp.winner == "tie":
                agreement_word = "soft disagree"
                agreement_class = "soft-disagree"
            else:
                agreement_word = "hard disagree"
                agreement_class = "hard-disagree"

        has_image = img_loader is not None

        return {
            "comp": comp,
            "comp_idx": comp_idx,
            "nav_idx": nav_idx,
            "nav_total": len(indices),
            "revealed": revealed,
            "voted": voted,
            "read_only": state.read_only,
            "display_text_a": comp.display_text_a,
            "display_text_b": comp.display_text_b,
            "model_a_name": model_a_name,
            "model_b_name": model_b_name,
            "judge_verdict": judge_verdict,
            "human_vote": human_vote,
            "agreement_word": agreement_word,
            "agreement_class": agreement_class,
            "reason": comp.display_reason,
            "sample_idx": comp.sample_idx,
            "has_image": has_image,
            "winner_filter": winner_filter,
            "model_filter": model_filter,
            "filter_query": filter_query,
        }

    def _stats_context() -> dict[str, Any]:
        """Build template context for the stats panel."""
        stats = compute_agreement(state.annotations, state.validation_comps)
        return {
            "vote_count": stats.total,
            "agreement_pct": round(stats.agreement_rate * 100) if stats.total else 0,
            "soft_disagree_pct": round(stats.soft_disagree_rate * 100) if stats.total else 0,
            "hard_disagree_rate": round(stats.hard_disagree_rate * 100) if stats.total else 0,
        }

    def _resolve_indices_for_comp(
        comp_idx: int,
        winner_filter: str,
        model_filter: str,
    ) -> tuple[list[int], int]:
        """Compute filtered indices for this request and locate ``comp_idx`` within them."""
        indices = _build_filtered_indices(state, winner_filter, model_filter)
        try:
            return indices, indices.index(comp_idx)
        except ValueError:
            all_indices = list(range(len(state.validation_comps)))
            return all_indices, comp_idx

    # --- Routes ---

    @app.get("/", response_class=RedirectResponse)
    async def index():
        return RedirectResponse(url="/leaderboard", status_code=302)

    @app.get("/leaderboard", response_class=HTMLResponse)
    async def leaderboard(request: Request):
        from ocr_bench.publish import _get_model_sizes

        # Build human ELO if we have annotations (skip bootstrap CIs — not displayed here)
        human_board = (
            compute_human_elo(state.annotations, state.validation_comps, n_bootstrap=0)
            if state.annotations
            else None
        )
        sizes = _get_model_sizes()

        rows = []
        ordered_rows = sorted(
            state.leaderboard_rows,
            key=lambda r: (
                r.get("status") != "failed",
                r.get("elo") if r.get("elo") is not None else float("-inf"),
            ),
            reverse=True,
        )
        rank = 0
        for row in ordered_rows:
            model = row.get("model", "")
            short = model.split("/")[-1] if "/" in model else model
            status = row.get("status", "ranked")
            elo_value = row.get("elo")
            if status != "failed":
                rank += 1
            human_elo = None
            human_win_pct = None
            if human_board and model in human_board.elo and status != "failed":
                human_elo = round(human_board.elo[model])
                wp = human_board.win_pct(model)
                human_win_pct = f"{wp:.0f}" if wp is not None else None

            rows.append(
                {
                    "rank": rank if status != "failed" else None,
                    "model": model,
                    "model_short": short,
                    "params": row.get("params") or sizes.get(model, ""),
                    "elo": round(elo_value) if elo_value is not None else None,
                    "elo_low": row.get("elo_low"),
                    "elo_high": row.get("elo_high"),
                    "wins": row.get("wins", 0),
                    "losses": row.get("losses", 0),
                    "ties": row.get("ties", 0),
                    "win_pct": row.get("win_pct"),
                    "status": status,
                    "failed_outputs": row.get("failed_outputs", 0),
                    "human_elo": human_elo,
                    "human_win_pct": human_win_pct,
                }
            )

        has_ci = any(r.get("elo_low") is not None for r in rows)

        # Build chart data — params (in billions) vs ELO
        chart_points = []
        for r in rows:
            if r.get("status") == "failed" or r.get("elo") is None:
                continue
            params_str = str(r.get("params") or "")
            params_num = _parse_params_billions(params_str)
            if params_num is None:
                continue
            chart_points.append(
                {
                    "name": r["model_short"],
                    "params": params_num,
                    "params_label": params_str,
                    "win_pct": r["win_pct"],
                    "elo": r["elo"],
                    "elo_low": r.get("elo_low"),
                    "elo_high": r.get("elo_high"),
                }
            )

        return templates.TemplateResponse(
            request,
            "leaderboard.html",
            {
                "active_tab": "leaderboard",
                "repo_id": state.repo_id,
                "rows": rows,
                "has_ci": has_ci,
                "has_human_elo": human_board is not None,
                "chart_points": chart_points,
                "read_only": state.read_only,
            },
        )

    @app.get("/comparisons", response_class=HTMLResponse)
    async def comparisons_page(request: Request):
        indices = _build_filtered_indices(state)
        pair_summary = _build_pair_summary_html(state.comparison_rows)
        ctx = _get_comp_context(indices, 0)
        stats = _stats_context()
        return templates.TemplateResponse(
            request,
            "comparisons.html",
            {
                "active_tab": "comparisons",
                "models": state.models,
                "pair_summary": pair_summary,
                "winner_filter": "All",
                "model_filter": "All",
                "read_only": state.read_only,
                **ctx,
                **stats,
            },
        )

    @app.get("/comparisons/filter", response_class=HTMLResponse)
    async def comparisons_filter(
        request: Request,
        winner: str = "All",
        model: str = "All",
    ):
        indices = _build_filtered_indices(state, winner, model)
        ctx = _get_comp_context(indices, 0, winner_filter=winner, model_filter=model)
        return templates.TemplateResponse(request, "comparison_card.html", ctx)

    @app.get("/comparisons/{nav_idx}", response_class=HTMLResponse)
    async def comparison_at(
        request: Request,
        nav_idx: int,
        winner: str = "All",
        model: str = "All",
    ):
        indices = _build_filtered_indices(state, winner, model)
        # Clamp nav_idx
        nav_idx = max(0, min(nav_idx, len(indices) - 1))
        ctx = _get_comp_context(indices, nav_idx, winner_filter=winner, model_filter=model)
        return templates.TemplateResponse(request, "comparison_card.html", ctx)

    @app.post("/vote/{comp_idx}", response_class=HTMLResponse)
    async def vote(request: Request, comp_idx: int, winner: str = Form("")):
        if state.read_only:
            return HTMLResponse("Voting is disabled in read-only mode", status_code=403)
        if not _is_same_origin(request):
            return HTMLResponse("Cross-origin request rejected", status_code=403)
        if winner not in VALID_WINNERS:
            return HTMLResponse("Invalid winner; expected 'A', 'B', or 'tie'", status_code=400)
        if comp_idx < 0 or comp_idx >= len(state.validation_comps):
            return HTMLResponse("Invalid comparison", status_code=404)

        comp = state.validation_comps[comp_idx]
        comp_key = comparison_key(comp.sample_idx, comp.model_a, comp.model_b)

        # Idempotent: if already voted (matched by stable content key), return revealed card
        if comp_key not in state.completed_keys:
            # Unswap for storage
            winner_unswapped = winner
            if comp.swapped:
                if winner == "A":
                    winner_unswapped = "B"
                elif winner == "B":
                    winner_unswapped = "A"

            if winner_unswapped == "A":
                winner_model = comp.model_a
            elif winner_unswapped == "B":
                winner_model = comp.model_b
            else:
                winner_model = "tie"

            ann = {
                "comparison_id": comp.comparison_id,
                "sample_idx": comp.sample_idx,
                "model_a": comp.model_a,
                "model_b": comp.model_b,
                "swapped": comp.swapped,
                "winner": winner,
                "winner_model": winner_model,
                "timestamp": datetime.now(UTC).isoformat(),
            }

            state.annotations.append(ann)
            state.completed_keys.add(comp_key)
            save_annotations(state.save_path, ann_metadata, state.annotations)

        # Read current filters from request query params (forwarded by htmx)
        winner_filter = request.query_params.get("winner", "All")
        model_filter = request.query_params.get("model", "All")
        indices, nav_idx = _resolve_indices_for_comp(comp_idx, winner_filter, model_filter)

        ctx = _get_comp_context(
            indices,
            nav_idx,
            revealed=True,
            voted=True,
            human_vote=winner,
            winner_filter=winner_filter,
            model_filter=model_filter,
        )
        # Auto-advance: tell template this was a fresh vote
        next_nav = nav_idx + 1 if nav_idx + 1 < len(indices) else None
        filter_query = _filter_query(winner_filter, model_filter)
        ctx["just_voted"] = True
        ctx["next_nav_idx"] = next_nav
        ctx["next_url"] = f"/comparisons/{next_nav}{filter_query}" if next_nav is not None else None
        response = templates.TemplateResponse(request, "comparison_card.html", ctx)
        response.headers["HX-Trigger"] = "vote-recorded"
        return response

    @app.get("/reveal/{comp_idx}", response_class=HTMLResponse)
    async def reveal(request: Request, comp_idx: int):
        if comp_idx < 0 or comp_idx >= len(state.validation_comps):
            return HTMLResponse("Invalid comparison", status_code=404)

        winner_filter = request.query_params.get("winner", "All")
        model_filter = request.query_params.get("model", "All")
        indices, nav_idx = _resolve_indices_for_comp(comp_idx, winner_filter, model_filter)

        ctx = _get_comp_context(
            indices,
            nav_idx,
            revealed=True,
            voted=False,
            winner_filter=winner_filter,
            model_filter=model_filter,
        )
        return templates.TemplateResponse(request, "comparison_card.html", ctx)

    @app.get("/stats", response_class=HTMLResponse)
    async def stats(request: Request):
        ctx = _stats_context()
        return templates.TemplateResponse(request, "stats_panel.html", ctx)

    @app.get("/image/{sample_idx}")
    async def image(sample_idx: int):
        if img_loader is None or sample_idx not in state.allowed_sample_indices:
            return HTMLResponse("Image not found", status_code=404)
        png_bytes = await run_in_threadpool(_load_image_png, img_loader, sample_idx)
        if png_bytes is None:
            return HTMLResponse("Image not found", status_code=404)
        return Response(content=png_bytes, media_type="image/png")

    return app
