# CLAUDE.md — ocr-bench

OCR model evaluation toolkit. Answers: **"Which OCR model works best for MY documents?"**

The best model can depend on the document type, so this tool creates per-collection leaderboards using pairwise VLM-as-judge comparisons, so users can find what works for their specific documents.

Inspired by [Datalab's Benchmarks + Evals](https://www.datalab.to/blog/datalab-benchmarks-evals) — pairwise VLM-as-judge with Bradley-Terry scoring per document class — but as an open-source, Hub-native tool anyone can run on their own collections.

**Pipeline**: `run` (launch OCR models via HF Jobs) → `audit` (optional read-only pre-judge health check) → `judge` (pairwise VLM comparison → Bradley-Terry ELO) → `view` (leaderboard + human validation). Everything lives on the Hugging Face Hub — no local GPU needed.

## Architecture

| Module         | What it does                                                                                                                                                                                                         |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `elo.py`       | Regularized Bradley-Terry via scipy with hierarchical per-order pair weighting (0.5/0.5 across A/B orders), page-level bootstrap 95% CIs, rank ranges, and order-bias diagnostics (`compute_order_bias_diagnostics`) |
| `judge.py`     | Hardened image-verification criteria prompts (`<output_a>`/`<output_b>` XML tags + escaping), HTML normalization, truncation disclosure, Comparison dataclass, `reason`-first JSON schema (`JUDGE_SCHEMA`)           |
| `dataset.py`   | Flat, config-per-model, PR-based dataset loading, OCR column discovery                                                                                                                                               |
| `backends.py`  | API backends: InferenceProvider + OpenAI-compatible, `response_format: json_schema` with cached `json_object` fallback, `--reasoning-effort`, 1× parse retry, `finish_reason` telemetry, concurrent calls            |
| `publish.py`   | Publish one-row-per-vote `comparisons` (`judge_model`, `finish_reason`), leaderboard, metadata, and README atomically via `create_commit`; incremental load from existing results                                    |
| `run.py`       | Orchestrator: launch N OCR models via HF Jobs (pinned `uv-scripts/ocr` revision, visibility enforcement)                                                                                                             |
| `screen.py`    | Pre-judge output screening: loops, length outliers, blank/text checks, peer agreement, p95 text-cap suggestion                                                                                                       |
| `share.py`     | Build, privacy-check, and push scores-only public boards from private results repos                                                                                                                                  |
| `space.py`     | Deploy read-only HF Space viewer wired to a results repo                                                                                                                                                             |
| `validate.py`  | Human A/B validation data layer, agreement stats, human ELO                                                                                                                                                          |
| `viewer.py`    | Data loading for results viewer (pure functions)                                                                                                                                                                     |
| `web.py`       | FastAPI + HTMX unified viewer (local browse + validate; read-only on HF Spaces)                                                                                                                                      |
| `integrity.py` | Input-integrity checks shared by judge guards + `audit`: sentinel/empty/length stats, per-model failure counts, audit report                                                                                         |
| `cli.py`       | CLI: `judge` (incremental + `--full-rejudge`), `run`, `bench`, `audit`, `view`, `share`                                                                                                                              |

## Tooling

- **uv** for project management and running scripts
- **ruff** for linting and formatting
- Release process documented in [RELEASING.md](RELEASING.md)

## Development

```bash
uv sync --dev --extra viewer
uv run ruff check src/ tests/
uv run ruff format src/ tests/
uvx rumdl@0.3.2 fmt .   # Markdown (config: .rumdl.toml)
uv run ty check src/
uv run pytest tests/ -x -q
```

CI also checks `ruff format --check`, `rumdl check` (Markdown, with aligned tables), and that `uv.lock` resolves from <https://pypi.org/simple> only and records no `exclude-newer` setting. A local uv config (another index, or `exclude-newer`) can leak into the lock. Relock with `uv lock --no-config`.

Branch protection is on — all changes go through PRs with CI checks.

## Key design decisions

- **Smart defaults**: `ocr-bench judge <repo>` needs zero flags (auto-detect configs, auto-derive results repo, adaptive stopping on)
- **Arrow-level merges**: dataset loading uses Arrow column ops to avoid per-row image decode
- **Don't merge PRs**: load OCR outputs via `revision=` to avoid README merge conflicts on Hub datasets
- **Default judge**: `Qwen/Qwen3.8-27B` via HF Inference Providers (unpinned, only needs an HF token; sends `reasoning_effort: "none"` by default for Qwen models). Pass `provider:org/model` or an HF Jobs / Endpoint URL when you want a pinned backend. Provenance-stamped boards judged with an earlier default resume only with that `--model` and otherwise matching settings (`PREPROCESSING_VERSION = 3` — XML-delimited image-verification prompts with `reason` before `winner`, plus 8,000-char / 1,536-px defaults — requires `--full-rejudge` on pre-v3 boards).
- **Both-order judging by default (`--both-orders` / `--single-order`)**: every non-identical pair is scheduled in both A/B presentation orders (`swapped=False` and `swapped=True`) to reduce position bias; identical-output auto-ties remain one row. `comparisons` stores one row per `(pair, shown_first, judge_model)` vote (including jury mode), and `compute_elo` aggregates votes hierarchically (within each observed order first, then equally across observed orders to pair weight 1.0 — a single surviving order after a budget cut or failed reverse call receives weight 1.0) alongside `compute_order_bias_diagnostics`. `--max-comparisons` (per invocation, not cumulative) and `--checkpoint-every` (checked at batch/chunk boundaries) count scheduled judge calls.
- **Structured output & reasoning control**: judge backends request `JUDGE_SCHEMA` (`additionalProperties: False`, `"reason"` before `"winner"`) via `response_format: json_schema`, caching fallback to `json_object` only after a successful fallback following a non-page-specific HTTP 400/422, with one parse retry on non-truncated malformed output and `--reasoning-effort {none,low,medium,high,xhigh}` plumbing (recorded in `metadata`, `share`, and resume provenance when set).
- **Judge provenance is immutable within a results repo**: criteria/prompt hash, normalized-vs-raw text mode, text cap (default 8,000 chars), image cap (default 1,536 px), `both_orders`, `reasoning_effort` (when set), and `preprocessing_version` are recorded; changing any requires `--full-rejudge`.
- **Normalize before truncating**: default judge text mode flattens known HTML while preserving table-cell boundaries and GLAM transcription tokens, applies the character cap (default 8,000), and escapes embedded `<output_a>`/`<output_b>` delimiter tags (opening, closing, malformed, and unclosed) before inserting OCR text into the XML output blocks. Raw mode is opt-in.

## Known limitations

- **Row alignment across configs is verified when possible, else positional** — `load_config_dataset()` merges by index but first asserts row-for-row equality on shared passthrough keys (`b_number`, `page_index`, `source_row`, `id`) whose combined values are non-missing and unique per row; a mismatch raises `DatasetError`. Missing or non-identifying keys fall back to comparing stored image bytes: the same images in a different order raise `DatasetError`, and different bytes stay unverified because recipes may re-encode. If neither check can decide, merging stays positional with a warning (`ocr-bench audit` reports this as `unverified`).
- **Error sentinels are excluded, not judged** — `judge.is_sentinel` recognises `[OCR ERROR]`/`[OCR FAILED]` and bracketed ALL-CAPS `ERROR`/`FAILED` variants; a sentinel side is treated as missing output (like empty), counted per model over the judged sample into `failed_outputs`, and warned on at >10%. A model with some sentinels in the sample is marked degraded; a model with only sentinels in the sample is published as `FAILED` without an ELO/rank in the card and viewer.
- **Short/blank pair filtering** — pairs where both normalized outputs are shorter than `--min-chars` (default 20) are skipped without calling the judge (`--min-chars 0` disables it).

## Roadmap

- Blog post: "There Is No Best OCR Model"
- Additional judge prompt presets for GLAM document types
- Ignore list support
- Judge comparison across different judge models
- `--focus-pairs`: prioritize overlapping-CI pairs in validation UI
- CER/WER metrics alongside VLM judge
