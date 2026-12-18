# ocr-bench

**The best OCR model can depend on your documents.** Manuscript cards, printed books and historical texts can favour different models, so ocr-bench measures each collection separately.

`ocr-bench` allows you to create **per-collection leaderboards** using a VLM-as-judge approach, so you can find what works best for _your_ documents rather than relying on generic benchmarks. You can validate the VLM's judgement with human votes, and share results via the Hugging Face Hub.

The underlying OCR model inference uv scripts are available at [uv-scripts/ocr](https://huggingface.co/datasets/uv-scripts/ocr). The majority of these use vLLM for efficient GPU inference, and are designed to run on a single consumer GPU (e.g. 24GB 3090/4090). The `ocr-bench` package orchestrates running these models at scale on the Hub, and judging outputs with a VLM. If you just want to run some OCR models on your data without the judging/leaderboard aspect, you can run the scripts directly.

## Why?

Generic OCR benchmarks tell you which model wins _on average_. But if you're digitising 18th-century encyclopaedias, that average doesn't help — the best model for your documents might be the worst on someone else's. Inspired by [Datalab's Benchmarks + Evals](https://www.datalab.to/blog/datalab-benchmarks-evals) approach — pairwise VLM-as-judge with Bradley-Terry scoring on your own documents — ocr-bench brings this idea to the Hugging Face Hub as an open-source, self-serve tool.

ocr-bench lets you run the same set of OCR models on a sample of _your_ collection, then uses a vision-language model to judge which produces the best transcription for each document. The result is a leaderboard specific to your data.

The two published example boards, as ELO with page-level bootstrap 95% confidence intervals. Models whose intervals overlap may not be separated by the run; a board made with `share` can show a rank range for each ranked model, from a test of each pair's rating difference:

| Model              | Britannica 1771 (50 pages) | BPL card catalog (33 judged cards of 50) |
| ------------------ | :------------------------: | :--------------------------------------: |
| NuExtract3 (4B)    |      1734 (1669–1820)      |                    —                     |
| GLM-OCR (0.9B)     |      1588 (1523–1655)      |             1434 (1361–1509)             |
| LightOnOCR-2 (1B)  |      1588 (1552–1623)      |             1526 (1449–1611)             |
| FireRed-OCR (2.1B) |      1426 (1358–1489)      |                    —                     |
| dots.ocr (1.7B)    |     1409 (1345–1469)\*     |             1632 (1571–1702)             |
| DeepSeek-OCR (4B)  |      1255 (1190–1309)      |             1408 (1336–1474)             |

On Britannica, NuExtract3 is ahead of every other model. Below it, GLM-OCR and LightOnOCR-2 overlap each other and are ahead of the rest. FireRed-OCR and dots.ocr overlap each other and are ahead of DeepSeek-OCR. On BPL, dots.ocr is ahead of GLM-OCR and DeepSeek-OCR, and LightOnOCR-2 overlaps all three. So dots.ocr is in the lower half on Britannica and has the highest rating on BPL, where only LightOnOCR-2 overlaps it. Two collections cannot show which model suits which document type, but they show that the order can change. For your own boards, judging more pages gathers more evidence, and human votes in the viewer cross-check the judge on the overlapping pairs; neither guarantees separation.

Both boards were judged with ocr-bench 0.0.5, the default judge and criteria, and `--max-ocr-text-len 8000`, because most Britannica pages are longer than the 2,500-character default at the time (since raised to 8,000). 21 of the 300 Britannica outputs are still longer than 8,000 characters; 20 of them are repetition loops, and the judge sees their first 8,000 characters. On BPL, 17 of the 50 cards had no output of 20 or more characters from any model, and the source dataset has no text for them, so they look blank. They were not judged.

\* From a re-run of dots.ocr. Its first Britannica run produced only `[OCR ERROR]` placeholders; current versions exclude such outputs and mark the run as failed.

**[Try the live viewer](https://huggingface.co/spaces/davanstrien/ocr-bench-britannica-results-qwen35-viewer)** — a demo on an earlier Britannica 1771 board. It uses the previous default judge and more models, so its rankings and votes cover different comparisons from the tables above, and its dots.ocr row is the failed run. Compare OCR outputs side-by-side and vote on quality yourself.

## Hub-native by design

The entire evaluation loop lives on the Hugging Face Hub:

1. **Your dataset** on the Hub (images + optional ground truth)
2. **OCR models** run via [HF Jobs](https://huggingface.co/docs/hub/jobs-overview) → outputs written as PRs on a Hub dataset
3. **VLM judge** via [HF Inference Providers](https://huggingface.co/docs/inference-providers/index) — only needs an HF token
4. **Results** published to a Hub dataset (leaderboard + pairwise comparisons)
5. **Viewer** as a [HF Space](https://huggingface.co/spaces) for browsing and human validation

No local GPU required. Everything is shareable via Hub URLs.

OCR outputs and results contain text from your pages, so they follow the source's visibility. When the source dataset is private or gated, `run`, `judge` and `bench` create the output and results repos as private, and stop before writing anything if one already exists as a public repo. Pass `--private` to require private repos for a public source too, or `--public` to allow public repos for a private source. An existing repo's visibility is never changed. A viewer Space for private results is created private, and needs an `HF_TOKEN` secret with read access to the results.

## Quickstart

```bash
uv pip install ocr-bench[viewer]

# 1. Run OCR models on your dataset
ocr-bench run <input-dataset> <output-repo> --max-samples 50

# 2. Check the outputs before the paid judge run (free, read-only)
ocr-bench audit <output-repo> --screen

# 3. Judge outputs pairwise with a VLM
ocr-bench judge <output-repo>

# 4. Browse results + validate
ocr-bench view <output-repo>-results
```

**Private collection?** [docs/private-eval.md](docs/private-eval.md) walks through a private eval on Jobs: your pages in a private dataset, OCR from recipes or your own outputs, the judge as a Job, and a scores-only public board with `share`. Agents can follow [skills/ocr-bench-private-eval](skills/ocr-bench-private-eval/SKILL.md).

### One command

Or chain all three stages in a single call — the fastest way to try ocr-bench on a new collection:

```bash
ocr-bench bench <input-dataset> <output-repo> --max-samples 50
```

`bench` runs the models (waiting for the jobs to finish), judges the outputs, then opens the viewer. It threads the shared flags through each stage: `--models`, `--judge-model` (repeatable for a jury), `--reasoning-effort`, `--both-orders` / `--single-order`, `--max-samples`, `--seed`, `--no-publish`, and `--port`/`--host` for the viewer. Reach for the individual subcommands when you want finer control over a single stage.

## How it works

**`ocr-bench run`** launches OCR models on your dataset via [HF Jobs](https://huggingface.co/docs/hub/jobs-overview). Each model writes its output as a PR on the same Hub dataset, keeping everything together without merge conflicts.

**`ocr-bench audit`** is a free, read-only check to run before you pay for judge calls. It finds the same configs as `judge` (`--configs`, `--columns` and `--from-prs` work as there). For each model, it reports empty outputs, error placeholders, output length, and how many outputs the judge's text cap (`--max-ocr-text-len`) would truncate. It exits with code 1 if the outputs would break a judge run.

With `--screen` and 3 or more models, `audit` also compares each model's output with the other models' outputs on the same page. It counts repetition loops and counting loops (`- 1`, `- 2`, `- 3`, …), outputs more than 5× the others' length, text on pages that most models leave blank, and empty output on pages where most models have text. It gives each model a peer-agreement score, and suggests a text cap that fits at least 95% of outputs that no check flagged. The screen can show weak models before the judge run. Its findings are leads, not verdicts: one model can be right where the others are wrong, and peer agreement is not a ranking. For example, a real list of 50 or more numbered entries with the same text in each (`1 Ditto`, `2 Ditto`, …) also counts as a counting loop; `--json` lists those rows under `loop.counting_rows`. `--json` prints the report for scripts and agents, with the thresholds and the flagged rows.

**`ocr-bench judge`** runs pairwise comparisons using a VLM judge (default: [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) via HF Inference Providers; pass `--model` or set `OCR_BENCH_JUDGE` to pin a provider such as `deepinfra:Qwen/Qwen3.8-27B`, use another model, or point at an HF Jobs / Inference Endpoint URL). Boards judged with an earlier default resume only with that judge passed explicitly; the error message names it. For each document, the judge sees the original image (capped at 1,536 px on the longer side by default via `--judge-image-dim`) and two OCR outputs wrapped in `<output_a>` / `<output_b>` XML tags (anonymised as A/B, capped at 8,000 characters each by default via `--max-ocr-text-len`), inspects the image directly to verify faithfulness, and requests a structured JSON verdict (`response_format: json_schema`, falling back to `json_object` if the endpoint rejects `json_schema`, with one parse retry on non-truncated malformed output) with `"reason"` before `"winner"`. Pass `--reasoning-effort {none,low,medium,high,xhigh}` when a judge supports configurable reasoning (by default, thinking is disabled for Qwen models on HF Inference Providers and HF Inference Endpoints).

By default (`--both-orders`), `judge` evaluates each non-identical `(page, model_a, model_b)` pair in **both** A/B presentation orders and balances observed orders equally to reduce position bias, while identical-output auto-ties stay a single row. Each judge vote is stored as its own row (`judge_model`, `finish_reason`, `shown_first`) — including in multi-judge jury mode — and the [Bradley-Terry model](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) aggregates votes hierarchically (within each observed presentation order first, then equally across observed orders to weight 1.0 per page-pair) to produce ELO ratings with page-level bootstrap 95% confidence intervals. Pass `--single-order` to judge each pair once in a seeded display order (halving judge calls). `--max-comparisons` caps scheduled judge calls **per invocation** (2 per non-identical pair under default `--both-orders`, or `2 * judges` in a jury). `judge` prints order-bias diagnostics (order consistency, hard flip rate, first-shown win rate) and truncated/failed call counts, and records them in `metadata`. Comparisons run in balanced five-page batches over a seeded random order, and adaptive stopping halts early when rankings are statistically resolved (pass `--no-adaptive` to judge the whole sample).

To avoid wasting judge calls on uninformative pairs, the judge skips comparisons where **both** outputs are shorter than `--min-chars` (default 20 — neither model produced meaningful text), and scores **identical** outputs as an automatic tie without calling the judge. Pass `--min-chars 0` to disable the length filter.

The leaderboard's **Pages** column shows on how many pages each model is ranked: N of the M pages in the judged sample (`--max-samples`, or every row). N counts the pages where the model took part in at least one judged or auto-tied comparison, and its rating uses only those pages. Error sentinels (placeholders such as `[OCR ERROR]`) are excluded from judging, so a model with some of them is ranked on fewer pages. `judge` prints a note when a model has any, and a warning above 10%. The results card repeats the numbers in a Coverage section, and the `metadata` config stores them as `model_coverage`.

Before judging, `judge` and `bench` warn when `--max-ocr-text-len` truncates more than half of the outputs in the sample, overall or for one model. The warning suggests a cap that fits at least 95% of outputs that the `audit --screen` checks do not flag. The run keeps the cap that you set.

> [!IMPORTANT]
> Results written before per-comparison resume provenance require a one-time
> `--full-rejudge` or a new results repository. Older versions could pair the
> latest model identity with an earlier OCR text column when configs contained
> appended `inference_info` entries; legacy skip data cannot establish which
> inputs produced a verdict.
>
> New comparisons and checkpoints record a fingerprint of the selected source
> rows/images, OCR contents, resolved model and original output column, judge
> configuration, and text/image preprocessing settings (`PREPROCESSING_VERSION = 3`
> for the XML-delimited image-verification prompts and 8,000-char / 1,536-px
> defaults). Resuming with changed inputs — or from results repos written before
> `PREPROCESSING_VERSION = 3` — stops before reusing verdicts and requires
> `--full-rejudge` or a new results repository. Unchanged pairs can still resume
> when adding a new model, including after an interrupted run that published only
> a comparisons checkpoint.

**`ocr-bench view`** serves a local web viewer with a leaderboard, comparison browser, and human validation. Vote on comparisons to cross-check the automated judge with human judgement.

**`ocr-bench share`** publishes a scores-only board from a results repo that must stay private. A results repo holds page text: each comparison row has both OCR outputs and the judge's reason. `share` reads it and writes ratings only to a separate dataset repo, under a public name (`--alias`) in place of the source repo id:

```bash
ocr-bench share <results-repo> <board-repo> --alias gov-scans-v1 --slice-column doc_type --dry-run
```

- The board has the overall ranking (rating, 95% interval, rank range, pages, wins, losses and ties per model, and the number of pages where the judge read a cut output) and the judge settings (judge, criteria, prompt hash, reasoning effort when set, text and image caps, seed, sample size, `both_orders`, `unique_pairs`, and order-bias diagnostics: `order_consistency`, `hard_flip_rate`, `first_shown_win_rate`) in `board.json`. The card shows the main settings and order-bias check, links each model name that is a Hub repo id, and has `load_dataset` and DuckDB examples that name the board repo. It does not have page text, OCR outputs, judge reasons, page ids, the source or results repo id, or the name of a `--criteria-file`. It has the source fingerprint, which identifies the exact evaluation pages without publishing them. Anyone who already has a candidate dataset can use it to check whether that dataset was the source.
- Every model on a board must be rankable against every other: for every split of the models into two groups, a model in each group must have beaten or tied a model in the other. Otherwise the comparisons alone do not identify every model's rating (a model that won every comparison gets a prior-dependent gap and a zero-width interval, and two uncompared groups cannot be ordered). `share` refuses such an overall board and leaves such a slice out.
- `--slice-column` names a source dataset column that labels each page, for example a document type or a decade. `share` adds one board per label with 10 or more judged pages, fitted on those pages only. A model with fewer than 10 pages in a slice is left out of that board, with the pages it alone was compared on. A slice whose remaining models cannot be ranked together is left out. The column name and its labels are published as they are (as plain text in the card), so use a column whose name and labels may be public. Slice boards need a source with page images: ids alone do not show that a row is still the judged page. Before it reads the labels, `share` recomputes the page fingerprint on the judged source config. If the pages changed after judging, it stops. This reads every column of one source config, images included.
- Before any Hub call, `share` checks the final files. Each row must have exactly the allowed columns, with values that are model names, slice labels, statuses or settings. The README must be the card rendered from those rows. No file can name the results repo or the source. No 32-character chunk of a compared output or judge reason can occur in any file, so a copied fragment of page text of 63 or more characters is found. Shorter text, text with little variety (a 32-character chunk with fewer than 4 different letters or digits is skipped), and text in the alias, labels or model names, is not checked: check those in the dry run. If a check fails, nothing is written.
- `share` refuses a destination that is the results repo or the source, that has files it did not write, or that holds the board of another alias (pass `--replace` to replace it). It refuses a results repo whose last judge run did not finish publishing (its comparisons are newer than its metadata, for example after a run that stopped after a checkpoint), and reads the leaderboard, comparisons and metadata at one revision. Run one `judge` command at a time on a results repo: `share` cannot tell two concurrent runs apart. It refuses when the refit of the comparisons does not match the leaderboard. It commits on the revision it checked, so a concurrent change makes the commit fail. `--dry-run` removes board files of an earlier run from its folder.
- A missing destination is created private, so you can look at the board on the Hub first. `share` then prints how to publish it: the repo's Settings page, or `hf repos settings <board-repo> --repo-type dataset --public` with the `hf` CLI 2.0 or later. Pass `--public` to create it public in one step, or to update an existing public destination (an existing public destination is refused without `--public`; an existing private destination stays private). `--dry-run` writes the files to a local folder and pushes nothing.

## Available models

ocr-bench ships with 16 registered OCR models. Five form the default set:

| Model           | Size | Hub model                     |
| --------------- | ---- | ----------------------------- |
| `glm-ocr`       | 0.9B | `zai-org/GLM-OCR`             |
| `lighton-ocr-2` | 1B   | `lightonai/LightOnOCR-2-1B`   |
| `firered-ocr`   | 2.1B | `FireRedTeam/FireRed-OCR`     |
| `deepseek-ocr`  | 4B   | `deepseek-ai/DeepSeek-OCR`    |
| `dots-ocr`      | 1.7B | `rednote-hilab/dots.ocr`      |

The two example boards above put the models in different orders, so run the set on a sample of your own pages.

The opt-in registry also includes compact models at different quality/cost points, including `falcon-ocr` (0.3B) and `ovis-ocr2` (0.9B). List every available model with:

```bash
ocr-bench run --list-models
```

All model scripts are available at [uv-scripts/ocr](https://huggingface.co/datasets/uv-scripts/ocr) on the Hub.

By default all 5 models in the table run. To pick specific models:

```bash
ocr-bench run <dataset> <output> --models tesseract falcon-ocr ovis-ocr2
```

## Example results

![Leaderboard viewer with ELO ratings, confidence intervals, and human validation](assets/leaderboard.png)

The screenshot shows the viewer layout from an earlier Britannica run. Its numbers are out of date, and its dots.ocr row came from failed OCR outputs.

Browse these on the Hub:

- [davanstrien/ocr-bench-britannica-results-qwen38](https://huggingface.co/datasets/davanstrien/ocr-bench-britannica-results-qwen38) — Encyclopaedia Britannica 1771, 6 models, 50 pages (the board above)
- [davanstrien/bpl-ocr-bench-results-qwen38](https://huggingface.co/datasets/davanstrien/bpl-ocr-bench-results-qwen38) — Boston Public Library card catalog, 4 models, 33 judged cards of 50 (the board above)
- [Live viewer](https://huggingface.co/spaces/davanstrien/ocr-bench-britannica-results-qwen35-viewer) — a demo on an earlier, larger Britannica board (previous default judge; its dots.ocr row is the failed run), with ELO chart and comparison browser

## Install

```bash
uv pip install ocr-bench            # Core (run + judge)
uv pip install ocr-bench[viewer]    # With web UI
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv pip install ocr-bench[viewer]
```

Requires Python >= 3.11 and an [HF token](https://huggingface.co/settings/tokens).

### Upgrading

```bash
uv pip install -U ocr-bench    # needs huggingface-hub >= 1.0
```

- **Results repos from 0.0.9 and earlier cannot be resumed under 0.0.10.** `PREPROCESSING_VERSION = 3` (XML-delimited image-verification prompts, `"reason"`-before-`"winner"` JSON schema, and 8,000-char / 1,536-px defaults) changes the resume provenance hash, and results from 0.0.4 and earlier also lack per-comparison provenance. Re-judge with `ocr-bench judge <dataset> --full-rejudge` (this costs a full judge run again), or write to a new results repo with `--save-results`. `--full-rejudge` is a `judge` option; `bench` has none.
- **Both-order judging is now the default (`--both-orders`) — default call ceiling doubled.** Each non-identical pair makes 2 judge calls (both A/B orders) unless you pass `--single-order`. Resuming a completed compatible single-order results repo under the default fails closed and prompts you to pass `--single-order` or `--full-rejudge`.
- **The default judge is `Qwen/Qwen3.8-27B` (unpinned on HF Inference Providers since 0.0.9).** Boards judged with different defaults or providers are not comparable. To continue a provenance-stamped board judged with an earlier default (and matching preprocessing version), pass that `--model` explicitly (`--judge-model` with `bench`).
- **Private or gated sources stay private.** New output and results repos are created private, and `run`/`judge`/`bench` stop before writing to an existing public repo unless you pass `--public`. A viewer Space for private results is created private and needs an `HF_TOKEN` secret with read access to the results.

## Status

Working proof of concept. The core pipeline (run → judge → view) is functional. Not polished production software — expect rough edges. This is an early-stage project to explore the idea of VLM-judged OCR leaderboards, and gather feedback on the concept and implementation!
