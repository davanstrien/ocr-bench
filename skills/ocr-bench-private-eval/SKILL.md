---
name: ocr-bench-private-eval
description: Build a private OCR leaderboard with ocr-bench on HF Jobs - a user's own pages in a private dataset, OCR outputs from model recipes or brought by the user, a VLM judge run as a Job, and an optional scores-only public board. Use when a user wants to know which OCR model works best on their documents without publishing the documents.
---

# Private OCR eval with ocr-bench

The user wants to rank OCR models on their own pages. The pages, the OCR outputs and the judge's reasons stay in private Hub repos. Only `ocr-bench share` publishes anything, and it publishes scores and judge settings only.

The full human guide is [docs/private-eval.md](../../docs/private-eval.md). Read it once. This file gives the order, the checks and the points where you must stop and ask.

## Stop and ask the user before

1. **Each paid step.** OCR Jobs (`run`) and the judge Job. Give the estimate first:
   - OCR: `ocr-bench run ... --dry-run` shows each model's flavor; price from `hf jobs hardware`.
   - Judge: scheduled call ceiling before blank/identical filtering is **`pages × C(models, 2) × orders × judges`** (`orders = 2` under default `--both-orders` to balance observed A/B orders, or `orders = 1` with `--single-order`); adaptive stopping usually uses fewer. The proof-of-concept rate was ~$0.0014 per call at 8,000 chars and 1,024 px — run a small pilot first (e.g. `--max-comparisons 500`) to measure actual cost and speed at the 1,536 px default before sizing a full run. `--max-comparisons` caps scheduled judge calls **per invocation, not cumulative** (parse retries and schema fallbacks inside a slot can add extra requests): when resuming a capped run, ask the user again and set `--max-comparisons` to the **additional** calls approved for that invocation.
2. **Anything public.** `share` creates a missing board repo private; making it public (the repo's Settings page, `hf repos settings <board-repo> --repo-type dataset --public` with `hf` 2.0 or later, or `share --public`) needs the user's OK. Show the `--dry-run` files first.
3. **Where the pages go.** The default judge (`Qwen/Qwen3.8-27B`) sends each page image to a third-party provider routed through HF Inference Providers. Say so, and ask whether that is acceptable. If not, the user chooses an endpoint that meets their needs and you pass it with `--model`: an HF Inference Endpoint, a model served on a Job ([Serve Models on Jobs](https://huggingface.co/docs/hub/jobs-serving); `--model https://<job-id>--8000.hf.jobs/v1/:<org>/<model>`; the HF token is sent), or an OpenAI-compatible server that needs no API key. Only the default judge has been checked against ground truth.

Use full repo ids (`<user>/name`) in every command. For table-dense material, use `--criteria table-fidelity` instead of `body-text` (one criterion per board).

Never change the visibility of a source, OCR output or results repo. Never publish the OCR output repo or the results repo: they contain page text and judge reasons that quote the page.

## Steps

1. **Pages.** A private dataset, one row per page: `image` (required), `page_id` (recommended), and optional slice columns (`collection`, `decade`, `doc_type`). From a local folder: a `metadata.csv` with a `file_name` column plus the user's columns, then `load_dataset("imagefolder", data_dir=...)` and `push_to_hub(..., private=True)`. Split multi-page TIFFs or PDFs into one image per page first. The slice column name and its labels are published by `share` as they are: check with the user that they may be public. At most 50 labels per slice column. Aim for 300–500 pages, one or a few per document, more than 10 pages per slice the user cares about (a model needs 10 judged pages in a slice to be ranked there), and a few labelled blank pages.
2. **OCR outputs.** Either:
   - **Recipes on Jobs:** `ocr-bench run <source> <ocr-repo> --models ... --dry-run`, then the same with `--no-wait`. Models: `ocr-bench run --list-models`. Each model becomes a PR config on `<ocr-repo>`. Wait until every Job has finished (`hf jobs ps`, `hf jobs logs <id>`) before the audit. Use `--from-prs` in later steps.
   - **Bring your own:** one dataset with `image` and one text column per model. The column name is the model's name, and `share` publishes it: check it may be public. `"[OCR ERROR]"` marks a failed page. Use `--columns <names>` in later steps.
3. **Audit (free).** `ocr-bench audit <ocr-repo> --from-prs --screen --json` (or `--columns ...`). Report to the user: models with many empty outputs, error placeholders, loops, text on blank pages, and the suggested text cap. Exit code 1 means the outputs would break a judge run; 2 means the audit could not run.
4. **Judge, as a Job** (after the cost OK):

   ```bash
   hf jobs run --detach --timeout 3h --flavor cpu-upgrade -s HF_TOKEN \
     ghcr.io/astral-sh/uv:python3.12-bookworm \
     uvx "ocr-bench==<version>" judge <ocr-repo> --from-prs \
       --criteria body-text --max-ocr-text-len <cap from audit> \
       --max-comparisons <budget> --save-results <results-repo> --private
   ```

   - `<version>` is the latest ocr-bench on [PyPI](https://pypi.org/project/ocr-bench/) (0.0.10 or later for `--both-orders` default, `--reasoning-effort`, XML prompts, and 8,000-char / 1,536-px defaults); use the same version locally (`uv tool install ocr-bench`). `<budget>` is the scheduled judge-call limit for **this invocation** (not cumulative — size it from a small pilot or roughly `approved_spend ÷ per_call_cost`; default `--both-orders` uses 2 calls per non-identical pair, `--single-order` uses 1). `<cap from audit>` is the cap `audit --screen` suggests (the defaults are `--max-ocr-text-len 8000` characters and `--judge-image-dim 1536` px; omit `--max-ocr-text-len` if `audit --screen` suggests no higher cap). Pass `--reasoning-effort {none,low,medium,high,xhigh}` when using a reasoning-capable judge that benefits from it (for example `low` on a self-hosted Job judge).
   - The user must be logged in (`hf auth login` or `HF_TOKEN`); `-s HF_TOKEN` passes that token to the Job. `hf jobs run --help` shows the Job flags; Jobs docs: [Jobs overview](https://huggingface.co/docs/hub/jobs-overview).
   - Always set `--timeout`: a Job stops after 30 minutes by default. The historical 1,024 px / `--concurrency 12` rate was ~85 calls/min (so 22,400 calls takes ~4.4 hours); size `--timeout` from a small pilot at the current 1,536 px / `--concurrency 8` defaults.
   - Follow with `hf jobs logs <id>`. Check the end state with `hf jobs inspect <id>`: a timeout shows as `ERROR`, `Job timeout`.
   - If it stopped early, ask the user before resuming paid work, then set `--max-comparisons` to the **additional** calls approved for the next invocation. `judge` reuses checkpoints pushed at batch/chunk boundaries after at least 500 judge calls by default. The leaderboard and order-bias diagnostics are printed at the end.
   - To add a model later, get its outputs and run the same command: only the new pairs are judged.
   - If `judge` says the inputs changed (for example, one model was re-run, or the results repo was judged before `PREPROCESSING_VERSION = 3` — XML-delimited image-verification prompts and 8,000-char / 1,536-px defaults), ask the user before `--full-rejudge` or a new results repo: either costs a full run. If resuming a completed compatible single-order results repo under default `--both-orders`, `judge` tells you to pass `--single-order` or `--full-rejudge`.
5. **Report.** The leaderboard with confidence intervals, the Pages column (the pages a model was compared on; fewer pages can mean failed outputs, or pairs that were not judged there), and which models overlap. Without rank ranges, do not call two models different when their intervals overlap. For a stronger test, run `share --dry-run` (step 6) and read the rank ranges on the card: a range of one rank means the model tested clearly apart from every other ranked model. A wider range does not always show which models it is apart from. Suggest `ocr-bench view <results-repo>` (local, needs `ocr-bench[viewer]` and a login that can read the results and the source) to read comparisons and vote.
6. **Share (only if the user wants a public board).**
   - Dry run first: `ocr-bench share <results-repo> <board-repo> --alias <public name> [--slice-column <col>] --dry-run`. Show the user the files in `./ocr-bench-share-<alias>`.
   - Then run the same command without `--dry-run`. The board repo is created private; give the user its URL to check. Use a new or empty board repo. Updating an existing public board repo also requires `--public` (refused without it).
   - Make it public only after the user agrees, as `share` prints: the repo's Settings page, or `hf repos settings <board-repo> --repo-type dataset --public` (`hf` 2.0 or later; check with `hf version`).
   - `share` reads the results repo, and with `--slice-column` also the source dataset, so the token needs read access to both.
   - `share` refuses a board whose models cannot all be ranked against each other, and a results repo whose last judge run did not finish. Slice boards need page images in the source.

## Key facts

- Private source → `run` and `judge` create private output and results repos, and stop before writing to an existing public repo.
- `judge` visits the sample in a random order, so a budget stop judges a random subset of pages.
- Boards with different judges, or the same judge model on different providers, are not comparable.
- ocr-bench measures transcription quality on these pages. Do not report speed or throughput rankings from it.
- ocr-bench is a proof of concept (before 0.1.0). If a flag in this file fails, check `ocr-bench <command> --help`.
