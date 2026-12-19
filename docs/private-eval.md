# Build a private OCR evaluation

Use a private Hugging Face Bucket for a shared workspace, or a protected local directory for an offline one. Keep pages, reference text, rules, transcriptions, votes and judge reasons private. A separate Hub dataset can hold a scores-only board.

This guide covers the unreleased v0.1 CLI. Install from the [source checkout](../README.md#try-it-locally). For automated operation, see the [private evaluation skill](../skills/ocr-bench-private-eval/SKILL.md) and [AGENTS.md](../AGENTS.md).

```text
init → add-output → audit → score | rules | judge → share
```

## 1. Decide what can leave your machine

| Action                               | Data boundary                                                                                                                |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| `init`, `add-output`                 | Read local input files and write to the chosen workspace. A Bucket stores private data on the Hub.                           |
| External OCR production              | `saturate`, `uv-scripts` or your own producer controls where images go. Check its storage, endpoint and costs separately.    |
| `inspect`, `audit`, `score`, `rules` | Read workspace data without calling a VLM. Bucket access still requires network connectivity.                                |
| `judge --dry-run`                    | Read metadata, outputs and any existing votes to plan work; no image requests or paid comparisons.                           |
| `judge`                              | Send scheduled page images and both OCR candidates to each selected judge. Store reasons privately; they may quote the page. |
| `share --dry-run`                    | Read private workspace data, check the projection and write board files locally. No destination write.                       |
| `share`                              | Write verified scores and public fields to a separate Hub dataset.                                                           |

Do not upload restricted material even to a private Bucket without authorization. For fully local evaluation, use a local workspace and choose `score` or `rules`. Treat CLI reports and logs as private: they may contain paths, IDs and configuration details.

```bash
ocr-bench doctor --json
ocr-bench schema all --json
W=hf://buckets/your-namespace/private-ocr/books-v1
# Alternatively: W=./private-books-v1
```

Set `HF_TOKEN` through a secret manager for Bucket access. Use a Hub client with Bucket support. `init` creates a missing Bucket private and refuses a non-private one. Serialize writers targeting the same key: Bucket writes do not provide conditional create. Use a new prefix for each snapshot.

## 2. Freeze the pages and optional reference layers

Choose representative documents, including difficult layouts and known blanks. Split PDFs and multipage images into individual page images. Keep all pages from one document together. For example, put `book01/001.png` and `book02/001.png` below `images/` and create `pages.csv`:

```csv
page_id,document_id,split,image_relpath,language,is_blank
p001,book01,dev,book01/001.png,en,false
p002,book02,dev,book02/001.png,fr,false
```

Page IDs and relative image paths must be unique. `--images-dir` copies images and derives or verifies `image_sha256`, `width` and `height`. Without it, supply all three in the manifest; metadata alone cannot support paid image comparisons. Declare any extra slice columns explicitly. Their names and values are published when sharing.

Ground truth may cover just part of a split. Example `gt.csv`:

```csv
page_id,gt_text,gt_scope,gt_version
p001,Printed in London in 1871.,all-text,v1
p002,Imprimé à Paris en 1872.,all-text,v1
```

Use a consistent `gt_scope` (`all-text`, `body-text` or `diplomatic`) and `gt_version` per split for sharing. Optional `rules.jsonl` can express requirements for individual pages or all pages (`*`). `params_json` is a JSON-encoded **string**:

```jsonl
{"rule_id":"r1","page_id":"p001","rule_type":"present","params_json":"{\"pattern\":\"London\"}","category":"place"}
{"rule_id":"r2","page_id":"*","rule_type":"absent","params_json":"{\"pattern\":\"Assistant:\"}","category":"format"}
```

```bash
ocr-bench init "$W" --metadata pages.csv --images-dir images --slice-columns language \
  --gt gt.csv --rules rules.jsonl --json
ocr-bench inspect "$W" --json
ocr-bench doctor "$W" --json
```

Omit `--gt` or `--rules` when unavailable. `inspect` summarizes manifests without reading image or OCR payloads. `doctor` checks dependencies and optional workspace metadata; only `--judge-url URL` requests an endpoint probe. It does not certify a judge's accuracy or ability to process an image.

## 3. Import one output per producer and configuration

Use `saturate`, a recipe from [uv-scripts/ocr](https://huggingface.co/datasets/uv-scripts/ocr), or your own system outside ocr-bench. Preserve the original string page IDs. Export one row per produced page, for example `alpha.jsonl`:

```jsonl
{"page_id":"p002","raw_text":"Imprimé à Paris en 1872.","status":"ok"}
{"page_id":"p001","raw_text":"Printed in London in 1871.","status":"ok"}
```

```bash
ocr-bench schema outputs --json
ocr-bench add-output "$W" --run-id alpha-v1 --model-name Alpha --input alpha.jsonl --json
ocr-bench add-output "$W" --run-id beta-v1 --model-name Beta --input beta-shards/ --json
```

- Use a CSV, JSONL or Parquet file, or a directory containing `*.parquet` shards. Directory import projects supported columns, ignoring unrelated producer fields. Single files should match the schema.
- `id` can supply `page_id`; `markdown` or `text` can supply `raw_text`. Set `--page-id-col`, `--text-col` or `--status-col` for other names. Rows may be unordered; duplicate and unknown page IDs are rejected.
- Supply `status` explicitly: `ok`, `empty`, `error`, `timeout` or `truncated`. Use `raw_text: ""` for an error with no text. Missing statuses trigger a warning and inference from errors, sentinels, `finish_reason` and empty text. Missing pages are not silently dropped.
- Record provenance where available: `--model-id`, `--model-sha`, `--recipe-url`, `--recipe-sha`, `--producer-kind byo|organizer`. Keep credentials out of all fields. Re-importing identical output under the same ID skips rewriting; a changed result needs a new ID.

## 4. Audit before paying for comparisons

```bash
ocr-bench audit "$W" --split dev --screen --json
```

Use `--split` on every evaluation and board when multiple splits exist. Use `--runs alpha-v1 beta-v1` to restrict an evaluation. `audit` reads outputs but not images, GT or rules. Check `data.overall`, `warnings` and, on a gate refusal, `error.details.overall`.

Coverage is the fraction of applicable pages with `ok` or `empty` outputs. Truncated rows reduce coverage; missing, timeout, error and error-sentinel rows count as confirmed failures. `audit` needs at least two candidates at 90% coverage. `--screen` needs three candidates for peer agreement, length outliers and blank/text disagreements. With fewer, loop rates still work. Inspect flagged pages privately; peers can all make the same mistake.

## 5. Pick the evaluations that answer your question

### Ground truth: `score` → `gt`

```bash
ocr-bench score "$W" --split dev --normalize reading --json
```

Lower `cer_all` is better: pooled character edit distance divided by reference characters. `bwer` counts missing and extra words without requiring the same order. Also compare median page CER, content recall and digit recall. Only pages with GT contribute; failures and detected loops are scored as empty text. `reading` folds long s and common ligatures, `diplomatic` preserves them while normalizing whitespace and Unicode, and `raw` compares unchanged text.

### Requirements: `rules` → `rules`

```bash
ocr-bench rules "$W" --split dev --json
```

Higher pass rate is better. Hygiene checks cover confirmed errors, loops, formatting artifacts and text on labeled blank pages. Private rules support `present`, `absent`, `order`, `max_occurrences`, `blank_expect_empty` and `length_range`. A failed output fails every applicable check, including negative assertions. `--no-hygiene` selects only authored rules. `--rules-file` overrides the stored layer for that evaluation only; sharing uses the stored layer.

### Image fidelity: `judge` → `judge`

```bash
ocr-bench judge "$W" --split dev --epoch-id pilot --judge-slug panel \
  --criteria body-text --max-comparisons 20 --dry-run --json
```

Review `privacy_disclosure`, `calls_this_invocation`, `remaining_scheduled_calls` and `would_hit_budget` in `data`. Obtain approval for the recipient and cost before using `data.run_command` without `--dry-run`.

- The default is `Qwen/Qwen3.8-27B` via HF Inference Providers. Override with `OCR_BENCH_JUDGE` or explicit `--model` arguments. Use `provider:org/model` to pin a provider or an approved OpenAI-compatible URL such as `http://localhost:8000/v1/:org/model`. For a jury repeat `--model`. Do not paste endpoint secrets into commands or public labels.
- Live `judge` runs require an explicit budget (`--max-comparisons N` per invocation, or `--unlimited`) and verify coverage eligibility and shard writability before creating an epoch or spending calls. The default ceiling is `pages × candidate pairs × 2 orders × judges`. One surviving order still gives a pair weight of one. Exact matches after preparation can auto-tie, and pairs where both texts have fewer than 20 characters are skipped by default. `--single-order` lowers cost but loses per-pair order balancing. `--max-comparisons` limits scheduled calls per invocation, **not** total HTTP requests or cumulative cost.
- For private, pinned self-hosted judging on dense pages, you can serve `Qwen/Qwen4-35B-A3B-FP8` ephemerally on HF Jobs (`vllm/vllm-openai:qwen4`, `--expose 8000`, `rtx-pro-6000`), pass `--model "https://<job-id>--8000.hf.jobs/v1/:Qwen/Qwen4-35B-A3B-FP8" --reasoning-effort low`, and cancel the Job immediately when finished.
- Profiles are `default`, `body-text`, `table-fidelity` and `historical-print`. Defaults cap normalized text at 8,000 characters and the image's longer side at 1,536 pixels. Consider `--spread-image-dim` for wide pages. Use `--reasoning-effort` only if supported by the chosen backend.
- Epochs pin the selected output digests, judge specifications, split, criteria and preprocessing settings. Checkpoints append vote shards, normally every 500 scheduled calls. On exit 3, review failed calls and remaining work; authorize a new budget before using `data.resume_command`. Preserve `--runs` if new candidates were imported. For changed inputs or settings choose a fresh `--epoch-id`.

Compare the independent tables, not just the top number. The default minimum coverage for each lane is 90%. Confidence intervals resample whole documents. The judge averages votes within orders and then across observed orders, fits Bradley–Terry ratings, and reports order bias. A confirmed one-sided failure loses by default; double failures contribute no weight. All-win or all-loss candidates are reported separately. Missing ratings do not mean zero. Check sample sizes, unresolved comparisons and interval overlap, especially on small slices.

## 6. Review a scores-only board

```bash
ocr-bench schema board --json
ocr-bench share "$W" your-namespace/books-board --alias books --split dev \
  --lanes gt rules judge --epoch-id pilot --judge-slug panel \
  --dry-run --output-dir ./board-preview --json
```

Choose only the lanes you evaluated. `share` recomputes GT and rule scores over imported candidates and derives judge ratings from the selected epoch's stored votes. It does not launch a judge. Match the intended normalization, hygiene and coverage settings, and check that the chosen epoch is complete before publishing.

Review `README.md`, `board.json` and each selected lane's `*_overall.jsonl` and `*_slices.jsonl` files (`gt`, `rules`, `elo`). The public `sha256-salted-v1` commitment covers the canonical page manifest. Neither the salt nor the unsalted snapshot ID is shared. The commitment is not encryption or proof that labels are safe. Check the alias, destination, split, slice columns and values, model names and IDs, GT version, rule categories, epoch ID and judge settings. Avoid identifying tiny groups.

After approval, repeat the command without `--dry-run` **and** `--output-dir`, passing `--confirm-plan <plan_sha256>` from the reviewed preview (`plan_sha256` binds board files plus `--public` and `--replace`, so any content or flag change fails closed until you re-preview). Native judge epochs must be complete before sharing unless `--allow-incomplete-judge` is explicit. `--dry-run` refuses to overwrite a non-empty directory that is not a verified preview for the same board. The new board is private by default. `--public` creates a public board or permits updating an existing public one; it does not change existing visibility. `--replace` allows another alias, not foreign files or a different declared board identity. The write is one commit against the inspected parent revision. If it changed, review the new state rather than forcing an update. Never make the workspace public.
