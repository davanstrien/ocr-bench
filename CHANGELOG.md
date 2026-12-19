# Changelog

Notable changes to ocr-bench. Each release has a section headed `## [X.Y.Z] - YYYY-MM-DD`.
The release workflow uses that section as the GitHub release notes; see [RELEASING.md](RELEASING.md).

ocr-bench is a proof of concept. Before 0.1.0, any release can change the CLI, the defaults
or the results format. Pin an exact version (for example `ocr-bench==0.0.5`) if you depend on
current behaviour.

## [Unreleased]

### Bucket-first evaluation (v0.1 development)

- **Breaking workflow change:** `init → add-output → audit → score | rules | judge → share` replaces dataset-based orchestration and the viewer. Start a private Hugging Face Bucket or local workspace. Import page-keyed transcriptions from external `saturate`, `uv-scripts` or custom producers; no built-in model registry or automatic migration of past results.
- Added document-disjoint snapshots, immutable output manifests, split and slice selection, and independent `gt`, `rules` and `judge` lanes with coverage reporting and document-level bootstrap intervals.
- Added judge preflight, per-invocation call budgets, pinned epochs and append-only vote shards. Resume compatible work without repeating completed votes. Report one-sided failures and separated candidates explicitly.
- `share` now previews and publishes allowlisted scores-only boards with a salted page-manifest commitment. Destination checks protect visibility, board identity, existing files and concurrent changes.
- Added `inspect`, `schema`, `doctor`, auto-detected agent mode (`--format human|agent|json|quiet` and `--json`), plain untruncated tables without `rich`, executable spend/publish consent (`--max-comparisons`/`--unlimited`, `--confirm-plan`), `page_id` in `audit --screen` findings, actionable next steps and exit codes 0/1/2/3. See [AGENTS.md](AGENTS.md) and the [private evaluation guide](docs/private-eval.md).
- Added Hypothesis property tests for workspace, scoring and privacy invariants (`tests/test_invariants.py`).

## [0.0.10] - 2026-12-17

### Upgrading from 0.0.9 and earlier

- **Full rejudge required:** `PREPROCESSING_VERSION = 3` (XML-delimited image-verification prompts, `"reason"`-before-`"winner"` JSON schema, and 8,000-char / 1,536-px defaults) changes the resume provenance hash. Results repos judged with `0.0.9` or earlier fail closed on resume and need `--full-rejudge` or a new `--save-results` repo.
- **Default call ceiling doubled (`--both-orders` is now the default):** every non-identical pair schedules 2 judge calls (both A/B presentation orders; ceiling `pages × C(models, 2) × 2 × judges`) unless you pass `--single-order`. `--max-comparisons` caps scheduled judge calls **per invocation** (not cumulative).

### Behaviour changes

- **Hardened judge prompt & XML output delimiters across all criteria profiles (`default`, `table-fidelity`, `body-text`):**
  - Replaced `---` output fences with `<output_a>` / `<output_b>` XML tags so Markdown horizontal rules inside OCR outputs cannot collide with prompt boundaries, and escaped embedded `<output_a>`/`<output_b>` opening and closing tags (case-insensitively) before prompt formatting.
  - Added explicit image-verification framing to the prompt header and Faithfulness criterion (verify numbers, spellings, abbreviations, and completeness directly against the image; silently rewriting or modernizing visible text is a faithfulness error).
  - Ordered `"reason"` before `"winner"` in both the prompt JSON instruction and `JUDGE_SCHEMA`, instructing the judge to cite concrete visual differences verified against the image before stating the verdict.
- **Raised default judge caps:** `--max-ocr-text-len` (`MAX_OCR_TEXT_LENGTH`) now defaults to `8000` characters (up from `2500`), and `--judge-image-dim` (`MAX_IMAGE_DIM`) now defaults to `1536` px on the longer side (up from `1024`).
- **`PREPROCESSING_VERSION = 3` (breaks resume from `0.0.9` and earlier results repos):** the hardened prompt framing, XML delimiter escaping, and new cap defaults bump `preprocessing_version` in the resume provenance hash, so results repos judged with `0.0.9` or earlier fail closed on resume and need `--full-rejudge` or a new results repo.
- **Both-order judging is now the default (`--both-orders` / `--single-order`):** `judge`, `bench`, and `build_comparisons` now schedule every non-identical `(page, model_a, model_b)` pair in both A/B presentation orders (`swapped=False` then `swapped=True`) by default to reduce position bias, while identical-output auto-ties remain a single row. Pass `--single-order` to revert to one seeded display order per pair (halving judge calls). `--max-comparisons` caps scheduled **judge calls per invocation** (2 calls per non-identical pair under default `--both-orders`, or `2 * judges` in a jury; pass `--single-order` for 1 call per pair; parse retries and schema fallbacks inside a slot can add extra requests). `both_orders` is recorded in `metadata` and included in `evaluation_provenance_hash`, so resuming a completed single-order results repo under the default both-order mode fails closed with a hint to pass `--single-order` or `--full-rejudge` (when `preprocessing_version` matches).
- **One row per judge vote in `comparisons` (and mean-vote jury aggregation):** `ComparisonResult` and the `comparisons` Parquet config now record `judge_model` (individual backend name, `""` for auto-ties) and `finish_reason` (`"stop"`, `"length"`, `""` for auto-ties/legacy). In multi-judge jury mode (`--model` repeated), each `(pair, shown_first, judge_model)` vote is stored as its own row instead of collapsing judges via strict majority into concatenated reason strings, and Bradley-Terry scoring aggregates jury votes by equal-weight mean within each observed presentation order (and across observed orders) rather than strict majority. Resume skips already-completed `(pair, shown_first, judge_model)` votes (and checkpoints completed votes from earlier judges if a later judge aborts fatally) so interrupted runs top up only missing orders or judges. Older Parquet files lacking `judge_model` or `finish_reason` remain backward-compatible on load.

### New

- **Order-balanced, pair-weighted Bradley-Terry fitting:** `compute_elo` and page-level bootstrap resampling now aggregate vote rows on each `(sample_idx, model_a, model_b)` pair hierarchically — averaging within each observed presentation order first, then equally across observed orders to total pair weight `1.0` (`0.5` per presentation order when both orders are observed, even if one order had partial jury failures). Hard order flips `(A, B)` cancel cleanly to a tie (`0.5/0.5`), soft flips `(A, tie)` score `0.75/0.25`, and bootstrap CIs are not artificially narrowed by repeated votes on the same page-pair.
- **Order-bias and flip-rate diagnostics:** added `compute_order_bias_diagnostics` (`both_order_pairs`, `order_consistency`, `hard_flip_rate`, `first_shown_win_rate`), recorded in `EvalMetadata`, printed in the `judge` console summary and results card, and surfaced in `ocr-bench share` (`board.json` and the `Order-bias check` line in the shared board card).
- **Structured JSON Schema output (`response_format: json_schema`):** `InferenceProviderJudge` and `OpenAICompatibleJudge` (including `.hf.jobs` endpoints, replacing legacy `extra_body={"guided_json": ...}`) now request `JUDGE_SCHEMA` (with `additionalProperties: False`) via OpenAI-standard `response_format: json_schema` using a fresh per-call payload dict, with cached per-backend fallback to `{"type": "json_object"}` once a fallback request succeeds after a non-page-specific HTTP 400/422 rejection (scrubbing provider error bodies from backend warnings and fatal errors).
- **`--reasoning-effort` flag:** added `--reasoning-effort {none,low,medium,high,xhigh}` to `judge` and `bench`, threaded into all judge backends (preserving `enable_thinking: False` when explicitly set to `none` on thinking-default backends), recorded in `metadata`, the results card, and `share` (`board.json` and shared card), and included in `evaluation_provenance_hash` when set.
- **Parse retry, `finish_reason` tracking, and per-model failure breakdown:** judge backends now retry once on empty or unparseable responses (skipping the retry when `finish_reason == "length"` so truncated calls are neither duplicated nor undercounted), log structured warnings when `finish_reason == "length"`, and report truncated judge calls and per-model failed comparison counts in `judge` CLI output and `metadata` (`judge_truncated_calls`, `judge_failures_by_model`).

### Docs

- Synced `docs/private-eval.md`, `skills/ocr-bench-private-eval/SKILL.md`, `README.md`, `CLAUDE.md`, `RELEASING.md`, and `ocr-bench share --help` for both-order call budgets, per-invocation `--max-comparisons`, batch/chunk checkpoint boundaries, `--reasoning-effort`, order-bias diagnostics, `uv lock --no-config`, and existing-public `share` guards.

## [0.0.9] - 2026-12-04

### Behaviour changes

- **Default judge unpinned from Novita:** `DEFAULT_JUDGE` is now `Qwen/Qwen3.8-27B` (routed automatically through HF Inference Providers) instead of `novita:Qwen/Qwen3.8-27B`, because Novita no longer serves `Qwen/Qwen3.8-27B`. `InferenceProviderJudge` now sends `reasoning_effort: "none"` by default for Qwen models (verified across active HF Router providers; explicit `novita:Qwen/...` specs keep `chat_template_kwargs: {"enable_thinking": False}`). Pass `provider:org/model` or an HF Jobs / Inference Endpoint URL to pin a specific backend.
- **`PREPROCESSING_VERSION = 2` (breaks resume from pre-0.0.9 results repos):** the updated HTML normalization and auto-tie rules bump `preprocessing_version` in the resume provenance hash, so results repos judged with 0.0.8 or earlier fail closed on resume and need `--full-rejudge` or a new results repo.
- **Removed experimental targeted adaptive mode:** `--adaptive-strategy`, `--size-tie-ratio`, `--size-tie-min-samples`, and `ocr_bench.adaptive` were removed (`-860` lines). Adaptive judging now runs one unified balanced five-page batch loop (#95).
- **`ocr-bench share` visibility guard:** `share` now refuses to write to an existing public destination repo unless `--public` is passed, matching `run` and `judge` visibility enforcement (#98).

### Fixes

- **Atomic Hub publishing (#98):** `publish_results` and `publish_checkpoint` now write Parquet shards and `README.md` in a single atomic `HfApi.create_commit` (cleaning up any stale multi-shard `.parquet` files in the same commit) instead of sequential pushes, so a mid-publish failure cannot leave `comparisons`, `leaderboard`, `metadata`, and `README.md` out of sync. Checkpoint cards also verify the `comparisons` config declaration.
- **Bradley-Terry stability & validation (#94):** added L2 regularization (`prior=0.05`) to the Bradley-Terry fit to prevent divergence on near-separated models, moved `rankable_together` into `elo.py`, validated comparison inputs (rejecting self-comparisons and malformed rows), and narrowed `_swap_reason_ab` to avoid corrupting non-label words in judge reasons.
- **Judge normalizer, parser & backend hardening (#95):**
  - Stripped stray unclosed `<script>`, `<style>`, and `<template>` tags before `HTMLParser` so unclosed markup cannot swallow the rest of a page, and hardened `<think>` / `</think>` stripping when models emit bare closing tags.
  - Restricted fail-fast `FatalJudgeError` handling to run-wide HTTP `401`/`402`/`403`/`404` errors (with a mid-run checkpoint flush before aborting) so transient or per-page `400`/`413`/`422` errors do not abort the whole run.
  - Restored `enable_thinking: False` for HF Inference Endpoints and `guided_json` for `.hf.jobs` endpoints.
- **Runner, dataset & screen hardening (#96):**
  - Pinned `uv-scripts/ocr` recipe URLs to commit SHA `bfc76153d052fe8740ccd06691e48651e250a635`, enforced destination repo visibility in `launch_ocr_jobs`, and added PR author trust checks (warning on non-404 lookup failures).
  - Caught `EmptyDatasetError` in `discover_configs`, hardened row-alignment and zero-row guards, and fixed loop / p95 text-cap suggestion calculations and console wording in `screen.py`.
- **Viewer, Space & validation hardening (#97):** allowlisted `/image/{sample_idx}` with a 64-entry LRU cache, enforced read-only mode on HF Spaces, added CSRF and winner validation on local `/vote`, keyed human annotations by stable `comparison_key` with atomic `save_annotations`, pinned viewer CDN versions, and fixed tautological viewer tests.
- Adaptive judging did not balance which output the judge sees first. `judge` builds the comparisons five pages at a time in adaptive mode (the default), and each batch replayed the same sequence of A/B choices. A pair of models could be shown the same way round on most of its pages. A judge can favour one position, and when it does, this shifts ratings in a way the 95% interval does not show.
  - A `--no-adaptive` run that finished in one go was not affected. A run that was resumed (after a `--max-comparisons` stop, or a stopped Job continued from a checkpoint) started the same sequence again for the comparisons still to judge.
  - The display order of a comparison now depends only on `--seed`, the page and the two model names. It is the same in adaptive batches, in one pass and after a resume. Each comparison is an independent even choice, so over many pages each model of a pair is shown first about half of the time; the split is not forced to be exactly even.
  - For a given seed the order differs from earlier versions. Stored comparisons are not changed. To remove the effect from an existing board, judge it again with `--full-rejudge`. When `judge` resumes a results repo, it says how many stored comparisons have no recorded display order (see `shown_first` below).
- `build_comparisons` refuses two OCR columns with the same model name. Comparisons and ratings are keyed by model name, so the two could not be told apart. The dataset loaders already rename such columns.
- A `--max-comparisons` budget kept ties from pages the run did not reach. Two identical outputs are recorded as a tie with no judge call. When the budget stopped a run, `judge` dropped the judged comparisons over the budget but kept every such tie that came after them: with `--no-adaptive`, from the rest of the sample; in adaptive mode, from the rest of the last batch of five pages. A pair of models that often give the same output got a larger share of ties, and both models were ranked on more pages than the others.
  - The run now stops at the last judged comparison that fits the budget. When more judged comparisons were still to come, nothing after that point is recorded, ties included. A later run records those ties when it reaches their pages. When no judge call fails, runs that each stop at a budget end with the same comparisons as one run with no budget.
  - Stored comparisons are not changed.
- A `judge` run on a results repo that already met the adaptive stopping rule judged one more batch of five pages before it stopped. Each such run added comparisons to a board that needed none.
  - Adaptive mode now checks the rule on the stored comparisons before the first batch. When they meet it, the run makes no judge call and says so. To judge more pages on such a board, use `--no-adaptive` (with `--max-comparisons N` for N more comparisons). A later adaptive run first finishes the batch of five pages that such a run stopped in, then checks the rule again.
  - The check is made only when the stored comparisons are exactly the first batches of five pages in the visiting order, with no batch left unfinished. A run that stopped inside a batch (at a `--max-comparisons` budget, or a Job that was stopped) is finished to the end of that batch first, and the rule is checked there. Runs that each stop at a budget therefore stop where one run with no budget stops, when every judge call gets an answer.
  - While the stored comparisons are not such a prefix for the current models and visiting order, the run judges before it checks, as before, so a rerun still makes judge calls: when a model was added after the other models were judged on later pages (until its comparisons fill the earlier batches), after an older targeted run, when judge calls keep failing (each rerun repeats them), and for results stored by a version that visited the pages in another order (before 0.0.7).
  - A run with a new model still judges: a model with no comparisons has no interval, so the rule is not met.
- A 16-bit greyscale page image reached the judge as a white image. This applied to images that Pillow loads in mode `I;16` (also `I;16L`, `I;16B` and `I;16N`), `I` or `F`, for example a 16-bit greyscale TIFF or PNG. The conversion to RGB set every value above 255 to white, so the judge compared the two outputs without the page.
  - `judge` now divides the values of such an image by its largest value, so that the lightest pixel is white and zero stays black. An image with values below zero uses its lowest value as black. The darkest pixel is not stretched to black: a blank page stays light, and faint marks such as show-through stay faint.
  - Images in other modes are sent as before. So are images in these modes whose values are all 255 or below, which includes a float image with values from 0 to 1.
  - Stored comparisons are not changed. To judge such pages again with the image, use `--full-rejudge`.
- With `--max-samples` below the dataset length, `judge` counted error outputs (such as `[OCR ERROR]`) over every row of the dataset, but it judges only the sampled rows. A model with an error output on every sampled row and text on some other row was not marked FAILED. It was published with rating 1500, no interval and no comparisons, in rank among the other models, and adaptive mode could not stop. A model with error outputs only outside the sample was published as `degraded` (⚠).
  - `judge` now counts over the judged sample. A model is FAILED when every output in the sample is an error output, and `degraded` when some are. `failed_outputs`, in the leaderboard and in the metadata, is the count in the sample: the same number as in the Coverage section of the results card. A run without `--max-samples` gives the same counts as before.
  - The warning that `judge` prints and the results card say that the count is for the judged sample. `audit` still counts over every row of the dataset, so the two can differ for one model.
  - Each row of the `metadata` config records `failed_outputs_scope`, with the value `sample`. Rows written by earlier versions have no value: their counts are over the whole dataset.
  - `share` reads that field. `board.json` records `failed_outputs_scope` as `judged sample` or `source dataset`, and the card says "Error outputs in the judged sample" or "Error outputs in the source dataset". A board shared from results judged by an earlier version keeps the "source dataset" wording, and its counts and statuses are not changed.

### New

- The `comparisons` config records the display order in `shown_first`, with the same letters as `winner`: `A` when the judge saw `model_a`'s output first (as "Output A"), `B` when it saw `model_b`'s first. So `winner = shown_first` selects the comparisons that the first output shown won.
  - It is empty for an auto-tie, which no judge saw, and for rows written by earlier versions. A judged row with an empty `shown_first` was written before this fix.
  - The `winner` and `reason` columns are unchanged: both refer to `model_a` and `model_b`. In a stored `reason`, "Output A" means `model_a`, also when the judge saw it second.
- Each row of the `metadata` config records `adaptive` (whether the run judged in adaptive batches or with `--no-adaptive`), `preprocessing_version` (bumped to `2` for the updated HTML normalization and auto-tie rules), and `ocr_bench_version` (the version that judged). A row describes its own run: after a resume, earlier comparisons in the repo can come from another mode or version.
- The board card that `share` writes says more about how sure a ranking is and what it rests on. Share a board again to update its card.
  - **Rank range.** Each ranked model has a rank range. Its first rank is one more than the number of models that test clearly above it; its last rank leaves out only the models that test clearly below it; the range is widened, if needed, to include the model's own rank. One model tests clearly above another when the 95% interval of the difference between their ratings, on the same resampled pages, is above zero.
    - This test can separate two models whose own 95% intervals overlap, so the card no longer says that overlapping intervals mean the models are not separated.
    - A range of one rank means the model tested clearly apart from every other ranked model. A wider range does not always show which models it is apart from, and two ranges that are both wider than one rank do not always decide a pair.
    - Each pair is tested on its own, with no correction for the number of pairs. In simulations, 4 to 7 in 100 pairs of equally good models tested apart by chance on 20 pages or more. The card gives that rate.
    - A model on fewer than 20 pages is not tested against any model, which can only widen the ranges. On fewer pages the test called equally good models apart more often (in simulations about 9 in 100 pairs at 10 pages). A board with fewer than two models on 20 pages or more has no rank ranges. The 10-page minimum for a slice board and the adaptive stopping rule are not changed.
    - There are no rank ranges from fewer than 100 bootstrap resamples.
  - **Pages per pair.** The card gives the smallest and largest number of pages a pair of models was compared on, and why a pair is not compared on a page. It also gives the number of pairs that were never compared with each other, as after a targeted run. For results that do not record `--min-chars`, the card says that it does not give the rules by which a pair was left out.
  - **Cut outputs.** When the judge's copy of an output was cut at the text cap on some pages, the card gives the number of those pages for each model. The judge did not see the end of those outputs. For comparisons stored without this information, the card says that the count is not recorded.
  - The link to the judge prompts goes to the ocr-bench version that judged, when the results record it.
  - `overall.jsonl` has the new columns `rank_low`, `rank_high` and `truncated_pages`; `slices.jsonl` has `rank_low` and `rank_high`; `board.json` has `pair_pages_min`, `pair_pages_max`, `pairs_never_compared` and `judged_with_version`.
- `load_existing_comparisons` gives `truncated_a` and `truncated_b` as `None`, not `False`, for a stored row that does not record them.
- `Leaderboard.rank_range` holds the rank range of each model after a bootstrap. It is empty with fewer than 100 resamples, or with fewer than two models on 20 pages or more.

## [0.0.8] - 2026-11-09

The board card that `share` writes is easier to read and to query, and it names the repo it was built for. Share a board again to update its card.

### Behaviour changes

- `plan_share` needs the board repo (`board_repo=`), and `board.json` records it as `repo`. `push_share` refuses to push a board to any other repo. The CLI passes the `share` destination, so CLI use does not change.
- The board repo must be a Hub repo id with a namespace (`namespace/name`, ASCII, checked with `huggingface_hub.utils.validate_repo_id`), also in a dry run. A board repo that is the results repo or the source is refused before any file is built.
- The card names the board repo, so the check that no file names the results repo or the source allows a mention inside the board's own repo id: a board repo such as `me/scans-board` for a source `me/scans` can be shared. Any other mention of a private repo, also one that overlaps the board id, is still refused.
- The Size column uses the parameter count the Hub records for each model's safetensors files, read without a token, for every public model on the Hub. The built-in registry's size is used only when there is none (Tesseract shows `n/a`). The Hub count covers the whole model, vision encoder and all experts included, so some sizes differ from earlier boards and from model names (GLM-OCR: 1.3B, not 0.9B; dots.ocr: 3B, not 1.7B).

### New

- The card:
  - opens with what the board is, a link to ocr-bench, and how to read a rating, its 95% interval, Size and Pages;
  - names the columns Rating and 95% interval (a Bradley-Terry fit on an Elo-like scale);
  - links each model name that is a Hub repo id to its model page (for `baidu/Unlimited-OCR-2 (tiled)`, the id);
  - gives each ⚠ model's number of error outputs in the source dataset, and explains a FAILED row;
  - shows slice labels and the slice column as code;
  - gives the judge, with a link to the judge prompts at that ocr-bench version, the size of the judged sample, the comparisons and the judge date. The prompt hash, caps and fingerprint stay in `board.json`;
  - ends with `load_dataset` lines and a collapsed section of DuckDB queries that name the board repo.

## [0.0.7] - 2026-11-09

### Behaviour changes

- `judge` visits the judged sample in a seeded random order. Before, without `--max-samples` below the dataset length, it visited the rows in dataset order, so a `--max-comparisons` budget or adaptive stopping on a sorted dataset (by collection, decade or document) judged only its first rows. When a budget or adaptive stopping ends a run early, the judged rows are now a random subset of the sample. The sample itself does not change, so the page fingerprints, resume and `share` work as before on existing results repos.
  - A results repo whose earlier run judged only the first rows keeps those comparisons. The random order applies to the rows judged from now on.
  - The order uses its own random stream, derived from `--seed`. Reusing the stream that draws the sample would bias which pages come first.
  - The sample uses a private random generator. It used to seed Python's global random generator; the sample is the same.
  - Which output is shown to the judge as A and which as B is still drawn at random, but in the new visiting order, so for a given seed it differs from earlier runs.

- `audit --screen` also counts a counting list (`- 1`, `- 2`, `- 3`, …) as a loop: the last 2,000 characters of an output of 500 or more characters hold 50 or more numbers in a row that each count up by one, with the same text between each number and the next. Such a list does not compress, because each line has a new number, so the compression test missed it. In `--json`, these rows are listed under `loop.counting_rows`, and the thresholds include `counting_run`. Peer agreement leaves out these loops, as it does the others.
  - The same-text condition keeps real numbered lists with different entries (a membership roll, a coin catalogue, numbered verse, a list of plates) from being flagged. A real list of 50 or more numbered entries with the same text in each (`1 Ditto`, `2 Ditto`, …, or folio numbers with the same word between them) is still flagged; check such rows in `loop.counting_rows`.
  - On the public Britannica board (6 models, 50 pages), the screen now finds 21 loops: the 20 it found before, and DeepSeek-OCR's 10,490-character list on row 0, which only `>5x length` flagged before.
  - On 2,230 outputs from seven public ocr-bench collections, the test flags 15 more outputs. All 15 are counting lists. No real transcription had a run longer than 23 numbers.
  - Replacing every digit with 0 before the compression test also finds these lists, but it flagged 16 numeric tables on the same outputs, so it is not used.

### New

- A guide to a private OCR eval on HF Jobs, [docs/private-eval.md](docs/private-eval.md): who sees the pages, the input dataset, OCR from recipes or your own outputs, the judge as a Job, and a scores-only board with `share`. An agent skill with the same steps and stop points is in [skills/ocr-bench-private-eval](skills/ocr-bench-private-eval/SKILL.md).
- `share` publishes a scores-only board from a results repo to a separate dataset repo: `ocr-bench share <results-repo> <board-repo> --alias <name>`. The board has the overall ranking, one board per slice with `--slice-column`, and the judge settings. It has no page text, OCR outputs, judge reasons, page ids or repo ids. Before any Hub call, `share` checks the final files: allowed columns and values only, a README rendered from them, no repo ids, and no 32-character chunk of a compared output or judge reason. If a check fails, nothing is written. Slice labels are read only after the page fingerprint of the judged source config matches. A missing destination is created private, and `share` prints how to publish it (the repo's Settings page, or `hf repos settings ... --public` with the `hf` CLI 2.0 or later); `--public` creates it public in one step. An existing destination keeps its visibility. `--dry-run` writes the files locally. Every model on a board must be rankable against every other (no two groups that were never compared, and no model that won or lost every comparison): such an overall board is refused and such a slice is left out. `share` refuses a results repo whose last judge run did not finish publishing, and slice boards need a source with page images. See the README.
- `audit --columns` reads the named text columns of a flat dataset (one column per model, named after the model), as `judge --columns` does. Before, `audit` found flat columns only from an `inference_info` column or from column names that contain `markdown`, `ocr` or `text`, so it could miss bring-your-own outputs. `--configs` takes precedence, as in `judge`.
- `judge` and `bench` report on how many pages each model is ranked. The leaderboard has a Pages column, N/M: M is the number of pages in the judged sample (`--max-samples`, or every row), and N is the number of those pages where the model took part in at least one judged or auto-tied comparison. A footnote names each model with error sentinels (placeholders such as `[OCR ERROR]`) in the sample. The results card has a Coverage section, and each new `metadata` row has `model_coverage` (JSON: `sampled_pages`, `ranked_pages` and `sentinel_pages` per model).
- `judge` prints a note when a model has error sentinels at a rate of 10% or less: they are excluded from judging, so its rank leaves out those pages. Before, only rates over 10% were reported. The threshold and the exclusion do not change.
- Before judging, `judge` and `bench` warn when `--max-ocr-text-len` truncates more than half of the outputs in the judged sample, overall or for any one model. The warning suggests a cap from the `audit --screen` checks (a cap that fits every output that no check flags), when 3 or more models have output. The default cap does not change.

These are reports only. Prompt hashes, comparison fingerprints and resume provenance do not change, so results repos from 0.0.6 can resume.

### Fixes

- An OCR output cell that is not a string (a number, a NaN, a list) is read as an empty output by `judge`, `audit` and `audit --screen`. Before, such a cell crashed them. The cell is not converted with `str()`, so the judge never sees text such as `nan`. In the audit, the cell counts as empty, and a column with no string values has no judgeable rows.
- A flat dataset with no rows stops with an error that says so. Before, it raised `IndexError`.
- `audit` and `judge` check that the dataset repo exists before they look for configs. For a missing repo, or a private repo that the token cannot read, the error is now "Dataset repo '<id>' was not found on the Hub (repo type: dataset)". Before, the error named the discussions endpoint. `audit` still exits with 2.
- The "no HF token" error of `run` says `hf auth login`, not `hf login`.

### Removed

ocr-bench is experimental, so these go without a transition release.

- `judge` does not read old metadata rows to explain a criteria or preprocessing change any more. If a comparison it would reuse (one between two models of this run) has no resume provenance hash, the run stops with the "lack resume provenance" error. Such rows come from older ocr-bench versions or an incomplete old checkpoint. Run `--full-rejudge` once. A change of criteria, criteria file, text cap, text mode or image size on stamped comparisons still stops with "resume provenance mismatch".
- `judge` does not drop old comparisons that hold an OCR error placeholder any more. The judge never compares a placeholder, so only rows from older versions can hold one, and those rows have no provenance hash.
- Results repos do not get a duplicate `leaderboard` config any more, and the README does not declare one. Load the default config: `load_dataset("<repo>")`. Existing repos keep their old `leaderboard/` folder, which stops updating. The viewer reads the default config only.
- The `PAIRWISE_PROMPT` alias and three unused viewer helpers are gone. Use `CRITERIA_PROFILES[DEFAULT_CRITERIA]`.

### Other

- Code that pairs lists that must have the same length now uses `zip(..., strict=True)`, so a mismatch raises an error instead of dropping rows silently. This covers judge results and comparisons, jury votes, fingerprints and alignment columns.
- Development: `ty` is pinned to 0.0.97 and ruff to 0.15.4. ruff also checks the `B` rules. `src/` and `tests/` are formatted with `ruff format`. CI checks the format. CI also checks that `uv.lock` resolves from <https://pypi.org/simple> only and records no `exclude-newer` setting.

## [0.0.6] - 2026-11-04

### Upgrading from 0.0.5

- `uv pip install -U ocr-bench`. Results repos from 0.0.5 can resume.
- A resume stops with a provenance mismatch if `judge` now loads a config from `main` instead of the old open PR it used before (see below). Those outputs changed, so the earlier verdicts do not apply. Use `--full-rejudge`.

### Behaviour changes

- `judge --concurrency` defaults to 8, not 1, so a run makes up to 8 judge calls at once. Pass `--concurrency 1` for sequential calls. A value below 1 is now an error. `bench` has a new `--concurrency` option with the same default.
- With PR discovery, a config that changed on `main` after its newest open PR is loaded from `main`. Before, an old open PR (for example a failed run left open after a re-run was merged) replaced the newer outputs on `main`. With `--merge`, such a PR is not merged. `judge`, `bench` and `audit` print the PRs they passed over; to use such a PR, merge it. The check compares the dates of the last commit to the `<config>/` folder on each branch. A merge commit has the merge date, so a PR merged later counts as newer even if its run is older. When a date is missing, the PR is used.

### New

- `--criteria body-text`: the default criteria, except for completeness. Completeness covers the main text, headings, footnotes and captions. Running headers, page numbers, signature marks and catchwords are optional, and the prompt tells the judge not to penalise their absence or reward their presence. Only the completeness criterion changes, so the accuracy and tie rules still see all the text. The prompt does not name other text, such as marginalia or stamps, so the judge decides. Use it when the text will be read or searched, or to compare a board with a ground truth that leaves page furniture out.
- `audit --screen`: free checks to run before a judge run. Each model's output on a page is compared with the other models' outputs on that page. The screen counts:
  - loops: the last 2,000 characters compress to less than 15% of their size, or one non-space character repeats 200 or more times;
  - outputs more than 5× the median length of the others;
  - text (100 or more characters) on blank pages, where most outputs have under 20 characters;
  - empty output (under 20 characters) on text pages, where most outputs have 200 or more.

  It also gives each model a peer-agreement score: the mean, over pages, of the median normalised Levenshtein similarity to the others, with loops left out. It prints the length distribution of the outputs that no check flagged, and suggests a `--max-ocr-text-len` that fits them all. The screen needs 3 or more models whose outputs are not all empty or error placeholders. It does not change the exit code.
- `audit --configs` and `audit --from-prs` select configs as `judge` does.
- `audit --json` prints the report as JSON: the ocr-bench version, the screen thresholds, and each flagged output with its row, checks and lengths. The exit codes are unchanged. An audit that cannot complete (a Hub, network or dataset-load error) prints `{"error": ...}` and exits with 2.

### Other

- New dependency: `rapidfuzz`, for the peer-agreement score.
- The README example boards are re-judged with 0.0.5: the default judge, page-level intervals and `--max-ocr-text-len 8000`. dots.ocr's Britannica row comes from a working re-run.

## [0.0.5] - 2026-11-03

### Upgrading from 0.0.4

- `uv pip install -U ocr-bench`. This needs `huggingface-hub>=1.0`.
- **Results repos from 0.0.4 cannot be resumed.** Their comparisons carry no resume provenance (#57), and the new default judge (#68) and text normalisation (#48) change it anyway. Run `ocr-bench judge <dataset> --full-rejudge`, which costs a full judge run again, or write to a new results repo with `--save-results`. `--full-rejudge` is a `judge` option; `bench` has none.
- **New default judge: `novita:Qwen/Qwen3.8-27B`** (#68). It's an estimated 1.6× the cost per comparison at list prices. It was chosen for consistency, with lower order bias and correct ties on formatting-only differences. This is not a claim of better accuracy. Boards judged with the old and new defaults are not comparable. A provenance-stamped board judged with the old default can resume with `--model novita:Qwen/Qwen3.5-35B-A3B` (`--judge-model` with `bench`) if all other settings match; the error names the earlier judge.
- **Private or gated sources stay private** (#67). New output and results repos are created private. `run`, `judge` and `bench` stop before writing to an existing public repo unless you pass `--public`, and `--private` requires private repos for any source. Other new repos keep the account or organisation default. `publish` creates a private viewer Space for private results, which needs an `HF_TOKEN` secret with read access to them.

### Behaviour changes

- **`run` applies each recipe's `[tool.hf-jobs]` header** (Docker image, Python, env), as `hf jobs uv run` does (#69). Many uv-scripts OCR recipes moved vLLM into that header in September, so `run` had been starting them without vLLM. Of the default models:
  - glm-ocr and dots-ocr are smoke-tested with the current recipes, which include the uv-scripts#167 fixes;
  - deepseek-ocr still uses the v0.29.0 image, which has a known import error;
  - lighton-ocr-2 is likely affected the same way (unverified);
  - firered-ocr is marked legacy upstream and untested here.
- **Resumes fail closed** when the source, configs, judge, prompt or preprocessing changed (#57).
- **Invalid judge verdicts fail** instead of being counted (#61).
- **Error-placeholder outputs** such as `[OCR ERROR]` are excluded from judging. An all-placeholder run is marked `FAILED` with no rank (#49).
- **HTML is normalised before the per-output text cap** (#48). Both caps are configurable with `--max-ocr-text-len` and `--judge-image-dim`, and `--judge-text-mode raw` skips normalisation.
- **Confidence intervals resample whole pages** (#62). A model's rank counts as statistically resolved only once it rests on at least 10 distinct pages.
- **Pairs where both outputs are shorter than `--min-chars`** (default 20; `0` disables) are skipped. Identical outputs auto-tie without a judge call (#42).
- **The viewer reports exact human agreement** and no longer claims judge reliability (#63).

### New

- `ocr-bench bench`: run, judge and view in one command (#42).
- `ocr-bench audit`: a read-only check of OCR outputs before judging. It fails on configs that can't be judged (#49, #64).
- `--criteria` judge prompt profiles and `--criteria-file` custom prompts, with the prompt hash recorded (#47).
- `--max-comparisons` budget cap and checkpoint publishing (#41).
- `judge --from-prs --configs a b` judges only the listed configs, each from its newest open PR or from main. Results metadata records which revision each config came from, and the viewer loads page images from those configs. When several open PRs carry the same config, the newest is used and the others are named (#71).
- Opt-in `--adaptive-strategy targeted` and `--size-tie-ratio` (#53, #54).
- New models: tesseract, PP-OCRv6 and three VLMs (#34); Falcon OCR and OvisOCR2 (#52).
- `ocr_bench.__version__` comes from the package metadata (#70).

### Fixes

- Source splits are honoured throughout (#56).
- Inference metadata and OCR columns stay in sync (#55).
- Row alignment across configs is checked by key, or by image bytes when keys can't decide. It stays explicitly unverified when neither can decide (#49, #65).
- Provider concurrency is honoured. Judge URLs on HF Jobs authenticate with the HF token, and the token is forwarded only to HTTPS HF Jobs and Inference Endpoints hosts (#61).
- Stale viewer Spaces are fixed, and dataset cross-links added (#40).
- README example boards are corrected (#66).

### Other

- Merging a version-bump PR now releases: the workflow tests, publishes to PyPI, tags the commit and creates the GitHub release from this file (#70).
- A reproducible Kraken olmOCR-bench experiment and its results, under `experiments/` (#59).

## [0.0.4] and earlier

No changelog entries. The releases are tagged `v0.0.1` to `v0.0.4`.
