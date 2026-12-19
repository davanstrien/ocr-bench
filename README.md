# ocr-bench

**Which OCR model works best on your documents?** Compare transcriptions on the same pages, see where each model fails, and share scores without publishing the collection.

The v0.1 workflow uses a **private Hugging Face Bucket** or a local directory. Bring outputs from `saturate`, [uv-scripts/ocr](https://huggingface.co/datasets/uv-scripts/ocr) or your own pipeline. OCR inference happens outside ocr-bench. The evaluator aligns outputs by page ID, not row order.

```text
init → add-output → audit → score | rules | judge → share
```

Choose any combination of three independent evaluations. There is no blended score.

| Command | Board lane | Question                                                              | Requires                                                  |
| ------- | ---------- | --------------------------------------------------------------------- | --------------------------------------------------------- |
| `score` | `gt`       | How many characters or words differ from a reference?                 | Ground truth for at least one page in the split           |
| `rules` | `rules`    | Does output meet hygiene checks and collection-specific requirements? | OCR outputs; authored rules optional                      |
| `judge` | `judge`    | Which of two transcriptions better matches the image?                 | Two or more outputs; images and a VLM for scheduled calls |

## Try it locally

This is the **unreleased v0.1 interface**, not the published 0.0.10 CLI. From a source checkout, use Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
. .venv/bin/activate
ocr-bench doctor --json
ocr-bench schema outputs --json
```

This small example creates a synthetic page and two candidate transcriptions. After installation it needs neither a token nor a network connection. Start in an empty directory with the environment activated.

```bash
python - <<'PY'
from PIL import Image, ImageDraw
page = Image.new("RGB", (360, 60), "white")
ImageDraw.Draw(page).text((10, 15), "The library opened in 1892.", fill="black")
page.save("page.png")
PY
printf 'page_id,document_id,split,image_relpath\np1,d1,dev,page.png\n' > pages.csv
printf 'page_id,gt_text,gt_scope,gt_version\np1,The library opened in 1892.,all-text,v1\n' > gt.csv
printf 'page_id,raw_text,status\np1,The library opened in 1892.,ok\n' > a.csv
printf 'page_id,raw_text,status\np1,The library opened in 1897.,ok\n' > b.csv

W=./work
ocr-bench init "$W" --metadata pages.csv --images-dir . --gt gt.csv
ocr-bench add-output "$W" --run-id a --model-name Alpha --input a.csv
ocr-bench add-output "$W" --run-id b --model-name Beta --input b.csv
ocr-bench inspect "$W"
ocr-bench audit "$W"
ocr-bench score "$W"
ocr-bench rules "$W"
ocr-bench judge "$W" --dry-run --max-comparisons 2 --json
ocr-bench share "$W" me/demo-board --alias library --lanes gt rules --dry-run
```

Alpha matches the reference. Beta changes one digit. Both can pass the built-in hygiene checks: those checks cannot establish transcription accuracy. The judge preview estimates calls without sending images. The board preview writes local files to `./ocr-bench-share-library/`.

## Evaluate your collection

For remote storage, set `HF_TOKEN` securely and use `W=hf://buckets/your-namespace/private-ocr/collection-v1` **before** `init`. A missing Bucket is created private; non-private Buckets are refused. Input paths such as `--metadata` and `--input` refer to local files, even for a remote workspace.

- Prepare a page manifest with `page_id`, `document_id`, `split` and `image_relpath`. With `--images-dir`, ocr-bench copies images and computes or verifies their hashes and dimensions. By default, one document cannot span multiple splits. Use `--slice-columns` at initialization for breakdowns by language, period or collection.
- Import each producer's CSV, JSONL, Parquet file or directory of Parquet shards under a distinct `--run-id`. Use `--page-id-col`, `--text-col` and `--status-col` for custom columns. An identical import can be retried; changed output needs a new ID.
- Specify `--split` if there is more than one. `audit` reports coverage, failures, loops and truncation without reading images. With three or more candidates, `--screen` also checks peer agreement and outliers. Reports include low-coverage outputs; the default ranking threshold is 90%.
- Compare metrics per split and slice. Confidence intervals resample documents rather than treating pages of a book as independent. A single synthetic page is a wiring check, not evidence of model quality.

### Judge disclosure and cost

A real `judge` invocation sends **page images and OCR text** to the selected backend. The default is `Qwen/Qwen3.8-27B` routed through HF Inference Providers. Use `--model` or `OCR_BENCH_JUDGE` to choose a suitable provider or OpenAI-compatible endpoint. Repeat `--model` for a jury. Review the `--dry-run --json` disclosure and budget before approving calls.

By default, non-identical eligible pairs are shown in both orders. Live `judge` runs require an explicit budget (`--max-comparisons N` per invocation, or `--unlimited`; retries may add requests). Votes are checkpointed in immutable shards after probing shard writability. Resume only with the original inputs and settings, or choose a fresh `--epoch-id`. Exit 3 indicates incomplete work, not permission to spend more.

### Share scores, not pages

`share` builds separate overall and slice tables for the requested `--lanes gt rules judge`. A judge board reads stored votes from a complete epoch by default (pass `--allow-incomplete-judge` only for intentionally partial epochs); select the intended epoch with `--epoch-id` and `--judge-slug`. The board carries a salted commitment to the page manifest, not its unsalted snapshot ID or salt. Review the generated files: model names and IDs, split, slice labels, rule categories and some settings are public fields. Automated checks cannot decide whether those labels are sensitive.

Preview first with `--dry-run`, which writes only into a fresh directory or an existing preview for the same board and prints `plan_sha256`. Publishing requires `--confirm-plan <plan_sha256>` matching the reviewed preview; any workspace drift fails closed until you preview again. New boards are private unless `--public` is explicit. Existing visibility is preserved, and updating an existing public board also requires `--public`.

## Automate and contribute

`ocr-bench` v0.1 is **CLI-first**: the stable contract is the CLI, exit codes, JSON envelope and schemas (internal Python modules are not a frozen library API).

Use `ocr-bench --help` or `ocr-bench <command> --help` for examples. Output switches automatically between plain full-width tables for humans and the single JSON envelope when an agent environment (`AI_AGENT`, `CLAUDECODE`, `CODEX_SANDBOX`, `PI_SESSION_ID`, etc.) is detected; override anytime with `--format human|agent|json|quiet` or `--json`. Data goes to stdout, warnings and hints go to stderr. Exit codes: **0** success, **1** validation or gate refusal, **2** usage or runtime error, **3** partial judge result.

- [Private evaluation guide](docs/private-eval.md): input contracts, costs, interpretation and publishing.
- [Agent skill](skills/ocr-bench-private-eval/SKILL.md): approval points for a private evaluation.
- [AGENTS.md](AGENTS.md): module map, offline tests and [Lean proofs](formal/lean/).
- [Changelog](CHANGELOG.md): unreleased changes and historical releases.
