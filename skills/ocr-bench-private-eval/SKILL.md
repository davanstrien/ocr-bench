---
name: ocr-bench-private-eval
description: Compare OCR outputs on a user's private pages in a Hugging Face Bucket or local workspace. Use for ground-truth scoring, authored rules, budgeted image judging and optional scores-only sharing.
---

# Private OCR evaluation with ocr-bench

Use the unreleased v0.1 workspace CLI. Read the [private evaluation guide](../../docs/private-eval.md) for input examples and [AGENTS.md](../../AGENTS.md) for the contracts and local checks.

```text
init → add-output → audit → score | rules | judge → share
```

## Stop for approval

- **Storage and recipients:** confirm which pages and outputs may leave the machine and where they may go. A private Bucket still uploads data. The default judge routes images and OCR text through an external HF Inference Provider. Offer local scoring instead if that is unacceptable.
- **Each paid action:** obtain a budget for external OCR production and separately for every judge invocation, including retries after an interruption. Never automatically execute `next_steps`, `run_command`, `resume_command` or an error remediation command.
- **Sharing:** show the exact preview files, labels, destination and intended visibility. Obtain approval before any push, public write or replacement. Never change workspace visibility. Do not expose tokens, endpoints, private paths, text or judge reasons in reports.

## Procedure

1. **Discover the interface.** Use `ocr-bench --help`, `ocr-bench doctor --json` and `ocr-bench schema all --json`. Verify the workspace commands are available. In agent harnesses (`AI_AGENT`, `CLAUDECODE`, `CODEX_SANDBOX`, `PI_SESSION_ID`, etc.), `ocr-bench` automatically emits the single stdout JSON envelope (`--format human|agent|json|quiet` or `--json` overrides explicitly). Record exit status and parse the single stdout object; treat stderr and the full response as private.
2. **Prepare pages.** Choose `W=./work` or an approved `hf://buckets/namespace/private-bucket/prefix`. For a Bucket, configure `HF_TOKEN` securely. Use stable `page_id` values and one split per `document_id`. Confirm optional slice labels are safe to share. Use `ocr-bench init "$W" --metadata pages.csv --images-dir images --json`, adding `--gt gt.csv`, `--rules rules.jsonl` and `--slice-columns language` as applicable. Do not overwrite an existing snapshot.
3. **Import outputs.** OCR is external: `saturate`, `uv-scripts` or another producer supplies page-keyed results. Use `ocr-bench add-output "$W" --run-id alpha-v1 --model-name Alpha --input alpha.jsonl --json` once per candidate. CSV, Parquet and directories of Parquet shards also work. Prefer `page_id`, `raw_text`, `status`; inspect inferred statuses and preserve model and recipe revisions. Changed output needs a new ID.
4. **Audit.** Use `ocr-bench inspect "$W" --json` and `ocr-bench audit "$W" --split dev --screen --json`, replacing `dev` with an actual split throughout. Report coverage, errors, truncations and loops (`screen` findings include `page_id` directly). Audit needs two candidates at 90% coverage; peer screening needs three candidates. Resolve missing IDs, mislabeled blanks or failed imports before spending money.
5. **Select independent lanes.** Use `ocr-bench score "$W" --split dev --json` for `gt` when references exist (`inspect` reports `gt_counts_by_split`). Use `ocr-bench rules "$W" --split dev --json` for hygiene and stored requirements. These do not call a VLM. For `judge`, follow the preflight below.
6. **Report per lane.** Give document and page counts, coverage, failures, intervals and important slices. Lower CER is better, higher rule pass rates and judge ratings are better. Do not blend scales or infer throughput. Flag separated models, missing ratings, overlapping intervals, order bias and incomplete votes. Avoid comparisons across different judges or settings.
7. **Preview only if requested.** For example, `ocr-bench share "$W" team/board --alias books --split dev --lanes gt rules --dry-run --output-dir ./preview --json`. Choose a fresh or empty `--output-dir` (or an existing preview for the same board). Include `judge` only for a completed epoch (`--allow-incomplete-judge` is required to override); specify `--epoch-id` and `--judge-slug`. GT and rules use all imported candidates and stored layers, not an earlier `--runs` filter or `--rules-file` override. Review the card, JSONL tables, `board.json` and `data.plan_sha256`. The salted commitment hides the raw manifest fingerprint; it does not anonymize labels, model IDs, settings, categories or small groups.
8. **Publish only with approval.** Remove both `--dry-run` and `--output-dir`, and pass `--confirm-plan <plan_sha256>` from the reviewed preview (`plan_sha256` binds the board files plus `--public` and `--replace`, so re-preview with those flags if changing visibility or alias). New Hub dataset boards default to private. `--public` creates a public board or permits updating one already public; it does not change existing visibility. `--replace` permits an alias change, not a foreign repository. Stop on privacy, identity or concurrent-write errors.

## Judge preflight and resume

```bash
ocr-bench judge "$W" --split dev --epoch-id pilot --judge-slug panel \
  --max-comparisons 20 --dry-run --json
```

Read `data.privacy_disclosure`, `eligible_runs`, `ineligible_runs`, `calls_this_invocation`, `remaining_scheduled_calls` and `would_hit_budget`. Confirm the endpoint and quote expected cost using the actual provider's rates. The default `Qwen/Qwen3.8-27B` uses HF Inference Providers. `--model` overrides `OCR_BENCH_JUDGE`; repeat for a jury. Both orders are scheduled by default: at most `pages × candidate pairs × 2 × judges` slots. Retries can add requests. Choose criteria and caps before creating an epoch.

Only after approval, run the reviewed command without `--dry-run` (live runs require explicit `--max-comparisons N` or `--unlimited`, and verify coverage eligibility and shard writability before calling any judge). A new `--max-comparisons` cap applies to **that invocation**, not the entire epoch. Resume from immutable vote shards with the same pinned settings and candidates. Changed inputs or settings require a fresh epoch and cost approval.

## Optional: self-hosted judge on HF Jobs (`Qwen4-35B-A3B-FP8`)

When third-party HF Inference Providers are unacceptable or higher order-consistency is needed on dense historical pages, serve a pinned open VLM ephemerally on HF Jobs (requires separate GPU cost approval first):

1. Check live GPU availability and pricing (`hf jobs hardware`), then start a single pinned vLLM server on `rtx-pro-6000` with `--expose 8000`, an explicit `--timeout`, and `vllm/vllm-openai:qwen4` serving `Qwen/Qwen4-35B-A3B-FP8`.
2. Wait until `https://<job-id>--8000.hf.jobs/v1/models` returns HTTP 200 (never sleep-poll in a loop; inspect logs/status cleanly), or verify with `ocr-bench doctor --judge-url https://<job-id>--8000.hf.jobs/v1 --json`.
3. Point `ocr-bench judge` at the Job with `--model "https://<job-id>--8000.hf.jobs/v1/:Qwen/Qwen4-35B-A3B-FP8" --reasoning-effort low --concurrency 32` (preview with `--dry-run` first, then run with an approved `--max-comparisons` cap).
4. **Always cancel the server Job immediately after judging finishes or fails** (`hf jobs cancel <job-id>`) and confirm `hf jobs inspect <job-id>` is terminal so GPU billing stops.

## Handle exit codes

- **0:** successful operation. Inspect `data`, `warnings` and `next_steps`; a preview is not a completed evaluation or publication.
- **1:** validation, privacy or coverage refusal. Read `error.details`, `error.hint` and `error.remediation_command`. Do not bypass a gate silently.
- **2:** usage or runtime error. Check command help, dependencies, permissions and authentication. Only probe an approved endpoint with `doctor --judge-url`.
- **3:** partial judge result (`ok: false`, `status: partial`). Report completed votes, failed calls and remaining slots. Stop for fresh approval before resuming.
