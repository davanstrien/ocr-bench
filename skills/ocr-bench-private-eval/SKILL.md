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

1. **Discover the interface.** Use `ocr-bench --help`, `ocr-bench doctor --json` and `ocr-bench schema all --json`. Verify the workspace commands are available. Prefer `--json` on all operations. Record exit status and parse the single stdout object; treat stderr and the full response as private.
2. **Prepare pages.** Choose `W=./work` or an approved `hf://buckets/namespace/private-bucket/prefix`. For a Bucket, configure `HF_TOKEN` securely. Use stable `page_id` values and one split per `document_id`. Confirm optional slice labels are safe to share. Use `ocr-bench init "$W" --metadata pages.csv --images-dir images --json`, adding `--gt gt.csv`, `--rules rules.jsonl` and `--slice-columns language` as applicable. Do not overwrite an existing snapshot.
3. **Import outputs.** OCR is external: `saturate`, `uv-scripts` or another producer supplies page-keyed results. Use `ocr-bench add-output "$W" --run-id alpha-v1 --model-name Alpha --input alpha.jsonl --json` once per candidate. CSV, Parquet and directories of Parquet shards also work. Prefer `page_id`, `raw_text`, `status`; inspect inferred statuses and preserve model and recipe revisions. Changed output needs a new ID.
4. **Audit.** Use `ocr-bench inspect "$W" --json` and `ocr-bench audit "$W" --split dev --screen --json`, replacing `dev` with an actual split throughout. Report coverage, errors, truncations and loops. Audit needs two candidates at 90% coverage; peer screening needs three candidates. Resolve missing IDs, mislabeled blanks or failed imports before spending money.
5. **Select independent lanes.** Use `ocr-bench score "$W" --split dev --json` for `gt` when references exist. Use `ocr-bench rules "$W" --split dev --json` for hygiene and stored requirements. These do not call a VLM. For `judge`, follow the preflight below.
6. **Report per lane.** Give document and page counts, coverage, failures, intervals and important slices. Lower CER is better, higher rule pass rates and judge ratings are better. Do not blend scales or infer throughput. Flag separated models, missing ratings, overlapping intervals, order bias and incomplete votes. Avoid comparisons across different judges or settings.
7. **Preview only if requested.** For example, `ocr-bench share "$W" team/board --alias books --split dev --lanes gt rules --dry-run --output-dir ./preview --json`. Include `judge` only for the intended completed epoch; specify `--epoch-id` and `--judge-slug`. GT and rules use all imported candidates and stored layers, not an earlier `--runs` filter or `--rules-file` override. Review the card, JSONL tables and `board.json`. The salted commitment hides the raw manifest fingerprint; it does not anonymize labels, model IDs, settings, categories or small groups.
8. **Publish only with approval.** Remove both `--dry-run` and `--output-dir`. New Hub dataset boards default to private. `--public` creates a public board or permits updating one already public; it does not change existing visibility. `--replace` permits an alias change, not a foreign repository. Stop on privacy, identity or concurrent-write errors.

## Judge preflight and resume

```bash
ocr-bench judge "$W" --split dev --epoch-id pilot --judge-slug panel \
  --max-comparisons 20 --dry-run --json
```

Read `data.privacy_disclosure`, `calls_this_invocation`, `remaining_scheduled_calls` and `would_hit_budget`. Confirm the endpoint and quote expected cost using the actual provider's rates. The default `Qwen/Qwen3.8-27B` uses HF Inference Providers. `--model` overrides `OCR_BENCH_JUDGE`; repeat for a jury. Both orders are scheduled by default: at most `pages × candidate pairs × 2 × judges` slots. Retries can add requests. Choose criteria and caps before creating an epoch.

Only after approval, use the reviewed command without `--dry-run`. A new `--max-comparisons` cap applies to **that invocation**, not the entire epoch. Resume from immutable vote shards with the same pinned settings and candidates. Changed inputs or settings require a fresh epoch and cost approval.

## Handle exit codes

- **0:** successful operation. Inspect `data`, `warnings` and `next_steps`; a preview is not a completed evaluation or publication.
- **1:** validation, privacy or coverage refusal. Read `error.details`, `error.hint` and `error.remediation_command`. Do not bypass a gate silently.
- **2:** usage or runtime error. Check command help, dependencies, permissions and authentication. Only probe an approved endpoint with `doctor --judge-url`.
- **3:** partial judge result (`ok: false`, `status: partial`). Report completed votes, failed calls and remaining slots. Stop for fresh approval before resuming.
