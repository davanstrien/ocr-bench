# Working on ocr-bench

ocr-bench evaluates OCR **outputs** on a user's collection. The v0.1 interface is under development. Keep release metadata separate from feature work; see [RELEASING.md](RELEASING.md). Start with the [README](README.md), [private evaluation guide](docs/private-eval.md) and [agent skill](skills/ocr-bench-private-eval/SKILL.md).

## Architecture and ownership

```text
init → add-output → audit → score | rules | judge → share
```

The private source of truth is a Hugging Face Bucket (`hf://buckets/namespace/bucket[/prefix]`) or local directory. `saturate`, `uv-scripts` and other external producers own OCR inference and export page-keyed rows. Do not infer alignment from row order. A separate Hub dataset is only a destination for a verified scores-only board.

| Module in `src/ocr_bench/`   | Responsibility                                                                                                                                      |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cli.py`                     | Ten-command argparse interface, workspace dispatch, gates and actionable follow-ups                                                                 |
| `agent_io.py`                | `SCHEMAS`, error types, redaction, JSON and human output, explicit environment checks                                                               |
| `workspace.py`               | Local and private Bucket stores, input adapters, snapshot validation, immutable output manifests, epoch pins, vote canonicalization and shard union |
| `screen.py`                  | Loop, outlier, blank-page and peer-agreement diagnostics                                                                                            |
| `score.py`                   | Shared page selection and coverage, audit, ground-truth metrics and document bootstrap                                                              |
| `rules.py`, `_rule_regex.py` | Built-in hygiene, private authored checks, normalization and restricted regex handling                                                              |
| `judge.py`                   | Prompt profiles, `PREPROCESSING_VERSION`, normalization, image encoding and structured verdict parsing                                              |
| `backends.py`                | Provider and OpenAI-compatible adapters, `hash_judge_specs`, retries, structured output and credential handling                                     |
| `workspace_judge.py`         | Dry-run schedule, immutable epoch compatibility, budgeted execution, checkpoints and vote summaries                                                 |
| `elo.py`                     | Failure policy, order-balanced pair weighting, separation, Bradley–Terry ratings, bootstrap and order diagnostics                                   |
| `workspace_share.py`         | Workspace-only board projection, privacy checks and sealing, local preview, guarded atomic Hub commit                                               |

### Preserve these boundaries

- `workspace.json` records the snapshot, private salt and salted commitment. `pages/metadata.parquet` identifies pages and documents. Keep documents disjoint by default. Treat images, `gt/`, `rules/`, `outputs/` and `judgments/` as private. Bucket visibility must be private; serialize writers to a given key because Bucket writes lack conditional create.
- Each `outputs/<id>/manifest.json` pins output content. Changed output requires a new ID. Each `judgments/<epoch>/<slug>/epoch.json` pins selected outputs, judge specs and verdict-affecting settings. Bump `PREPROCESSING_VERSION` for incompatible judge preprocessing. Append immutable Parquet shards below `runs/`; reject conflicting verdicts for the same canonical page, pair, order and judge.
- Keep `gt` (`score`), `rules` and `judge` independent. Resample documents, not individual pages. Coverage counts `ok` and `empty` on the applicable sample. Confirmed failures fail all applicable rules and normally lose to valid outputs. Double failures carry zero judge weight. Average jury votes within observed orders, then orders within pairs. Report separated candidates separately.
- `judge --dry-run` must not fetch images, call a VLM or write votes. Live `judge` runs enforce coverage eligibility and checkpoint writability before creating an epoch or spending calls, and require explicit `--max-comparisons N` or `--unlimited`. Real calls disclose images and OCR text. Require approval for the recipient and each invocation's budget, including a resume. `--max-comparisons` is a per-invocation slot cap, not a limit on HTTP retries.
- Keep board fields allowlisted and verify the exact serialized bytes before writing. Expose only the salted page-manifest commitment, never the private salt or snapshot ID. Review all labels and settings manually. `share --dry-run` writes locally only into an empty directory or a verified preview of the same board. Publishing requires `--confirm-plan <plan_sha256>` from the reviewed preview (refusing material drift), blocks incomplete native judge epochs unless `--allow-incomplete-judge` is explicit, and requires approval for any push, replacement or public write. Preserve destination identity, foreign-file and visibility guards, and the checked `parent_commit`.

## Agent contract

`ocr-bench` v0.1 is **CLI-first** (internal Python modules are not a frozen library API). `ocr-bench --help` lists the workflow; every command has a parseable example. `schema [pages|gt|outputs|rules|votes|board|all]` returns contracts and examples. `inspect` reads workspace metadata (including `gt_counts_by_split`), not images or OCR payloads. `doctor [workspace]` checks dependencies and optional workspace health. It probes an endpoint only with `--judge-url`.

`--format human|agent|json|quiet` and `--json` work before or after a command. Agent harnesses (`AI_AGENT`, `CLAUDECODE`, `CODEX_SANDBOX`, `PI_SESSION_ID`, etc.) auto-select the single JSON envelope on stdout (including usage errors) without needing `--json`; humans get plain untruncated tables without `rich`. Flush stdout before stderr warnings and hints. Preserve `ok`, `status`, `command` and `workspace`. Successful and partial responses carry `data`, `warnings` and `next_steps`; errors carry `error.type`, `message`, `hint`, `remediation_command` and `details`. Do not auto-execute suggestions or expose private data in logs.

| Exit | Meaning                                                                    |
| ---- | -------------------------------------------------------------------------- |
| 0    | Success, including a successful preview                                    |
| 1    | Validation, coverage gate or privacy refusal                               |
| 2    | Usage or runtime error                                                     |
| 3    | Partial judge result: budget reached or unresolved failures; `ok` is false |

## Development and CI

Use Python 3.11+ (CI uses 3.13) and uv. After dependency setup, keep tests offline with fake Hub APIs and judge backends. Execute the whole suite; do not deselect tests.

```bash
uv sync --locked --dev
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uvx --no-config rumdl@0.3.2 check .
uv run ty check src/
HF_HUB_OFFLINE=1 PYTHONPATH=src uv run pytest tests/ -x -q
```

Format with `uv run ruff format src/ tests/` and `uvx --no-config rumdl@0.3.2 fmt .`. Only relock for an intentional dependency or release change, using `uv lock --no-config`. CI requires `https://pypi.org/simple` as the sole registry and no `exclude-newer` setting. Keep release notes under `[Unreleased]` until a release is selected.

## Lean 4 and Python parity

[formal/lean](formal/lean/) pins the toolchain and contains `OcrBench/Workspace.lean`, `Scoring.lean` and `Privacy.lean`. Use the pinned toolchain with Lake:

```bash
cd formal/lean
lake build
lake env lean OcrBench/CheckAxioms.lean
```

Do not commit `.lake/`. Inspect the axiom report for unexpected assumptions. The proofs concern a model, not the Python implementation, network behavior or cryptographic strength. For example, the privacy theorem assumes the chosen secrets were scanned, and the metadata theorem assumes equal commitments. [tests/test_formal_invariants.py](tests/test_formal_invariants.py) exercises the corresponding Python boundaries with Hypothesis. When changing an invariant, check the named theorem, its assumptions and its parity tests together.
