"""Salted projection, privacy non-interference, independent lanes and guarded Hub commits."""

import json
import string
import unicodedata
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import RepositoryNotFoundError
from hypothesis import given, settings
from hypothesis import strategies as st

from ocr_bench.agent_io import SCHEMAS, PrivacyError, WorkspaceError
from ocr_bench.judge import display_swapped
from ocr_bench.workspace import Workspace, open_store
from ocr_bench.workspace_share import (
    plan_workspace_share,
    push_workspace_share,
    verify_workspace_share_privacy,
    write_share_dry_run,
)
from tests.test_score import add, invoke, make_workspace
from tests.test_workspace import EPOCH, GT, OUTPUT, PAGE, RULE, VOTE, table

REPO = "me/board"
ALIAS = "gov-scans-v1"
OCR = 'Extra OCR text copied from "scans" with\nembedded characters in the page.'
REFERENCE = "A reference string that should never appear on the public scoreboard."
REASON = "The first candidate reproduced the page number from the manuscript incorrectly."
PAGE_ID = "SECRET-page-426"
DOC_ID = "SECRET-book-345"
PATTERN = "rUle1234"


def _hybrid(root, *, ocr=OCR, reason=REASON, pattern=PATTERN, model="First model"):
    page = dict(PAGE, page_id=PAGE_ID, document_id=DOC_ID, genre="newspaper")
    rules = [
        dict(
            RULE,
            rule_id="private-rule-id",
            page_id=PAGE_ID,
            category="content",
            params_json=json.dumps({"pattern": pattern}),
        ),
        dict(
            RULE,
            rule_id="r2",
            rule_type="order",
            page_id="*",
            category="layout",
            params_json=json.dumps({"before": "before123", "after": "after456"}),
        ),
        dict(RULE, rule_id="r3", page_id="*", params_json=json.dumps({"pattern": "the"})),
    ]
    ws = Workspace.create(
        open_store(root),
        table(page),
        gt=table(dict(GT, page_id=PAGE_ID, gt_text=REFERENCE)),
        rules=table(*rules),
        slice_columns=["genre"],
    )
    for run, name in [("a", model), ("b", "Second model")]:
        ws.add_output(
            run, table(dict(OUTPUT, page_id=PAGE_ID, raw_text=ocr + run)), model_name=name
        )
    ws.write_epoch("e1", "judge", EPOCH | {"origin": "imported"})
    ws.write_vote_shard(
        "e1", "judge", "first", [dict(VOTE, page_id=PAGE_ID, reason=reason, winner="tie")]
    )
    return ws


def _plan(ws, **kwargs):
    return plan_workspace_share(ws, **dict(board_repo=REPO, alias=ALIAS, n_bootstrap=0) | kwargs)


def _rows(plan, name):
    return [json.loads(line) for line in plan.files[name].splitlines()]


@pytest.mark.parametrize("lanes", [["gt"], ["rules"], ["judge"], ["gt", "rules", "judge"]])
def test_exact_schema_lane_separation_and_commitment(tmp_path, lanes, monkeypatch):
    ws = _hybrid(tmp_path)
    monkeypatch.setattr(ws, "read_page_image_bytes", lambda p: pytest.fail(p))
    plan = _plan(ws, lanes=lanes)
    board = json.loads(plan.files["board.json"])
    assert board["schema_version"] == 2 and board["lanes"] == lanes
    assert board["commitment"] == ws.salted_commitment != ws.snapshot_id
    assert board["commitment_scheme"] == "sha256-salted-v1"
    assert board.keys() == SCHEMAS["board"]["board.json"]["fields"].keys()
    expected = {"board.json", "README.md"}
    for lane in ("gt", "rules", "judge"):
        assert (board[lane + "_settings"] is not None) == (lane in lanes)
        if lane not in lanes:
            continue
        prefix = "elo" if lane == "judge" else lane
        assert (
            f'load_dataset("{REPO}", "{prefix}_overall", split="train")'
            in plan.files["README.md"].decode()
        )
        for scope in ("overall", "slices"):
            name = f"{prefix}_{scope}.jsonl"
            expected.add(name)
            rows = _rows(plan, name)
            assert len(rows) == 2
            for row in rows:
                assert row.keys() == SCHEMAS["board"][name]["fields"].keys()
                assert ("rating" in row) == (lane == "judge")
                assert ("cer_all" in row) == (lane == "gt")
                assert ("pass_rate" in row) == (lane == "rules")
                if lane == "rules":
                    assert set(row["pass_rate_by_category"]) == {"hygiene", "content", "layout"}
    assert set(plan.files) == expected
    all_files = b"".join(plan.files.values()).decode()
    for secret in (
        "source_fingerprint",
        "snapshot_id",
        "commitment_salt",
        "seed",
        ws.snapshot_id,
        ws._config["commitment_salt"],
        str(tmp_path),
        PAGE_ID,
        DOC_ID,
        OCR,
        REFERENCE,
        REASON,
        PATTERN,
        "private-rule-id",
        "before123",
        "after456",
    ):
        assert secret not in all_files
    card = plan.files["README.md"].decode()
    assert f'load_dataset("{REPO}"' in card and f"hf://datasets/{REPO}/" in card
    assert "Second model" in card and "Minimum coverage" in card
    verify_workspace_share_privacy(plan)


def test_lane_selection_defaults_ambiguity_and_no_lanes(tmp_path):
    ws = _hybrid(tmp_path / "hybrid")
    assert _plan(ws).board["lanes"] == ["gt", "rules"]
    assert _plan(ws, judge_slug="judge").board["lanes"] == ["gt", "rules", "judge"]
    ws.write_epoch("e2", "judge", EPOCH | {"epoch_id": "e2"})
    with pytest.raises(WorkspaceError, match="available.*e1.*e2"):
        _plan(ws, lanes=["judge"])
    ws = make_workspace(tmp_path / "empty", [None])
    add(ws, OCR)
    with pytest.raises(WorkspaceError, match="No lanes"):
        _plan(ws, include_hygiene=False)
    assert _plan(ws).board["lanes"] == ["rules"]
    ws = make_workspace(tmp_path / "splits", ["one", "two"], splits=["dev", "private"])
    add(ws, OCR, OCR)
    with pytest.raises(WorkspaceError, match="--split"):
        _plan(ws)
    assert _plan(ws, split="dev", include_hygiene=False).board["lanes"] == ["gt"]


def test_separated_10_to_0_slice_keeps_ranked_peers_and_failed_runs(tmp_path):
    ws = make_workspace(tmp_path, [None] * 10, slices=["book"] * 10)
    for run in "abcd":
        add(ws, *([OCR + run] * 10 if run != "d" else ["[OCR FAILED]"] * 10), run=run)
    add(ws, *([OCR] * 8), run="e")
    add(ws, *([OCR] * 10), run="f")
    ws.write_epoch("e1", "judge", EPOCH | {"origin": "imported"})
    rows = []
    for i in range(10):
        rows.extend(
            [
                dict(VOTE, page_id=str(i), winner="A"),
                dict(VOTE, page_id=str(i), output_run_a="b", output_run_b="c", winner="tie"),
                dict(VOTE, page_id=str(i), output_run_a="c", output_run_b="f", winner="A"),
            ]
        )
    ws.write_vote_shard("e1", "judge", "s1", rows)
    plan = _plan(ws, lanes=["judge"], n_bootstrap=2)
    top, b, c, failed, weak, bottom = _rows(plan, "elo_slices.jsonl")
    assert top["wins"] == 10 and top["losses"] == 0 and top["status"] == "separated_top"
    assert top["rating"] is None
    assert b["status"] == c["status"] == "ranked" and b["rating"] == c["rating"] == 1500
    assert failed["status"] == "failed" and failed["rating"] is None
    assert weak["status"] == "below_min_coverage" and weak["coverage"] == 0.8
    assert bottom["status"] == "separated_bottom" and bottom["losses"] == 10
    assert b"10 / 0 / 0" in plan.files["README.md"]


@pytest.mark.parametrize(
    "value",
    [
        "salt",
        "snapshot",
        "location",
        PAGE_ID,
        DOC_ID.upper(),
        "prefix-R2-suffix",
        PATTERN.upper(),
        "before123",
        "after456",
        OCR[11:43],
        REFERENCE[5:37],
        REASON[7:39],
    ],
)
def test_secret_scan_blocks_allowlisted_fields_even_in_other_lanes(tmp_path, value):
    ws = _hybrid(tmp_path)
    secret = {
        "salt": ws._config["commitment_salt"],
        "snapshot": ws.snapshot_id,
        "location": str(tmp_path),
    }.get(value, value)
    ws.add_output("leak", table(dict(OUTPUT, page_id=PAGE_ID)), model_name=secret)
    with pytest.raises(PrivacyError) as exc:
        write_share_dry_run(_plan(ws, lanes=["rules"]), tmp_path / "board")
    assert exc.value.exit_code == 1 and not (tmp_path / "board").exists()
    assert secret not in str(exc.value)


@pytest.mark.parametrize(
    "corruption", ["key", "nan", "duplicate", "file", "readme", "category", "model", "repo"]
)
def test_reverify_serialized_bytes_before_any_io(tmp_path, corruption):
    plan = _plan(_hybrid(tmp_path), epoch_id="e1")
    files = plan.files
    if corruption == "file":
        files["secret.txt"] = b"not allowed"
    elif corruption == "readme":
        files["README.md"] += b" "
    elif corruption == "repo":
        plan = replace(plan, board_repo="me/not-the-target")
    elif corruption == "category":
        files["rules_overall.jsonl"] = files["rules_overall.jsonl"].replace(
            b'"content"', b'"unknown"'
        )
    elif corruption == "model":
        files["gt_overall.jsonl"] = files["gt_overall.jsonl"].replace(
            b"First model", b"private bytes"
        )
    else:
        bad = {"key": b'"seed":42,', "nan": b'"rating":NaN,', "duplicate": b'"wins":0,'}[corruption]
        files["elo_overall.jsonl"] = files["elo_overall.jsonl"].replace(b"{", b"{" + bad, 1)
    with pytest.raises(PrivacyError):
        write_share_dry_run(plan, tmp_path / "board")
    api = RecordingApi()
    with pytest.raises(PrivacyError):
        push_workspace_share(plan, expected_plan_sha256=plan.plan_sha256, api=api)
    assert not (tmp_path / "board").exists() and api.calls == []


@settings(max_examples=8, deadline=None)
@given(st.text(alphabet=string.ascii_letters + string.digits, min_size=8, max_size=24))
def test_private_mutations_do_not_interfere_with_public_projection(token):
    # Keep the verdict and aggregate checks fixed; only commitment and time can vary.
    with TemporaryDirectory() as tmp:
        plans = []
        for i in (0, 1):
            private = f"Private-{i}-{token}"
            ws = _hybrid(
                Path(tmp) / private,
                ocr=OCR + private,
                reason=private + REASON,
                pattern=f"never{i}{token}",
            )
            plan = _plan(ws, lanes=["rules", "judge"])
            assert private.encode() not in b"".join(plan.files.values())
            plans.append(plan)
        a, b = plans
        assert a.board["commitment"] != b.board["commitment"]
        assert {**a.board, "commitment": None, "created_at": None} == {
            **b.board,
            "commitment": None,
            "created_at": None,
        }
        assert all(a.files[k] == b.files[k] for k in a.files if k != "board.json")


@settings(max_examples=12, deadline=None)
@given(st.integers(0, len(REASON) - 32))
def test_rolling_reason_fragments_all_offsets_rejected(start):
    with TemporaryDirectory() as tmp:
        ws = _hybrid(Path(tmp))
        with pytest.raises(PrivacyError, match="fragment"):
            _plan(ws, alias="x" + REASON[start : start + 32] + "y")


SHARE_CARD = "---\ntags:\n  - ocr-bench\n  - ocr-bench-share\n---\n# OCR board\n"


def _missing(repo_id):
    response = SimpleNamespace(status_code=404, headers={}, request=None)
    return RepositoryNotFoundError(f"{repo_id} not found", response=response)


class RecordingApi:
    """Records every Hub call. ``repos`` maps id -> {"private", "files", "readme", ...}."""

    def __init__(self, repos=None):
        self.repos = repos or {}
        self.calls: list[tuple] = []

    def repo_info(self, repo_id, repo_type=None):
        self.calls.append(("repo_info", repo_id))
        if repo_id not in self.repos:
            raise _missing(repo_id)
        repo = self.repos[repo_id]
        return SimpleNamespace(private=repo["private"], sha=repo.get("sha", "sha-1"))

    def list_repo_files(self, repo_id, repo_type=None, revision=None):
        self.calls.append(("list_repo_files", repo_id, revision))
        return list(self.repos[repo_id]["files"])

    def hf_hub_download(self, repo_id, filename, repo_type=None, revision=None):
        self.calls.append(("hf_hub_download", repo_id, filename, revision))
        repo = self.repos[repo_id]
        path = repo["tmp"] / filename
        if filename == "README.md":
            path.write_text(repo["readme"])
        else:
            path.write_text(json.dumps({"alias": repo.get("alias", "gov-scans-v1")}))
        return str(path)

    def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=False):
        self.calls.append(("create_repo", repo_id, private))
        self.repos[repo_id] = {"private": bool(private), "files": [".gitattributes"]}

    def create_commit(
        self, repo_id, repo_type=None, operations=(), commit_message="", parent_commit=None
    ):
        self.calls.append(("create_commit", repo_id, list(operations), parent_commit))


def _existing(tmp_path, files, readme=SHARE_CARD, private=True, alias="gov-scans-v1"):
    return {
        "me/board": {
            "private": private,
            "sha": "sha-checked",
            "files": [".gitattributes", *files],
            "readme": readme,
            "alias": alias,
            "tmp": tmp_path,
        }
    }


def test_push_creates_private_atomic_and_guards_public_foreign_alias(tmp_path):
    ws = _hybrid(tmp_path / "work")
    plan = _plan(ws, lanes=["gt"])
    api = RecordingApi()
    pushed = push_workspace_share(plan, expected_plan_sha256=plan.plan_sha256, api=api)
    assert pushed.private and pushed.created and ("create_repo", REPO, True) in api.calls
    commits = [call for call in api.calls if call[0] == "create_commit"]
    assert len(commits) == 1 and commits[0][-1] == "sha-1"
    assert {op.path_in_repo for op in commits[0][2]} == set(plan.files)
    public = RecordingApi(_existing(tmp_path, list(plan.files), private=False))
    with pytest.raises(WorkspaceError, match="--public"):
        push_workspace_share(plan, expected_plan_sha256=plan.plan_sha256, api=public)
    assert not any(c[0] == "create_commit" for c in public.calls)
    # Private preview digest cannot be reused with --public or --replace.
    with pytest.raises(WorkspaceError, match="--confirm-plan mismatch"):
        push_workspace_share(plan, expected_plan_sha256=plan.plan_sha256, public=True, api=public)
    public_plan = _plan(ws, lanes=["gt"], public=True)
    assert public_plan.plan_sha256 != plan.plan_sha256
    assert not push_workspace_share(
        public_plan, expected_plan_sha256=public_plan.plan_sha256, public=True, api=public
    ).private
    replace_plan = _plan(ws, lanes=["gt"], replace=True)
    assert replace_plan.plan_sha256 != plan.plan_sha256
    foreign = RecordingApi(_existing(tmp_path, ["foreign.json"]))
    with pytest.raises(WorkspaceError, match="did not write"):
        push_workspace_share(
            replace_plan, expected_plan_sha256=replace_plan.plan_sha256, api=foreign, replace=True
        )
    existing = RecordingApi(_existing(tmp_path, [*plan.files, "elo_overall.jsonl"], alias="other"))
    with pytest.raises(WorkspaceError, match="--replace"):
        push_workspace_share(plan, expected_plan_sha256=plan.plan_sha256, api=existing)
    with pytest.raises(WorkspaceError, match="--confirm-plan mismatch"):
        push_workspace_share(
            plan, expected_plan_sha256=plan.plan_sha256, api=existing, replace=True
        )
    push_workspace_share(
        replace_plan, expected_plan_sha256=replace_plan.plan_sha256, api=existing, replace=True
    )
    (commit,) = [call for call in existing.calls if call[0] == "create_commit"]
    assert commit[-1] == "sha-checked" and commit[2][-1].path_in_repo == "elo_overall.jsonl"


def test_cli_dry_run_pure_json_and_privacy_failure(tmp_path):
    ws = _hybrid(tmp_path / "work")
    directory = tmp_path / "board"
    args = [
        "share",
        ws.store.location,
        REPO,
        "--dry-run",
        "--output-dir",
        directory,
        "--lanes",
        "gt",
        "rules",
        "judge",
        "--epoch-id",
        "e1",
        "--n-bootstrap",
        0,
    ]
    result = invoke(*args, "--alias", ALIAS, "--public", "--replace")
    assert set(result["data"]["files"]) == {p.name for p in directory.iterdir()}
    command = result["next_steps"][0]["command"]
    assert "--dry-run" not in command and "--public" in command and "--replace" in command
    before = {p: p.read_bytes() for p in directory.iterdir()}
    refusal = invoke(*args, "--alias", PATTERN, code=1)
    assert refusal["error"]["type"] == "PrivacyError"
    assert before == {p: p.read_bytes() for p in directory.iterdir()}


def test_bucket_auto_ties_share_active_epoch_without_images_or_endpoint_urls():
    from ocr_bench.workspace_judge import plan_workspace_judge, run_workspace_judge
    from tests.test_workspace import fake_bucket

    api, files = fake_bucket()
    uri = "hf://buckets/ns/demo/work"
    store = open_store(uri, api=api)
    workspace = Workspace.create(store, table(PAGE))
    for name in ("one", "two"):
        workspace.add_output(name, table(dict(OUTPUT, raw_text=OCR)), model_name=name)
    opts = dict(judge_models=["https://private.hf.jobs/v1/:org/model"], n_bootstrap=0)
    original = files.copy()
    assert plan_workspace_judge(workspace, **opts)["calls_this_invocation"] == 0
    assert files == original
    result = run_workspace_judge(workspace, **opts)
    assert result["completed_votes"] == 1
    assert plan_workspace_judge(workspace, **opts)["already_completed_votes"] == 1
    config = json.loads(files["work/workspace.json"])
    config["active_epoch_id"] = result["epoch_id"]
    files["work/workspace.json"] = json.dumps(config).encode()
    plan = _plan(Workspace(store))
    assert plan.board["lanes"] == ["rules", "judge"]
    assert plan.board["judge_settings"]["judge_models"] == ["org/model"]
    assert b"private.hf.jobs" not in b"".join(plan.files.values())
    with pytest.raises(PrivacyError):
        _plan(workspace, lanes=["rules"], alias=uri)


def test_rejects_url_in_imported_judge_name(tmp_path):
    ws = _hybrid(tmp_path)
    path = next(tmp_path.rglob("epoch.json"))
    epoch = json.loads(path.read_bytes())
    epoch["judge_models"] = ["https://private.hf.jobs/v1"]
    path.write_text(json.dumps(epoch))
    with pytest.raises(PrivacyError, match="endpoint URLs"):
        _plan(ws, lanes=["judge"])


def test_private_chunk_diversity_measured_before_casefold(tmp_path):
    private = "aAbB" * 8
    ws = _hybrid(tmp_path, reason=private)
    with pytest.raises(PrivacyError, match="fragment"):
        _plan(ws, alias=private)


def _change_epoch(root, **changes):
    path = next(root.rglob("epoch.json"))
    path.write_text(json.dumps(json.loads(path.read_bytes()) | changes))


def test_public_epoch_settings_use_only_allowlisted_values(tmp_path):
    ws = _hybrid(tmp_path)
    _change_epoch(
        tmp_path,
        criteria="/private/rubric",
        reasoning_effort="secret",
        prompt_hash="not-hex!",
        failure_policy='{"one_sided_failure":"rUle1234","one_sided_failure":"loss"}',
    )
    settings = _plan(ws, lanes=["judge"]).board["judge_settings"]
    assert settings["criteria"] == "custom" and settings["reasoning_effort"] is None
    assert settings["prompt_hash"] == ""
    assert "rUle1234" not in settings["failure_policy"]
    assert json.loads(settings["failure_policy"])["one_sided_failure"] == "loss"
    _change_epoch(tmp_path, prompt_hash="0123aBcD", reasoning_effort="low")
    settings = _plan(ws, lanes=["judge"]).board["judge_settings"]
    assert settings["prompt_hash"] == "0123aBcD" and settings["reasoning_effort"] == "low"


@pytest.mark.parametrize("bad_model", ["org/model#token=PRIVATE", "org/model?sig=PRIVATE"])
def test_inspect_rejects_unsafe_imported_judge_models(tmp_path, bad_model):
    ws = _hybrid(tmp_path)
    _change_epoch(tmp_path, judge_models=[bad_model])
    with pytest.raises(PrivacyError, match="credentials") as exc:
        ws.inspect()
    assert "PRIVATE" not in str(exc.value)


@pytest.mark.parametrize(
    "fields",
    [
        {"criteria": "https://private.host"},
        {"reasoning_effort": "api_key=secret"},
        {"reasoning_effort": "api-key=secret"},
        {"reasoning_effort": "access_token=secret"},
        {"prompt_hash": "Bearer private"},
        {"judge_models": ["https:", "//private.host"]},
        {"judge_models": ["hf_123", "456"]},
        {"judge_models": ["org/model#token=PRIVATE"]},
        {"judge_models": ["provider:org/model?sig=PRIVATE"]},
    ],
)
def test_epoch_endpoint_or_credentials_rejected_before_projection(tmp_path, fields):
    ws = _hybrid(tmp_path)
    _change_epoch(tmp_path, **fields)
    with pytest.raises(PrivacyError, match="credentials"):
        _plan(ws, lanes=["judge"])


@pytest.mark.parametrize(
    "secret",
    [
        "hf_Ab1234",
        "?token=x",
        "org/model#token=PRIVATE",
        "org/model?sig=PRIVATE",
        "API_KEY=x",
        "authorization=x",
        "Bearer x",
        "user:pass@host",
        "https:/private",
        "ftp://host",
    ],
)
def test_public_model_id_rejects_credentials_and_urls(tmp_path, secret):
    ws = _hybrid(tmp_path)
    ws.add_output(
        "extra", table(dict(OUTPUT, page_id=PAGE_ID)), model_name="extra", model_id=secret
    )
    with pytest.raises(PrivacyError, match="credentials"):
        _plan(ws, lanes=["gt"])


def test_rule_id_suffix_can_overlap_public_category_but_not_leak(tmp_path):
    rule = dict(
        RULE,
        rule_id="r_footnote",
        category="footnotes",
        params_json=json.dumps({"pattern": PATTERN}),
    )
    ws = Workspace.create(open_store(tmp_path), table(PAGE), gt=table(GT), rules=table(rule))
    ws.add_output("a", table(OUTPUT), model_name="First model")
    lanes = ["gt", "rules"]
    plan = _plan(ws, lanes=lanes)
    assert "footnotes" in _rows(plan, "rules_overall.jsonl")[0]["pass_rate_by_category"]
    for name in ("gt_overall", "rules_overall"):
        assert (
            f'load_dataset("{REPO}", "{name}", split="train")' in plan.files["README.md"].decode()
        )
    for value, check in [("R_FOOTNOTE", "rule_id"), (PATTERN, "rule_fragment")]:
        with pytest.raises(PrivacyError) as exc:
            _plan(ws, lanes=lanes, alias=f"prefix-{value}-suffix")
        assert exc.value.details["check"] == check
        assert "alias" in exc.value.hint
        assert value not in str(vars(exc.value))


@pytest.mark.parametrize("pattern", ["document", "coverage"])
def test_boilerplate_does_not_trigger_rule_or_relative_path_check(tmp_path, monkeypatch, pattern):
    monkeypatch.chdir(tmp_path)
    ws = _hybrid(Path("data"), pattern=pattern, model="seed")
    plan = _plan(ws, lanes=["rules"])
    assert _rows(plan, "rules_overall.jsonl")[0]["model_name"] == "seed"
    with pytest.raises(PrivacyError, match="rule fragment"):
        _plan(ws, alias=pattern.upper())


def test_rule_interior_window_and_duplicated_vote_reason_normalize_unicode(tmp_path):
    ws = _hybrid(tmp_path, reason="aaa", pattern="prefix-résumé42-suffix")
    with pytest.raises(PrivacyError, match="rule fragment"):
        _plan(ws, alias=unicodedata.normalize("NFD", "xRÉSUMÉ42y"))
    reason = "zzz naïve transcription of a newly catalogued manuscript"
    ws.write_vote_shard(
        "e1",
        "judge",
        "second",
        [dict(VOTE, page_id=PAGE_ID, winner="tie", reason=unicodedata.normalize("NFD", reason))],
    )
    assert ws.load_epoch_votes("e1", "judge")["reason"].to_pylist() == ["aaa"]
    with pytest.raises(PrivacyError, match="judge reason"):
        _plan(ws, lanes=["gt"], alias=reason[2:34])


def test_even_short_document_ids_cannot_be_slice_labels(tmp_path):
    ws = make_workspace(tmp_path, [OCR], docs=["PAT123"], slices=["pat123"])
    add(ws, OCR)
    with pytest.raises(PrivacyError, match="identifier"):
        _plan(ws)


def test_share_replays_declared_judge_and_single_order_schedule(tmp_path):
    ws = _hybrid(tmp_path)
    _change_epoch(tmp_path, judge_models=["another"])
    with pytest.raises(WorkspaceError, match="judge_model"):
        _plan(ws, lanes=["judge"])
    seed = next(i for i in range(100) if display_swapped(i, 0, "a", "b"))
    _change_epoch(tmp_path, judge_models=["judge"], both_orders=False, seed=seed)
    with pytest.raises(WorkspaceError, match="shown_first"):
        _plan(ws, lanes=["judge"])
    _change_epoch(tmp_path, both_orders=True)
    ws.write_vote_shard(
        "e1",
        "judge",
        "forged",
        [
            dict(
                VOTE,
                page_id=PAGE_ID,
                winner="tie",
                shown_first="",
                judge_model="",
                is_auto_tie=True,
            )
        ],
    )
    with pytest.raises(WorkspaceError, match="vote keys"):
        _plan(ws, lanes=["judge"])


@pytest.mark.parametrize(
    "board",
    ["not JSON", "[]", '{"alias":"x","repo":"me/other"}', '{"alias":"x","board_repo":"me/other"}'],
)
def test_replace_never_overrides_destination_identity(tmp_path, board):
    plan = _plan(_hybrid(tmp_path / "work"), replace=True)

    class ExistingBoard(RecordingApi):
        def hf_hub_download(self, repo_id, filename, **kwargs):
            path = super().hf_hub_download(repo_id, filename, **kwargs)
            if filename == "board.json":
                Path(path).write_text(board)
            return path

    api = ExistingBoard(_existing(tmp_path, list(plan.files)))
    with pytest.raises(WorkspaceError, match="Invalid board.json"):
        push_workspace_share(plan, expected_plan_sha256=plan.plan_sha256, api=api, replace=True)
    assert not any(call[0] == "create_commit" for call in api.calls)


def test_private_identifier_in_assembled_card_slice_label(tmp_path):
    ws = make_workspace(tmp_path, [OCR], docs=["genre=books"], slices=["books"])
    add(ws, OCR)
    with pytest.raises(PrivacyError, match="identifier"):
        _plan(ws)


def test_private_rolling_window_after_casefold_expansion(tmp_path):
    reason = "Die Straße führt an einem historischen Schloss vorbei."
    ws = _hybrid(tmp_path, reason=reason)
    with pytest.raises(PrivacyError, match="judge reason"):
        _plan(ws, alias=reason.casefold()[:32])


def test_write_share_dry_run_refuses_foreign_files_and_preserves_readme(tmp_path):
    ws = _hybrid(tmp_path / "work")
    plan = _plan(ws, lanes=["gt"])
    # Existing directory with a foreign README.md must be refused without overwriting.
    foreign_dir = tmp_path / "repo"
    foreign_dir.mkdir()
    (foreign_dir / "README.md").write_text("# My project\n")
    with pytest.raises(WorkspaceError, match="not an intact"):
        write_share_dry_run(plan, foreign_dir)
    assert (foreign_dir / "README.md").read_text() == "# My project\n"

    # Existing directory with an unrelated file alongside a preview must be refused.
    preview_dir = tmp_path / "preview"
    write_share_dry_run(_plan(ws, lanes=["gt", "rules"]), preview_dir)
    assert (preview_dir / "rules_overall.jsonl").is_file()
    (preview_dir / "notes.txt").write_text("keep me")
    with pytest.raises(WorkspaceError, match="unrelated files"):
        write_share_dry_run(plan, preview_dir)
    assert (preview_dir / "notes.txt").read_text() == "keep me"
    (preview_dir / "notes.txt").unlink()

    # Refreshing an owned preview for the same board removes stale lane files cleanly.
    write_share_dry_run(plan, preview_dir)
    assert (preview_dir / "gt_overall.jsonl").is_file()
    assert not (preview_dir / "rules_overall.jsonl").exists()

    # Another board or alias is refused unless --replace is set for the same board.
    other_alias = _plan(ws, lanes=["gt"], alias="other-alias")
    with pytest.raises(WorkspaceError, match="alias"):
        write_share_dry_run(other_alias, preview_dir)
    write_share_dry_run(other_alias, preview_dir, replace=True)
    other_repo = _plan(ws, lanes=["gt"], board_repo="me/other-board", alias="other-alias")
    with pytest.raises(WorkspaceError, match="belonging to board"):
        write_share_dry_run(other_repo, preview_dir, replace=True)

    # Ancestor symlink is refused.
    real_dir = tmp_path / "real_parent"
    real_dir.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_dir)
    with pytest.raises(PrivacyError, match="symbolic links"):
        write_share_dry_run(plan, sym_parent / "preview")

    # GT-only preview containing an undeclared rules_overall.jsonl is refused (never deleted).
    gt_only_dir = tmp_path / "gt_only"
    write_share_dry_run(plan, gt_only_dir)
    stray = gt_only_dir / "rules_overall.jsonl"
    stray.write_text('{"unrelated": true}\n')
    with pytest.raises(WorkspaceError, match="not an intact"):
        write_share_dry_run(plan, gt_only_dir)
    assert stray.read_text() == '{"unrelated": true}\n'

    # GT+rules preview with rules_overall.jsonl replaced by unrelated JSON is refused.
    tampered_dir = tmp_path / "tampered_preview"
    write_share_dry_run(_plan(ws, lanes=["gt", "rules"]), tampered_dir)
    tampered_rules = tampered_dir / "rules_overall.jsonl"
    tampered_rules.write_text('{"unrelated": true}\n')
    with pytest.raises(WorkspaceError, match="not an intact"):
        write_share_dry_run(plan, tampered_dir)
    assert tampered_rules.read_text() == '{"unrelated": true}\n'

    # Preview whose README.md was manually edited is refused without overwriting edits.
    edited_dir = tmp_path / "edited_readme"
    write_share_dry_run(plan, edited_dir)
    edited_readme = edited_dir / "README.md"
    edited_readme.write_text(edited_readme.read_text() + "\nManual note\n")
    with pytest.raises(WorkspaceError, match="not an intact"):
        write_share_dry_run(plan, edited_dir)
    assert "Manual note" in edited_readme.read_text()

    # Hardlinked README inside a preview dir is refused without modifying the linked target.
    hard_dir = tmp_path / "hardlink_preview"
    write_share_dry_run(plan, hard_dir)
    outside = tmp_path / "outside_readme.md"
    import os

    os.link(hard_dir / "README.md", outside)
    before_bytes = outside.read_bytes()
    with pytest.raises(PrivacyError, match="hard-linked"):
        write_share_dry_run(plan, hard_dir)
    assert outside.read_bytes() == before_bytes


def test_share_confirm_plan_binds_push_to_reviewed_preview(tmp_path):
    ws = _hybrid(tmp_path / "work")
    # Publishing without --confirm-plan fails fast before any Hub call.
    no_confirm = invoke(
        "share",
        tmp_path / "work",
        REPO,
        "--alias",
        ALIAS,
        "--lanes",
        "gt",
        code=2,
    )
    assert "--confirm-plan" in no_confirm["error"]["message"]
    assert "--dry-run" in no_confirm["error"]["remediation_command"]

    # Dry run produces a deterministic plan_sha256 embedded in next_steps.
    preview_dir = tmp_path / "preview"
    dry = invoke(
        "share",
        tmp_path / "work",
        REPO,
        "--alias",
        ALIAS,
        "--lanes",
        "gt",
        "--dry-run",
        "--output-dir",
        preview_dir,
    )
    digest = dry["data"]["plan_sha256"]
    assert len(digest) == 64
    assert f"--confirm-plan {digest}" in dry["next_steps"][0]["command"]

    # Matching digest validates cleanly in push_workspace_share; drift fails closed.
    plan1 = _plan(ws, lanes=["gt"])
    plan2 = _plan(ws, lanes=["gt"])
    assert plan1.plan_sha256 == plan2.plan_sha256
    api = RecordingApi()
    with pytest.raises(WorkspaceError, match="changed since preview"):
        push_workspace_share(plan2, expected_plan_sha256="0" * 64, api=api)
    assert api.calls == []
    # Adding a new output run changes the plan digest and fails push against the old digest.
    ws.add_output(
        "c", table(dict(OUTPUT, page_id=PAGE_ID, raw_text="Third model text")), model_name="Third"
    )
    drifted = _plan(ws, lanes=["gt"])
    assert drifted.plan_sha256 != plan1.plan_sha256
    with pytest.raises(WorkspaceError, match="changed since preview"):
        push_workspace_share(drifted, expected_plan_sha256=plan1.plan_sha256, api=api)
    assert api.calls == []
    # Empty confirmation fails closed even via direct push_workspace_share.
    with pytest.raises(WorkspaceError, match="expected_plan_sha256"):
        push_workspace_share(drifted, expected_plan_sha256="", api=api)
    assert api.calls == []
    # Matching digest succeeds.
    assert push_workspace_share(drifted, expected_plan_sha256=drifted.plan_sha256, api=api).created


def test_share_blocks_incomplete_native_epoch_and_empty_votes(tmp_path, monkeypatch):
    from ocr_bench.backends import JudgeBackend
    from ocr_bench.workspace_judge import run_workspace_judge
    from tests.test_workspace_judge import _images

    ws = _images(tmp_path)

    monkeypatch.setattr(
        JudgeBackend,
        "judge",
        lambda self, comps: [dict(winner="A", reason="clear", finish_reason="stop") for _ in comps],
    )
    partial = run_workspace_judge(
        ws, epoch_id="e1", judge_slug="j", max_comparisons=1, n_bootstrap=0
    )
    assert partial["status"] == "partial"
    # Incomplete native epoch refused by default.
    with pytest.raises(WorkspaceError, match="incomplete"):
        _plan(ws, lanes=["judge"], epoch_id="e1", judge_slug="j")
    # Stripping normalize or origin cannot make a partial epoch bypass completeness (fail-closed).
    epoch_path = tmp_path / "work/judgments/e1/j/epoch.json"
    stripped = json.loads(epoch_path.read_text())
    stripped.pop("normalize", None)
    stripped.pop("origin", None)
    epoch_path.write_text(json.dumps(stripped))
    with pytest.raises(WorkspaceError, match="incomplete"):
        _plan(ws, lanes=["judge"], epoch_id="e1", judge_slug="j")
    # Explicit opt-in allows sharing a partial epoch.
    allowed = _plan(ws, lanes=["judge"], epoch_id="e1", judge_slug="j", allow_incomplete_judge=True)
    assert "elo_overall.jsonl" in allowed.files

    # Empty epoch (zero votes, zero failure-policy pairs) is always refused.
    ws.write_epoch("empty", "j", EPOCH | {"epoch_id": "empty", "judge_slug": "j"})
    with pytest.raises(WorkspaceError, match="no votes"):
        _plan(ws, lanes=["judge"], epoch_id="empty", judge_slug="j", allow_incomplete_judge=True)

    # Two eligible short-text runs (0 votes) + 1 failed run = empty board -> refused.
    ws_empty = make_workspace(tmp_path / "empty_eligible", [None, None], splits=["dev", "dev"])
    add(ws_empty, "hi", "hi", run="a")
    add(ws_empty, "yo", "yo", run="b")
    add(ws_empty, ("error", ""), ("error", ""), run="c")
    ws_empty.write_epoch(
        "e_short",
        "j",
        EPOCH
        | {
            "epoch_id": "e_short",
            "judge_slug": "j",
            "origin": "imported",
            "failure_policy": "loss",
        },
    )
    with pytest.raises(WorkspaceError, match="no usable eligible comparisons"):
        _plan(ws_empty, lanes=["judge"], epoch_id="e_short", judge_slug="j")


def test_share_missing_split_remediation_includes_dest_and_alias(tmp_path):
    ws = make_workspace(tmp_path / "work", ["a", "b"], splits=["dev", "test"])
    add(ws, "a", "b", run="a")
    with pytest.raises(WorkspaceError) as exc:
        plan_workspace_share(ws, board_repo=REPO, alias=ALIAS, lanes=["gt"])
    remedy = exc.value.remediation_command
    assert REPO in remedy and f"--alias {ALIAS}" in remedy and "--split dev" in remedy
