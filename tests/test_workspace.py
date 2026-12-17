"""Workspace contracts, immutable vote union and offline agent-facing CLI."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub import HfApi
from hypothesis import given, settings
from hypothesis import strategies as st

from ocr_bench import cli
from ocr_bench.agent_io import (
    EXIT_OK,
    EXIT_PARTIAL,
    EXIT_RUNTIME_OR_USAGE,
    EXIT_VALIDATION_OR_GATE,
    SCHEMAS,
    DocumentSplitOverlapError,
    NextStep,
    PrivacyError,
    SchemaValidationError,
    ShardConflictError,
    WorkspaceError,
    WorkspaceNotFoundError,
    emit_json_error,
    emit_json_success,
)
from ocr_bench.workspace import (
    BucketWorkspaceStore,
    LocalWorkspaceStore,
    Workspace,
    canonical_page_manifest_bytes,
    canonicalize_vote_row,
    compute_salted_commitment,
    open_store,
    verify_salted_commitment,
)

PAGE = SCHEMAS["pages"]["example"]
OUTPUT = SCHEMAS["outputs"]["example"]
GT = SCHEMAS["gt"]["example"]
VOTE = SCHEMAS["votes"]["example"]
EPOCH = {k: v for k, v in SCHEMAS["votes"]["epoch"]["example"].items() if k != "snapshot_id"}


def table(*rows):
    return pa.Table.from_pylist(list(rows))


def make_epoch(root):
    workspace = Workspace.create(open_store(root), table(PAGE))
    for run in ["a", "b", "c"]:
        workspace.add_output(run, table(OUTPUT), model_name=run)
    workspace.write_epoch("e1", "judge", EPOCH)
    return workspace


@pytest.fixture
def workspace(tmp_path):
    return Workspace.create(open_store(tmp_path), table(PAGE))


@pytest.mark.parametrize(
    "path",
    [
        "..",
        "../evil",
        "/abs",
        "foo/../bar",
        "foo\\bar",
        "a\0b",
        "C:/escape",
        "foo/./bar",
        "foo//bar",
        "",
        "dir/",
    ],
)
def test_unsafe_paths_rejected_before_io(tmp_path, path):
    api = create_autospec(HfApi, instance=True)
    for store in [open_store(tmp_path), BucketWorkspaceStore("ns/demo", api=api)]:
        for operation in [store.read_bytes, store.exists, store.list_files]:
            with pytest.raises(SchemaValidationError):
                operation(path)
        with pytest.raises(SchemaValidationError):
            store.write_bytes(path, b"secret")
    assert not api.method_calls


def test_atomic_replace_cleanup_and_symlink_escape(tmp_path):
    store = LocalWorkspaceStore(tmp_path / "work")
    store.write_bytes("file", b"old")
    with patch("ocr_bench.workspace.os.replace", side_effect=PermissionError):
        with pytest.raises(PermissionError):
            store.write_bytes("file", b"new")
    assert store.read_bytes("file") == b"old"
    assert list(store.root.iterdir()) == [store.root / "file"]
    (store.root / "escape").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(SchemaValidationError):
        store.write_bytes("escape/new", b"new")
    with pytest.raises(WorkspaceNotFoundError):
        store.read_bytes("absent")


def fake_bucket():
    files = {}
    api = create_autospec(HfApi, instance=True)
    api.bucket_info.return_value = SimpleNamespace(private=True)

    def add(bucket_id, *, add):
        assert bucket_id == "ns/demo"
        for data, key in add:
            files[key] = data

    def download(bucket_id, items, *, raise_on_missing_files):
        assert bucket_id == "ns/demo" and raise_on_missing_files
        for key, local in items:
            assert "pages/images/" not in key
            if key not in files:
                raise FileNotFoundError(key)
            Path(local).write_bytes(files[key])

    def listing(bucket_id, prefix=None, *, recursive):
        assert bucket_id == "ns/demo"
        assert "pages/images/" not in (prefix or "")
        return [
            SimpleNamespace(type="file", path=k)
            for k in files
            if k.startswith(prefix or "") and (recursive or "/" not in k.removeprefix(prefix or ""))
        ]

    api.batch_bucket_files.side_effect = add
    api.download_bucket_files.side_effect = download
    api.list_bucket_tree.side_effect = listing
    return api, files


def test_mocked_bucket_private_prefix_and_lazy_reads(tmp_path):
    api, files = fake_bucket()
    store = open_store("hf://buckets/ns/demo/shared/work/", api=api)
    assert isinstance(store, BucketWorkspaceStore)
    with pytest.raises(WorkspaceNotFoundError):
        Workspace(store)
    api.create_bucket.assert_not_called()
    (tmp_path / "d1").mkdir()
    (tmp_path / "d1/p1.png").write_bytes(b"page")
    workspace = Workspace.create(store, table(PAGE), images_dir=tmp_path)
    workspace.add_output("a", table(OUTPUT), model_name="demo")
    assert workspace.inspect()["outputs"][0]["output_run_id"] == "a"
    assert files["shared/work/pages/images/d1/p1.png"] == b"page"
    assert all(key.startswith("shared/work/") for key in files)
    api.create_bucket.assert_called_once_with("ns/demo", private=True, exist_ok=True)
    assert api.batch_bucket_files.called and api.bucket_info.called
    assert api.download_bucket_files.called and api.list_bucket_tree.called
    with pytest.raises(WorkspaceError, match="already exists"):
        Workspace.create(store, table(PAGE))


def test_bucket_refuses_public_and_never_flips_visibility():
    api, files = fake_bucket()
    api.bucket_info.return_value = SimpleNamespace(private=False)
    with pytest.raises(PrivacyError):
        BucketWorkspaceStore("ns/demo", api=api, private=False)
    store = open_store("hf://buckets/ns/demo", api=api)
    with pytest.raises(PrivacyError):
        Workspace.create(store, table(PAGE))
    with pytest.raises(PrivacyError):
        store.read_bytes("workspace.json")
    assert not files
    api.create_bucket.assert_called_once_with("ns/demo", private=True, exist_ok=True)
    for uri in ["hf://buckets/ns", "hf://buckets/ns/demo/../other", "https://other"]:
        with pytest.raises(WorkspaceError):
            open_store(uri, api=api)


@given(st.text(), st.binary())
def test_commitment_domain_and_tamper_detection(salt, manifest):
    commitment = compute_salted_commitment(salt, manifest)
    expected = hashlib.sha256(f"ocr-bench-commitment-v1:{salt}:".encode() + manifest).hexdigest()
    assert expected == commitment == compute_salted_commitment(salt, manifest)
    assert verify_salted_commitment(salt, manifest, commitment)
    assert not verify_salted_commitment(salt + "x", manifest, commitment)
    assert not verify_salted_commitment(salt, manifest + b"x", commitment)


def test_manifest_order_slice_values_and_optional_fields(tmp_path):
    a, b = PAGE | {"lang": "en"}, PAGE | {"page_id": "p2", "lang": None}
    first = table(a, b)
    second = table(b, a).select(first.column_names[::-1])
    manifest = canonical_page_manifest_bytes(first)
    assert manifest == canonical_page_manifest_bytes(second)
    assert manifest == canonical_page_manifest_bytes(
        first.append_column("render_dpi", [[300, 300]])
    )
    assert manifest != canonical_page_manifest_bytes(table(a | {"lang": "fr"}, b))
    work = [
        Workspace.create(open_store(tmp_path / str(i)), pages, slice_columns=["lang"])
        for i, pages in enumerate([first, second])
    ]
    assert work[0].snapshot_id == work[1].snapshot_id == hashlib.sha256(manifest).hexdigest()
    assert work[0].inspect()["salted_commitment"] != work[1].inspect()["salted_commitment"]
    assert work[1].read_pages()["lang"].to_pylist() == [None, "en"]
    with pytest.raises(WorkspaceError, match="already exists"):
        Workspace.create(work[0].store, table(PAGE))


@pytest.mark.parametrize(
    "changes",
    [
        {"page_id": " "},
        {"document_id": ""},
        {"split": None},
        {"image_sha256": ""},
        {"image_relpath": "../p.png"},
        {"image_relpath": "pages/images/p1.png"},
        {"width": 0},
        {"height": -10},
        {"height": True},
        {"width": 1.0},
        {"is_blank": 0},
        {"render_dpi": "300"},
        {"unexpected": "bad"},
    ],
)
def test_invalid_page_fields(tmp_path, changes):
    with pytest.raises(SchemaValidationError, match=next(iter(changes))):
        Workspace.create(open_store(tmp_path), table(PAGE | changes))
    assert not (tmp_path / "workspace.json").exists()


@pytest.mark.parametrize(
    ("columns", "changes"),
    [
        (["lang"], {}),
        (["lang"], {"lang": 123}),
        (["split"], {}),
        (["lang", "lang"], {"lang": "en"}),
    ],
)
def test_invalid_slices(tmp_path, columns, changes):
    with pytest.raises(SchemaValidationError, match=columns[0]):
        Workspace.create(open_store(tmp_path), table(PAGE | changes), slice_columns=columns)


def test_missing_columns_duplicate_ids_and_policy(tmp_path):
    store = open_store(tmp_path)
    with pytest.raises(SchemaValidationError, match="page_id"):
        Workspace.create(store, table(PAGE).drop_columns(["page_id"]))
    with pytest.raises(SchemaValidationError, match="Duplicate page_id"):
        Workspace.create(store, table(PAGE, PAGE))
    with pytest.raises(SchemaValidationError, match="split_policy"):
        Workspace.create(store, table(PAGE), split_policy="oops")
    workspace = Workspace.create(
        store, table(PAGE, PAGE | {"page_id": "p2", "split": "reserve"}), split_policy="none"
    )
    assert workspace.inspect()["split_counts"] == {"public_dev": 1, "reserve": 1}


nonempty_text = st.text(min_size=1, max_size=10).filter(lambda text: bool(text.strip()))


@given(nonempty_text, st.lists(nonempty_text, unique=True, min_size=2, max_size=5))
def test_document_disjoint_rejects_all_overlaps(document, splits):
    rows = [
        PAGE | {"page_id": str(i), "split": s, "document_id": document}
        for i, s in enumerate(splits)
    ]
    with TemporaryDirectory() as root, pytest.raises(DocumentSplitOverlapError) as err:
        Workspace.create(open_store(root), table(*rows))
    assert err.value.details == {"document_id": document, "splits": sorted(splits)}
    assert repr(document) in str(err.value)
    assert err.value.exit_code == 1


@pytest.mark.parametrize(
    "rows",
    [
        [GT, GT],
        [GT | {"page_id": "unknown"}],
        [GT | {"gt_scope": "invalid"}],
        [GT | {"gt_text": None}],
        [GT | {"gt_version": ""}],
        [GT | {"source_license": 123}],
    ],
)
def test_invalid_gt(tmp_path, rows):
    with pytest.raises(SchemaValidationError):
        Workspace.create(open_store(tmp_path), table(PAGE), gt=table(*rows))


def test_images_lazy_gt_separate_and_inspect_allowlist(tmp_path, monkeypatch):
    src = tmp_path / "images"
    (src / "d1").mkdir(parents=True)
    (src / "d1/p1.png").write_bytes(b"page")
    store = open_store(tmp_path / "work")
    ws = Workspace.create(store, table(PAGE), gt=table(GT), images_dir=src)
    assert ws.read_page_image_bytes("p1") == b"page"
    with pytest.raises(SchemaValidationError, match="absent"):
        ws.read_page_image_bytes("absent")
    assert ws.read_gt().to_pylist() == [GT]
    assert "gt_text" not in ws.read_pages().column_names
    private = json.loads(store.read_bytes("workspace.json"))
    salt = private["commitment_salt"]
    assert len(bytes.fromhex(salt)) == 32
    ws.add_output("a", table(OUTPUT), model_name="a", extra={"commitment_salt": salt})
    ws.write_epoch("e1", "judge", EPOCH)
    original = store.read_bytes
    allowed = {
        "workspace.json",
        "pages/metadata.parquet",
        "gt/gt.parquet",
        "outputs/a/manifest.json",
        "judgments/e1/judge/epoch.json",
    }

    def guarded(path):
        assert path in allowed
        return original(path)

    monkeypatch.setattr(store, "read_bytes", guarded)
    report = Workspace(store).inspect()
    assert report["has_commitment_salt"] and report["salted_commitment"]
    assert report["gt_rows"] == 1 and len(report["epochs"]) == 1
    assert "commitment_salt" not in report and salt not in json.dumps(report)
    assert GT["gt_text"] not in json.dumps(report)


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "failed"},
        {"page_id": "other"},
        {"raw_text": None},
        {"finish_reason": 42},
        {"output_tokens": False},
        {"input_tokens": 1.0},
        {"gt_text": "secret"},
    ],
)
def test_invalid_outputs(workspace, changes):
    with pytest.raises(SchemaValidationError) as err:
        workspace.add_output("a", table(OUTPUT | changes), model_name="a")
    assert err.value.hint and err.value.remediation_command
    assert not workspace.store.exists("outputs/a/manifest.json")


@pytest.mark.parametrize("run_id", ["", ".", "..", "-bad", "a/b", "a b", "a" * 129, "雪"])
def test_invalid_run_ids(workspace, run_id):
    with pytest.raises(SchemaValidationError, match="output_run_id"):
        workspace.add_output(run_id, table(OUTPUT), model_name="a")


def test_output_hash_and_overwrite_guard(tmp_path):
    ws = Workspace.create(open_store(tmp_path), table(PAGE, PAGE | {"page_id": "p2"}))
    second = OUTPUT | {"page_id": "p2", "status": "empty", "raw_text": ""}
    with pytest.raises(SchemaValidationError, match="producer_kind"):
        ws.add_output("a", table(OUTPUT), model_name="a", producer_kind="bad")
    with pytest.raises(SchemaValidationError, match="Duplicate"):
        ws.add_output("a", table(OUTPUT, OUTPUT), model_name="a")
    first = ws.add_output("a", table(OUTPUT, second), model_name="demo")
    assert first["status_counts"] == {"ok": 1, "empty": 1}
    assert ws.read_outputs("a").to_pylist() == [OUTPUT, second]
    for changed, rows in [(False, table(second, OUTPUT)), (True, table(second))]:
        with pytest.raises(WorkspaceError) as err:
            ws.add_output("a", rows, model_name="a")
        assert err.value.details["content_sha256_matches"] is not changed
        assert "--overwrite" in err.value.hint and "--run-id" in err.value.hint
        assert ws.read_output_manifest("a") == first
    updated = ws.add_output("a", table(second), model_name="a", overwrite=True)
    assert updated["content_sha256"] != first["content_sha256"]
    assert ws.read_outputs("a").to_pylist() == [second]


@pytest.mark.parametrize(
    "rows, match",
    [
        ([OUTPUT, OUTPUT], "Duplicate"),
        ([OUTPUT | {"page_id": "unknown"}], "unknown"),
        ([OUTPUT | {"raw_text": "changed"}], "content_sha256"),
        ([OUTPUT | {"status": "failed"}], "failed"),
    ],
)
def test_read_outputs_revalidates_foreign_keys_and_digest(workspace, tmp_path, rows, match):
    workspace.add_output("a", table(OUTPUT), model_name="a")
    pq.write_table(table(*rows), tmp_path / "outputs/a/outputs.parquet")
    with pytest.raises(SchemaValidationError, match=match):
        workspace.read_outputs("a")


def test_snapshot_and_epoch_tampering(tmp_path):
    ws = make_epoch(tmp_path)
    for path, read in [
        ("outputs/a/manifest.json", lambda: ws.read_outputs("a")),
        ("judgments/e1/judge/epoch.json", lambda: ws.read_epoch("e1", "judge")),
    ]:
        data = json.loads(ws.store.read_bytes(path))
        ws.store.write_bytes(path, json.dumps(data | {"snapshot_id": "different"}).encode())
        with pytest.raises(SchemaValidationError, match="snapshot_id"):
            read()
        with pytest.raises(SchemaValidationError, match="snapshot_id"):
            ws.inspect()
        ws.store.write_bytes(path, json.dumps(data).encode())
    pq.write_table(table(PAGE | {"width": 123}), tmp_path / "pages/metadata.parquet")
    with pytest.raises(SchemaValidationError, match="snapshot_id"):
        ws.read_pages()


def reverse(vote):
    flip = {"A": "B", "B": "A", "tie": "tie", "": ""}
    return vote | {
        "output_run_a": vote["output_run_b"],
        "output_run_b": vote["output_run_a"],
        "winner": flip[vote["winner"]],
        "shown_first": flip[vote["shown_first"]],
        "truncated_a": vote["truncated_b"],
        "truncated_b": vote["truncated_a"],
    }


vote_strategy = st.fixed_dictionaries(
    {
        "winner": st.sampled_from(["A", "B", "tie"]),
        "shown_first": st.sampled_from(["A", "B", ""]),
        "truncated_a": st.booleans(),
        "truncated_b": st.booleans(),
        "is_auto_tie": st.booleans(),
        "reason": st.text(max_size=16),
        "output_run_b": st.sampled_from(["b", "c"]),
    }
).map(lambda values: VOTE | values)


@given(vote_strategy)
def test_vote_swap_involution_and_canonical_orientation(vote):
    swapped = reverse(vote)
    original = swapped.copy()
    assert canonicalize_vote_row(swapped) == vote == reverse(swapped)
    assert canonicalize_vote_row(vote) == vote
    assert swapped == original


@settings(max_examples=20, deadline=None)
@given(st.lists(vote_strategy, min_size=1, max_size=5), st.data())
def test_epoch_union_permutations_associativity_and_conflicts(rows, data):
    rows = [vote | {"judge_model": str(i)} for i, vote in enumerate(rows)]

    def key(row):
        return tuple(
            row[name]
            for name in ("page_id", "output_run_a", "output_run_b", "shown_first", "judge_model")
        )

    with TemporaryDirectory() as root:
        ws = make_epoch(root)

        def write(run, votes):
            ws.write_vote_shard("e1", "judge", run, votes)

        def load():
            return ws.load_epoch_votes("e1", "judge")

        assert len(load()) == 0
        permutations = data.draw(st.permutations(rows))
        oriented = [reverse(r) if data.draw(st.booleans()) else r for r in permutations]
        cut = data.draw(st.integers(0, len(rows)))
        write("z", oriented[:cut])
        write("y", oriented[cut:])
        expected = sorted(rows, key=key)
        assert load().to_pylist() == expected
        write("x", load())
        write("w", [reverse(vote) for vote in rows] + rows)
        assert load().to_pylist() == expected
        # A second parenthesization: combine two shards, then union with a third.
        ws.write_epoch("e2", "judge", EPOCH | {"epoch_id": "e2"})
        ws.write_vote_shard("e2", "judge", "a", oriented[:cut] + oriented[cut:])
        ws.write_vote_shard("e2", "judge", "b", rows)
        assert ws.load_epoch_votes("e2", "judge").to_pylist() == expected
        bad = data.draw(st.sampled_from(rows)).copy()
        if data.draw(st.booleans()):
            bad["is_auto_tie"] = not bad["is_auto_tie"]
        else:
            bad["winner"] = "A" if bad["winner"] != "A" else "tie"
        write("bad", [reverse(bad)])
        with pytest.raises(ShardConflictError) as err:
            load()
        assert tuple(err.value.details["key"].values()) == key(bad)
        assert len(err.value.details["verdicts"]) == 2
        assert repr(key(bad)) in str(err.value)


@pytest.mark.parametrize(
    "changes",
    [
        {"winner": "unknown"},
        {"shown_first": "tie"},
        {"output_run_b": "a"},
        {"page_id": "missing"},
        {"output_run_a": "unknown"},
        {"is_auto_tie": 0},
        {"truncated_b": None},
        {"raw_text": "forbidden"},
    ],
)
def test_bad_votes_refused_before_write_and_on_load(tmp_path, changes):
    ws = make_epoch(tmp_path)
    path = tmp_path / "judgments/e1/judge/runs/bad.parquet"
    bad = VOTE | changes
    with pytest.raises(SchemaValidationError):
        ws.write_vote_shard("e1", "judge", "bad", [bad])
    assert not path.exists()
    path.parent.mkdir()
    pq.write_table(table(bad), path)
    with pytest.raises(SchemaValidationError):
        ws.load_epoch_votes("e1", "judge")


def test_epoch_shard_immutable_and_deterministic_telemetry(tmp_path):
    ws = make_epoch(tmp_path)
    with pytest.raises(WorkspaceError, match="already exists"):
        ws.write_epoch("e1", "judge", EPOCH)
    with pytest.raises(SchemaValidationError, match="judge_models"):
        ws.write_epoch("e2", "judge", EPOCH | {"epoch_id": "e2", "judge_models": 1})
    ws.write_vote_shard("e1", "judge", "a", [VOTE | {"reason": "z"}])
    with pytest.raises(WorkspaceError, match="already exists"):
        ws.write_vote_shard("e1", "judge", "a", [VOTE])
    ws.write_vote_shard("e1", "judge", "b", [VOTE])
    assert ws.load_epoch_votes("e1", "judge").to_pylist() == [VOTE]
    with patch.object(ws.store, "list_files", return_value=ws.store.list_files("judgments")[::-1]):
        assert ws.load_epoch_votes("e1", "judge").to_pylist() == [VOTE]


def test_agent_io_partial_and_typed_error(capsys):
    assert (EXIT_OK, EXIT_VALIDATION_OR_GATE, EXIT_RUNTIME_OR_USAGE, EXIT_PARTIAL) == (0, 1, 2, 3)
    retry = NextStep("ocr-bench judge demo --json", "Resume one remaining call")
    emit_json_success(
        "judge", "demo", {"remaining": 1}, warnings=["budget"], next_steps=[retry], status="partial"
    )
    assert json.loads(capsys.readouterr().out) == {
        "command": "judge",
        "workspace": "demo",
        "status": "partial",
        "ok": False,
        "data": {"remaining": 1},
        "warnings": ["budget"],
        "next_steps": [{"command": retry.command, "reason": retry.reason}],
    }
    emit_json_error("init", "demo", WorkspaceNotFoundError("missing", details={"path": "a"}))
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["type"] == "WorkspaceNotFoundError" and error["details"] == {"path": "a"}


def run_cli(capsys, *argv, code=0, as_json=True):
    args = ["ocr-bench", *map(str, argv)]
    if as_json:
        args.append("--json")
    with patch.object(sys, "argv", args):
        if code:
            with pytest.raises(SystemExit) as err:
                cli.main()
            assert err.value.code == code
        else:
            cli.main()
    out, err = capsys.readouterr()
    assert "Traceback" not in out + err
    assert "Hint:" not in out and "\x1b" not in out
    if as_json:
        assert "Hint:" not in err
        assert len(out.splitlines()) == 1
        payload = json.loads(out)
        assert payload["command"] == argv[0]
        assert payload["ok"] is (not code)
        assert "workspace" in payload
        if code:
            assert payload["status"] == "error"
            assert all(
                payload["error"][k] for k in ("type", "message", "hint", "remediation_command")
            )
            assert isinstance(payload["error"]["details"], dict)
            return payload["error"]
        assert payload["status"] == "ok" and payload["warnings"] == []
        step = payload["next_steps"][0]
        assert step["command"].startswith("ocr-bench ") and step["reason"]
        return payload["data"]
    assert "Hint: ocr-bench " in err
    return out


@pytest.mark.parametrize("as_json", [True, False])
def test_cli_workflow_csv_jsonl_and_hints(tmp_path, capsys, as_json, monkeypatch):
    work = tmp_path / "demo work"
    pages = tmp_path / "pages.csv"
    gt = tmp_path / "gt.parquet"
    source = tmp_path / "outputs.jsonl"
    pages.write_text(
        "page_id,document_id,split,image_relpath,image_sha256,width,height,lang,is_blank\n"
        "001,012,test,a.jpg,abc,1,2,en,false\n"
    )
    (tmp_path / "a.jpg").write_bytes(b"image bytes")
    pq.write_table(table(GT | {"page_id": "001"}), gt)
    source.write_text(json.dumps({"id": "001", "ocr": "transcript", "s": "ok", "input_tokens": 10}))
    init = run_cli(
        capsys,
        "init",
        work,
        "--metadata",
        pages,
        "--images-dir",
        tmp_path,
        "--gt",
        gt,
        "--slice-columns",
        "lang",
        as_json=as_json,
    )
    salt = json.loads((work / "workspace.json").read_text())["commitment_salt"]
    assert salt not in str(init)
    if as_json:
        assert init["gt_rows"] == 1 and init["slice_columns"] == ["lang"]
    original = LocalWorkspaceStore.read_bytes

    def guard(self, path):
        assert not path.startswith("pages/images/")
        assert not path.endswith("/outputs.parquet")
        return original(self, path)

    monkeypatch.setattr(LocalWorkspaceStore, "read_bytes", guard)
    add_args = [
        "add-output",
        work,
        "--run-id",
        "test",
        "--model-name",
        "model",
        "--input",
        source,
        "--page-id-col",
        "id",
        "--text-col",
        "ocr",
        "--status-col",
        "s",
        "--model-id",
        "some/model",
        "--recipe-sha",
        "xyz",
        "--producer-kind",
        "organizer",
    ]
    added = run_cli(capsys, *add_args, as_json=as_json)
    if as_json:
        assert added["producer_kind"] == "organizer" and added["recipe_sha"] == "xyz"
        assert added["model_id"] == "some/model" and added["status_counts"] == {"ok": 1}
        err = run_cli(capsys, *add_args, code=1)
        assert err["details"]["content_sha256_matches"] and "--overwrite" in err["hint"]
        added = run_cli(capsys, *add_args, "--overwrite")
    for name in ["inspect", "doctor"]:
        data = run_cli(capsys, name, work, as_json=as_json)
        assert salt not in str(data) and "transcript" not in str(data)
        if as_json and name == "inspect":
            assert "commitment_salt" not in data and data["has_commitment_salt"]
            assert data["outputs"][0] == added
    run_cli(capsys, "schema", "outputs", as_json=as_json)


def test_cli_schema_fields_enums_and_board_privacy(capsys):
    schemas = run_cli(capsys, "schema")
    assert schemas == SCHEMAS == run_cli(capsys, "schema", "all")
    assert schemas["pages"]["split_policy"]["enum"] == ["document-disjoint", "none"]
    assert schemas["pages"]["fields"]["width"]["required"]
    assert not schemas["pages"]["fields"]["is_blank"]["required"]
    assert set(schemas["votes"]["fields"]["shown_first"]["enum"]) == {"A", "B", ""}
    board = schemas["board"]
    assert set(board) == {
        "board.json",
        "gt_overall.jsonl",
        "gt_slices.jsonl",
        "elo_overall.jsonl",
        "elo_slices.jsonl",
    }
    for schema in board.values():
        assert set(schema["fields"]) == set(schema["example"])
    for key in [
        "commitment_salt",
        "source_fingerprint",
        "seed",
        "page_id",
        "document_id",
        "snapshot_id",
    ]:
        assert key not in json.dumps(board)


@pytest.mark.parametrize(
    "args",
    [
        ["schema", "wrong"],
        ["doctor", "missing"],
        ["inspect", "missing"],
        ["init", "work"],
        ["add-output", "work"],
        ["init", "a", "--metadata", "missing.csv"],
        ["doctor", "--unknown"],
        ["init", "a", "--split-policy", "bad", "--metadata", "pages.csv"],
    ],
)
def test_cli_json_usage_and_missing_workspace(args, capsys):
    error = run_cli(capsys, *args, code=2)
    assert error["type"] in {"UsageError", "WorkspaceNotFoundError", "WorkspaceError"}


def test_cli_typed_validation_errors_and_large_file_failures(tmp_path, capsys):
    pages = tmp_path / "pages.parquet"
    out = tmp_path / "out.csv"
    ws = tmp_path / "work"
    init = ["init", ws, "--metadata", pages]
    pages.write_bytes(b"not parquet")
    assert run_cli(capsys, *init, code=1)["type"] == "SchemaValidationError"
    pq.write_table(table(PAGE, PAGE | {"page_id": "p2", "split": "test"}), pages)
    overlap = run_cli(capsys, *init, code=1)
    assert overlap["type"] == "DocumentSplitOverlapError"
    assert overlap["details"] == {"document_id": "d1", "splits": ["public_dev", "test"]}
    run_cli(capsys, *init, "--split-policy", "none")
    args = ["add-output", ws, "--run-id", "a", "--model-name", "m", "--input"]
    out.write_text("page_id,raw_text,status\np1,,failed\n")
    err = run_cli(capsys, *args, out, code=1)
    for term in ["p1", "failed", "error", "empty", "timeout", "ok", "truncated"]:
        assert term in err["message"]
    out.write_text("page_id,raw_text,status\np1,,empty\n")
    assert run_cli(capsys, *args, out)["row_count"] == 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{bad")
    assert run_cli(capsys, *args, bad, code=1)["type"] == "SchemaValidationError"
    (ws / "workspace.json").write_bytes(b"{")
    for command in ("inspect", "doctor"):
        assert run_cli(capsys, command, ws, code=1)["type"] == "SchemaValidationError"


def test_doctor_no_implicit_probe_and_no_token_leak(capsys, monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with patch("httpx.head", return_value=SimpleNamespace(status_code=200)) as head:
        assert "pyarrow" in run_cli(capsys, "doctor")["dependencies"]
        assert not list(tmp_path.iterdir())
        error = run_cli(capsys, "doctor", "hf://buckets/ns/demo", code=2)
        assert "HF_TOKEN" in error["message"]
        head.assert_not_called()
        assert (
            run_cli(capsys, "doctor", "--judge-url", "https://judge.invalid")["judge_http_status"]
            == 200
        )
        head.assert_called_once_with("https://judge.invalid", timeout=5.0)
        head.side_effect = httpx.ConnectError("secret")
        assert "secret" not in str(
            run_cli(capsys, "doctor", "--judge-url", "https://judge.invalid", code=2)
        )


def test_help_workflow_exit_legend_and_examples(capsys):
    parser = cli.build_parser()
    assert "init → add-output → audit → score | judge → share" in parser.format_help()
    for text in ("0 success", "1 validation", "2 runtime", "3 partial"):
        assert text in parser.format_help()
    for command in ["init", "add-output", "inspect", "schema", "doctor"]:
        with pytest.raises(SystemExit) as err:
            parser.parse_args([command, "--help"])
        assert err.value.code == 0
        assert f"Example: ocr-bench {command}" in capsys.readouterr().out


def test_orphaned_output_is_not_silently_overwritten(workspace, tmp_path, capsys):
    workspace.add_output("a", table(OUTPUT), model_name="a")
    (tmp_path / "outputs/a/manifest.json").unlink()
    assert "manifest.json" in run_cli(capsys, "doctor", tmp_path, code=2)["message"]
    with pytest.raises(WorkspaceError, match="Incomplete"):
        workspace.add_output("a", table(OUTPUT), model_name="a")
    workspace.add_output("a", table(OUTPUT), model_name="a", overwrite=True)
    (tmp_path / "outputs/a/outputs.parquet").unlink()
    assert "outputs.parquet" in run_cli(capsys, "doctor", tmp_path, code=2)["message"]


def test_jsonl_duplicate_keys_missing_remap_and_parquet(workspace, tmp_path, capsys):
    args = ["add-output", tmp_path, "--run-id", "demo", "--model-name", "m", "--input"]
    source = tmp_path / "out.jsonl"
    source.write_text('{"page_id":"p2","page_id":"p1","raw_text":"ok","status":"ok"}')
    assert "Duplicate JSON key" in run_cli(capsys, *args, source, code=1)["message"]
    source = tmp_path / "out.parquet"
    pq.write_table(table(OUTPUT), source)
    assert (
        "prediction"
        in run_cli(capsys, *args, source, "--text-col", "prediction", code=1)["message"]
    )
    assert run_cli(capsys, *args, source)["status_counts"] == {"ok": 1}


def test_bucket_network_failure_returns_json_without_secrets(capsys):
    with patch.object(HfApi, "bucket_info", side_effect=httpx.ConnectError("secret")):
        error = run_cli(capsys, "inspect", "hf://buckets/ns/demo", code=2)
    assert "secret" not in str(error)
    assert "ConnectError" in error["message"]
