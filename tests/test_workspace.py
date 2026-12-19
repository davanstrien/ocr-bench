"""Workspace contracts, immutable vote union and offline agent-facing CLI."""

from __future__ import annotations

import errno
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub import HfApi
from huggingface_hub import errors as hub_errors
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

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
    read_input,
    verify_salted_commitment,
)

PAGE = SCHEMAS["pages"]["example"]
PAGE2 = PAGE | {"page_id": "p2", "image_relpath": "d1/p2.png"}
RULE = SCHEMAS["rules"]["example"]
OUTPUT = SCHEMAS["outputs"]["example"]
GT = SCHEMAS["gt"]["example"]
VOTE = SCHEMAS["votes"]["example"]
EPOCH = {k: v for k, v in SCHEMAS["votes"]["epoch"]["example"].items() if k != "snapshot_id"}


def table(*rows):
    return pa.Table.from_pylist(list(rows))


def make_image(root):
    path = root / PAGE["image_relpath"]
    path.parent.mkdir(parents=True)
    Image.new("RGB", (PAGE["width"], PAGE["height"])).save(path)
    data = path.read_bytes()
    return data, PAGE | {"image_sha256": hashlib.sha256(data).hexdigest()}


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
        for write in (store.write_bytes, store.write_bytes_exclusive):
            with pytest.raises(SchemaValidationError):
                write(path, b"secret")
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

    def add(bucket_id, *, add=None, delete=None):
        assert bucket_id == "ns/demo"
        for data, key in add or ():
            files[key] = data
        for key in delete or ():
            files.pop(key, None)

    def download(bucket_id, items, *, raise_on_missing_files):
        assert bucket_id == "ns/demo" and raise_on_missing_files
        for key, local in items:
            assert "pages/images/" not in key
            if key not in files:
                raise FileNotFoundError(key)
            Path(local).write_bytes(files[key])

    def listing(bucket_id, prefix=None, *, recursive):
        assert bucket_id == "ns/demo"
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
    image, page = make_image(tmp_path)
    workspace = Workspace.create(store, table(page), images_dir=tmp_path)
    api.list_bucket_tree.reset_mock()
    workspace.add_output("a", table(OUTPUT), model_name="demo")
    assert workspace.inspect()["outputs"][0]["output_run_id"] == "a"
    assert files["shared/work/pages/images/d1/p1.png"] == image
    assert all(
        "pages/images/" not in call.kwargs["prefix"] for call in api.list_bucket_tree.call_args_list
    )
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
    a, b = PAGE | {"lang": "en"}, PAGE2 | {"lang": None}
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
        {"render_dpi": 0},
        {"render_dpi": -1},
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
        store, table(PAGE, PAGE2 | {"split": "reserve"}), split_policy="none"
    )
    assert workspace.inspect()["split_counts"] == {"public_dev": 1, "reserve": 1}


nonempty_text = st.text(min_size=1, max_size=10).filter(lambda text: bool(text.strip()))


@given(nonempty_text, st.lists(nonempty_text, unique=True, min_size=2, max_size=5))
def test_document_disjoint_rejects_all_overlaps(document, splits):
    rows = [
        PAGE | {"page_id": str(i), "image_relpath": f"{i}.jpg", "split": s, "document_id": document}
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


@pytest.mark.parametrize("layer, row", [("gt", GT), ("rules", RULE)])
def test_unpinned_layer_rejected_on_read_and_inspect(workspace, tmp_path, layer, row):
    read = workspace.read_gt if layer == "gt" else workspace.read_rules
    assert read() is None
    path = tmp_path / layer / f"{layer}.parquet"
    path.parent.mkdir()
    pq.write_table(table(row), path)
    with pytest.raises(WorkspaceError, match=f"{layer}_sha256"):
        read()
    with pytest.raises(WorkspaceError, match=f"{layer}_sha256"):
        workspace.inspect()


def test_images_lazy_gt_separate_and_inspect_allowlist(tmp_path, monkeypatch):
    src = tmp_path / "images"
    image, page = make_image(src)
    store = open_store(tmp_path / "work")
    ws = Workspace.create(store, table(page), gt=table(GT), images_dir=src)
    assert ws.read_page_image_bytes("p1") == image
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
        {"input_tokens": -1},
        {"output_tokens": -10},
        {"blocks_json": "{}"},
        {"blocks_json": "[NaN]"},
        {"blocks_json": "not-json"},
        {"gt_text": "secret"},
    ],
)
def test_invalid_outputs(workspace, changes):
    with pytest.raises(SchemaValidationError) as err:
        workspace.add_output("a", table(OUTPUT | changes), model_name="a")
    assert err.value.hint and err.value.remediation_command
    assert not workspace.store.exists("outputs/a/manifest.json")


def test_invalid_jsonl_ocr_does_not_echo_payload(tmp_path):
    source = tmp_path / "invalid.jsonl"
    source.write_text('{"page_id": "p1", "raw_text": ["PRIVATE OCR TEXT"]}')
    with pytest.raises(SchemaValidationError, match="raw_text.*p1.*string") as err:
        read_input(source, "outputs", messages=[])
    assert "PRIVATE OCR TEXT" not in str(err.value)
    assert err.value.details == {"column": "raw_text", "page_id": "p1"}


@pytest.mark.parametrize(
    ("schema", "row", "column"), [("gt", GT, "gt_text"), ("rules", RULE, "params_json")]
)
def test_invalid_private_layer_does_not_echo_payload(tmp_path, schema, row, column):
    layer = table(row | {column: ["PRIVATE PAYLOAD"]})
    with pytest.raises(SchemaValidationError, match=column) as err:
        Workspace.create(open_store(tmp_path), table(PAGE), **{schema: layer})
    assert "PRIVATE PAYLOAD" not in str(err.value)
    assert "PRIVATE PAYLOAD" not in str(err.value.details)


@pytest.mark.parametrize("run_id", ["", ".", "..", "-bad", "a/b", "a b", "a" * 129, "雪"])
def test_invalid_run_ids(workspace, run_id):
    with pytest.raises(SchemaValidationError, match="output_run_id"):
        workspace.add_output(run_id, table(OUTPUT), model_name="a")


def test_output_hash_idempotent_or_immutable(tmp_path):
    ws = Workspace.create(open_store(tmp_path), table(PAGE, PAGE2))
    second = OUTPUT | {"page_id": "p2", "status": "empty", "raw_text": ""}
    with pytest.raises(SchemaValidationError, match="producer_kind"):
        ws.add_output("a", table(OUTPUT), model_name="a", producer_kind="bad")
    with pytest.raises(SchemaValidationError, match="Duplicate"):
        ws.add_output("a", table(OUTPUT, OUTPUT), model_name="a")
    first = ws.add_output("a", table(OUTPUT, second), model_name="demo")
    assert first["status_counts"] == {"ok": 1, "empty": 1}
    assert ws.read_outputs("a").to_pylist() == [OUTPUT, second]
    with pytest.warns(UserWarning, match="identical content_sha256; skipped rewrite"):
        assert ws.add_output("a", table(second, OUTPUT), model_name="a") == first
    with pytest.raises(WorkspaceError, match="immutable") as err:
        ws.add_output("a", table(second), model_name="a")
    assert err.value.exit_code == 1 and "--run-id" in err.value.remediation_command
    assert ws.read_output_manifest("a") == first
    assert ws.read_outputs("a").to_pylist() == [OUTPUT, second]
    ws.store.write_bytes("outputs/a/manifest.json", b"{bad")
    with pytest.raises(WorkspaceError, match="immutable") as err:
        ws.add_output("a", table(OUTPUT, second), model_name="a")
    assert err.value.exit_code == 1 and "--run-id" in err.value.remediation_command
    assert ws.store.read_bytes("outputs/a/manifest.json") == b"{bad"


@pytest.mark.parametrize(
    "rows, match",
    [
        ([OUTPUT, OUTPUT], "Duplicate"),
        ([OUTPUT | {"page_id": "unknown"}], "unknown"),
        ([OUTPUT | {"raw_text": "changed"}], "content_sha256"),
        ([OUTPUT | {"status": "failed"}], "status"),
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
        {"judge_model": ""},
        {"judge_model": "   "},
        {"judge_model": "\t", "is_auto_tie": True},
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


def run_cli(capsys, *argv, code=0, as_json=True, envelope=False):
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
        if envelope:
            return payload
        assert payload["status"] == "ok" and payload["warnings"] == []
        if argv[0] in ("doctor", "schema"):
            assert payload["next_steps"] == []
        else:
            step = payload["next_steps"][0]
            assert step["command"].startswith("ocr-bench ") and step["reason"]
        return payload["data"]
    assert ("Hint: ocr-bench " in err) == (argv[0] not in ("doctor", "schema"))
    return out


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e9999"])
def test_add_output_retry_rejects_nonfinite_manifest_json(workspace, tmp_path, capsys, number):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(OUTPUT))
    args = ["add-output", tmp_path, "--run-id", "a", "--model-name", "model", "--input", source]
    manifest = run_cli(capsys, *args)
    manifest["extra"] = {"nested": ["number"]}
    data = json.dumps(manifest).replace('"number"', number).encode()
    workspace.store.write_bytes("outputs/a/manifest.json", data)
    error = run_cli(capsys, *args, code=1)
    assert "immutable" in error["message"]
    assert workspace.store.read_bytes("outputs/a/manifest.json") == data


@pytest.mark.parametrize("as_json", [True, False])
def test_cli_workflow_csv_jsonl_and_hints(tmp_path, capsys, as_json, monkeypatch):
    work = tmp_path / "demo work"
    pages = tmp_path / "pages.csv"
    gt = tmp_path / "gt.parquet"
    source = tmp_path / "outputs.jsonl"
    pages.write_text(
        "page_id,document_id,split,image_relpath,lang,is_blank\n001,012,test,a.jpg,en,false\n"
    )
    Image.new("RGB", (1, 2)).save(tmp_path / "a.jpg")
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
        rerun = run_cli(capsys, *add_args, envelope=True)
        assert rerun["data"] == added
        assert rerun["warnings"] == [
            "Output run 'test' already exists with identical content_sha256; skipped rewrite."
        ]
        assert run_cli(capsys, *add_args, "--overwrite", code=2)["type"] == "UsageError"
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
        "rules_overall.jsonl",
        "rules_slices.jsonl",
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
    pq.write_table(table(PAGE, PAGE2 | {"split": "test"}), pages)
    overlap = run_cli(capsys, *init, code=1)
    assert overlap["type"] == "DocumentSplitOverlapError"
    assert overlap["details"] == {"document_id": "d1", "splits": ["public_dev", "test"]}
    run_cli(capsys, *init, "--split-policy", "none")
    args = ["add-output", ws, "--run-id", "a", "--model-name", "m", "--input"]
    out.write_text("page_id,raw_text,status\np1,,failed\n")
    err = run_cli(capsys, *args, out, code=1)
    assert "failed" not in err["message"]
    for term in ["p1", "status", "error", "empty", "timeout", "ok", "truncated"]:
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
    assert "init → add-output → audit → score | rules | judge → share" in parser.format_help()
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
    err = run_cli(capsys, "doctor", tmp_path, code=2)
    assert "manifest.json" in err["message"]
    assert "Re-run add-output" in err["hint"]
    # Mismatched content on an orphan must still refuse (never silently overwrite).
    with pytest.raises(WorkspaceError, match="different outputs.parquet"):
        workspace.add_output("a", table(dict(OUTPUT, raw_text="Changed text")), model_name="a")
    # Exact matching content safely recovers the missing manifest.json and unbricks the workspace.
    warnings: list[str] = []
    recovered = workspace.add_output("a", table(OUTPUT), model_name="a", messages=warnings)
    assert recovered["output_run_id"] == "a"
    assert any("Recovered interrupted output run" in msg for msg in warnings)
    assert run_cli(capsys, "doctor", tmp_path)["workspace"]["outputs"][0]["output_run_id"] == "a"
    # An orphan already referenced by an existing judge epoch must refuse auto-recovery
    # (otherwise retrying with a different model_name would silently relabel past judgments).
    workspace.add_output("judged_a", table(OUTPUT), model_name="Original Model")
    workspace.write_epoch(
        "e_pin", "j", EPOCH | {"epoch_id": "e_pin", "judge_slug": "j"}, runs=["a", "judged_a"]
    )
    (tmp_path / "outputs/judged_a/manifest.json").unlink()
    with pytest.raises(WorkspaceError, match="referenced by existing judge epoch"):
        workspace.add_output("judged_a", table(OUTPUT), model_name="Relabeled Model")
    # Missing outputs.parquet remains an unrecoverable conflict.
    workspace.add_output("b", table(OUTPUT), model_name="b")
    (tmp_path / "outputs/b/outputs.parquet").unlink()
    assert "outputs.parquet" in run_cli(capsys, "doctor", tmp_path, code=2)["message"]
    with pytest.raises(WorkspaceError, match="Incomplete"):
        workspace.add_output("b", table(OUTPUT), model_name="b")


def test_probe_writable_local_and_bucket(tmp_path):
    local = open_store(tmp_path / "ws")
    local.probe_writable("judgments/e1/j/runs")
    assert list((tmp_path / "ws/judgments/e1/j/runs").iterdir()) == []
    api, files = fake_bucket()
    bucket = open_store("hf://buckets/ns/demo/work", api=api)
    bucket.probe_writable("judgments/e1/j/runs")
    assert not files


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


@pytest.mark.parametrize("fallback", [False, True])
def test_local_exclusive_write_has_exactly_one_winner(tmp_path, fallback, monkeypatch):
    store = LocalWorkspaceStore(tmp_path)
    if fallback:

        def unsupported(*args):
            raise OSError(errno.ENOTSUP, "no links")

        monkeypatch.setattr("ocr_bench.workspace.os.link", unsupported)

    def compete(data):
        try:
            store.write_bytes_exclusive("dir/shard", data)
        except WorkspaceError as exc:
            assert exc.exit_code == 1 and "already exists" in exc.message
            return None
        return data

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(compete, [bytes([i]) * 1024 for i in range(12)]))
    assert [r for r in results if r] == [store.read_bytes("dir/shard")]
    assert store.list_files("dir") == ["dir/shard"]


def test_workspace_artifacts_use_exclusive_writes(tmp_path, monkeypatch):
    def no_replace(*args):
        pytest.fail("An immutable artifact used os.replace")

    monkeypatch.setattr("ocr_bench.workspace.os.replace", no_replace)
    ws = make_epoch(tmp_path)
    ws.write_vote_shard("e1", "judge", "one", [VOTE])
    assert ws.load_epoch_votes("e1", "judge").to_pylist() == [VOTE]


def test_bucket_write_exclusive_and_no_public_bypass():
    api, files = fake_bucket()
    with pytest.raises(TypeError):
        BucketWorkspaceStore("ns/demo", api=api, allow_public=True)
    store = BucketWorkspaceStore("ns/demo", api=api)
    store.write_bytes_exclusive("artifact", b"first")
    with pytest.raises(WorkspaceError, match="already exists"):
        store.write_bytes_exclusive("artifact", b"second")
    api.bucket_info.return_value = SimpleNamespace(private=None)
    with pytest.raises(PrivacyError):
        store.read_bytes("artifact")
    assert files == {"artifact": b"first"}


@pytest.mark.parametrize("link", ["loop", "cycle", "missing"])
def test_symlink_components_and_recursive_listing_fail_closed(tmp_path, link):
    store = LocalWorkspaceStore(tmp_path)
    directory = tmp_path / "outputs/a"
    directory.mkdir(parents=True)
    (directory / "loop").symlink_to(link)
    if link == "cycle":
        (directory / "cycle").symlink_to("loop")
    for path in ("outputs/a/loop", "outputs/a/loop/file"):
        for method in (store.exists, store.read_bytes, store.list_files):
            with pytest.raises(SchemaValidationError, match="Symlinks"):
                method(path)
        for write in (store.write_bytes, store.write_bytes_exclusive):
            with pytest.raises(SchemaValidationError, match="Symlinks"):
                write(path, b"no")
    with pytest.raises(SchemaValidationError, match="Symlinks"):
        store.list_files("outputs")
    assert (directory / "loop").is_symlink()


@pytest.mark.parametrize("image", ["d1/p1.png", "D1/p1.png", "d1/P1.PNG"])
def test_case_insensitive_image_aliases_refused_before_io(tmp_path, image):
    pages = table(PAGE, PAGE2 | {"image_relpath": image})
    with pytest.raises(SchemaValidationError, match="image_relpath"):
        Workspace.create(open_store(tmp_path), pages, images_dir=tmp_path / "missing")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_init_images_dir_derivation_verification_and_next_step(tmp_path, capsys, suffix):
    image, page = make_image(tmp_path)
    work = tmp_path / "my work"
    metadata = tmp_path / f"meta.{suffix}"
    minimal = table(page).drop_columns(["image_sha256", "width", "height"])
    if suffix == "csv":
        metadata.write_text("page_id,document_id,split,image_relpath\np1,d1,public_dev,d1/p1.png\n")
    else:
        pq.write_table(minimal, metadata)
    args = ["init", work, "--metadata", metadata]
    assert run_cli(capsys, *args, code=1)["type"] == "SchemaValidationError"
    payload = run_cli(capsys, *args, "--images-dir", tmp_path, envelope=True)
    assert payload["next_steps"][0]["command"] == (
        f"ocr-bench add-output '{work}' --run-id <run-id> --model-name <model-name> "
        "--input <path> --json"
    )
    ws = Workspace(open_store(work))
    assert ws.read_pages().to_pylist() == [page]
    assert ws.read_page_image_bytes("p1") == image
    (work / "pages/images/d1/p1.png").write_bytes(b"tampered")
    with pytest.raises(WorkspaceError, match="image_sha256"):
        ws.read_page_image_bytes("p1")


@pytest.mark.parametrize("name,value", [("image_sha256", "0" * 64), ("width", 42), ("height", 1)])
def test_init_images_dir_rejects_mismatched_metadata(tmp_path, name, value):
    _, page = make_image(tmp_path)
    with pytest.raises(SchemaValidationError, match=name):
        Workspace.create(
            open_store(tmp_path / "work"), table(page | {name: value}), images_dir=tmp_path
        )
    assert not (tmp_path / "work").exists()


def test_epoch_pins_output_digests_and_checks_on_write_and_load(tmp_path):
    ws = make_epoch(tmp_path)
    digests = {run: ws.read_output_manifest(run)["content_sha256"] for run in "abc"}
    assert ws.read_epoch("e1", "judge")["output_digests"] == digests
    ws.write_vote_shard("e1", "judge", "original", [VOTE])
    ws.add_output("late", table(OUTPUT), model_name="new")
    with pytest.raises(SchemaValidationError, match="output_digests"):
        ws.write_vote_shard("e1", "judge", "late", [VOTE | {"output_run_b": "late"}])
    with pytest.raises(SchemaValidationError, match="output_digests"):
        ws.write_epoch("e2", "judge", EPOCH | {"epoch_id": "e2", "output_digests": {"a": "0" * 64}})
    for file in ("manifest.json", "outputs.parquet"):
        path = tmp_path / "outputs/b" / file
        original = path.read_bytes()
        path.unlink()
        with pytest.raises(SchemaValidationError, match="Unknown"):
            ws.load_epoch_votes("e1", "judge")
        with pytest.raises(SchemaValidationError, match="Unknown"):
            ws.write_vote_shard("e1", "judge", "new", [VOTE])
        path.write_bytes(original)
    manifest = ws.read_output_manifest("a") | {"content_sha256": "f" * 64}
    ws.store.write_bytes("outputs/a/manifest.json", json.dumps(manifest).encode())
    with pytest.raises(SchemaValidationError, match="output_digests"):
        ws.load_epoch_votes("e1", "judge")
    with pytest.raises(SchemaValidationError, match="output_digests"):
        ws.write_vote_shard("e1", "judge", "new", [VOTE])
    assert not ws.store.exists("judgments/e1/judge/runs/new.parquet")


@pytest.mark.parametrize("run, rows", [("a", [VOTE]), ("c", [VOTE]), ("c", [])])
def test_epoch_rechecks_every_pinned_output_parquet_on_write_and_load(tmp_path, run, rows):
    ws = make_epoch(tmp_path)
    if rows:
        ws.write_vote_shard("e1", "judge", "original", rows)
    path = tmp_path / "outputs" / run / "outputs.parquet"
    pq.write_table(table(OUTPUT | {"raw_text": "changed"}), path)
    with pytest.raises(SchemaValidationError, match="content_sha256"):
        ws.load_epoch_votes("e1", "judge")
    with pytest.raises(SchemaValidationError, match="content_sha256"):
        ws.write_vote_shard("e1", "judge", "new", rows)
    assert not ws.store.exists("judgments/e1/judge/runs/new.parquet")


def test_load_epoch_votes_only_unions_direct_slug_children(tmp_path):
    ws = make_epoch(tmp_path)
    ws.write_vote_shard("e1", "judge", "first", [VOTE])
    for name in ("archive/old.parquet", "folder/nested/x.parquet", "-bad.parquet", ".parquet"):
        ws.store.write_bytes(f"judgments/e1/judge/runs/{name}", b"not a shard")
    assert ws.load_epoch_votes("e1", "judge").to_pylist() == [VOTE]
    auto = VOTE | {"judge_model": "", "is_auto_tie": True, "winner": "tie"}
    assert canonicalize_vote_row(auto) == auto


def test_salt_redacted_by_value_in_workspace_reports_and_errors(workspace, tmp_path, capsys):
    config = json.loads(workspace.store.read_bytes("workspace.json"))
    salt = config["commitment_salt"]
    with pytest.raises(SchemaValidationError) as err:
        workspace.read_page_image_bytes(f"unknown-{salt}")
    assert salt not in str(err.value) + str(err.value.details)
    config.update(created_at=f"prefix-{salt}", active_epoch_id=f"x{salt}")
    workspace.store.write_bytes("workspace.json", json.dumps(config).encode())
    workspace.add_output("a", table(OUTPUT), model_name=f"model-{salt}")
    assert salt not in json.dumps(Workspace(workspace.store).inspect())
    for command in ("inspect", "doctor"):
        assert salt not in json.dumps(run_cli(capsys, command, tmp_path))
        assert salt not in run_cli(capsys, command, tmp_path, as_json=False)
    config.update(active_epoch_id=f"invalid/{salt}")
    workspace.store.write_bytes("workspace.json", json.dumps(config).encode())
    for command in ("inspect", "doctor"):
        error = run_cli(capsys, command, tmp_path, code=1)
        assert salt not in json.dumps(error)
        assert "[REDACTED]" in error["details"]["active_epoch_id"]
        with (
            patch.object(sys, "argv", ["ocr-bench", command, str(tmp_path)]),
            pytest.raises(SystemExit),
        ):
            cli.main()
        assert salt not in capsys.readouterr().err


@pytest.mark.parametrize(
    "error",
    [hub_errors.XetAuthorizationError, hub_errors.XetRefreshTokenError, hub_errors.HfHubHTTPError],
)
def test_bucket_authorization_errors_stay_in_json_without_tokens(capsys, error):
    kwargs = (
        {"response": httpx.Response(403, request=httpx.Request("GET", "https://invalid"))}
        if error is hub_errors.HfHubHTTPError
        else {}
    )
    with patch.object(HfApi, "bucket_info", side_effect=error("secret token", **kwargs)):
        result = run_cli(capsys, "inspect", "hf://buckets/ns/demo", code=2)
    assert result["type"] == "WorkspaceError"
    assert error.__name__ in result["message"] and "secret token" not in str(result)


def test_arrow_overflow_stays_in_json_on_init_and_output(tmp_path, capsys, workspace):
    source = tmp_path / "overflow.parquet"
    invalid = pa.array([2**63 - 1], type=pa.timestamp("us"))
    pq.write_table(table(PAGE).append_column("render_dpi", invalid), source)
    error = run_cli(capsys, "init", tmp_path / "new", "--metadata", source, code=1)
    assert error["type"] == "SchemaValidationError"
    pq.write_table(table(OUTPUT).append_column("input_tokens", invalid), source)
    error = run_cli(
        capsys,
        "add-output",
        tmp_path,
        "--run-id",
        "r",
        "--model-name",
        "m",
        "--input",
        source,
        code=1,
    )
    assert error["type"] == "SchemaValidationError"


@pytest.mark.parametrize(
    "uri",
    [
        "hf://buckets/",
        "hf://buckets/ns",
        "hf://buckets/ns/demo/../other",
        "hf://buckets/ns/demo//",
        "hf://buckets/ns/demo//prefix",
    ],
)
def test_cli_bad_bucket_uri_is_usage_error(uri, capsys):
    assert run_cli(capsys, "inspect", uri, code=2)["type"] == "WorkspaceError"


@pytest.mark.parametrize("args", [[""], ["--judge-url", ""]])
def test_doctor_rejects_explicit_empty_values(capsys, args):
    assert run_cli(capsys, "doctor", *args, code=2)["type"] == "WorkspaceError"


@pytest.mark.parametrize("status", [401, 500])
def test_doctor_distinguishes_reachable_from_usable(capsys, status):
    with patch("httpx.head", return_value=SimpleNamespace(status_code=status)):
        result = run_cli(capsys, "doctor", "--judge-url", "https://judge.invalid", code=2)
        assert result["details"] == {
            "reachable": True,
            "usable": False,
            "judge_http_status": status,
        }
    with (
        patch("httpx.head", return_value=SimpleNamespace(status_code=405)),
        patch("httpx.get", return_value=SimpleNamespace(status_code=200)) as get,
    ):
        result = run_cli(capsys, "doctor", "--judge-url", "https://judge.invalid")
        get.assert_called_once_with("https://judge.invalid/models", timeout=5.0)
        assert result["reachable"] and result["usable"]


def test_global_json_success_and_argparse_failures(workspace, tmp_path, capsys):
    for args, code in [
        (["inspect", str(tmp_path)], 0),
        (["inspect"], 2),
        (["inspect", str(tmp_path), "--bad"], 2),
        (["wrong"], 2),
        ([], 2),
    ]:
        with patch.object(sys, "argv", ["ocr-bench", "--json", *args]):
            if code:
                with pytest.raises(SystemExit) as err:
                    cli.main()
                assert err.value.code == code
            else:
                cli.main()
        out, err_text = capsys.readouterr()
        assert not err_text
        payload = json.loads(out)
        assert payload["ok"] is (not code)
        if code:
            assert payload["error"]["type"] == "UsageError"
        else:
            assert payload["data"]["snapshot_id"] == workspace.snapshot_id


def test_add_output_saturate_shards_blocks_and_status_inference(tmp_path, capsys):
    pages = [PAGE | {"page_id": str(i), "image_relpath": f"{i}.png"} for i in range(5)]
    work = tmp_path / "work"
    ws = Workspace.create(open_store(work), table(*pages))
    directory = tmp_path / "saturate"
    directory.mkdir()
    blocks = [{"label": "body", "text": "hello"}]
    pq.write_table(
        pa.table(
            {
                "id": ["0", "1"],
                "markdown": ["hello", "[OCR ERROR]"],
                "layout_blocks": [blocks, None],
                "image": [b"not needed", b"not needed"],
                "finish_reason": [None, "length"],
            }
        ),
        directory / "part-000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "page_id": ["2", "3", "4"],
                "text": ["", "fragment", "  "],
                "error": ["boom", "", None],
                "finish_reason": ["length", "length", None],
            }
        ),
        directory / "second.parquet",
    )
    args = ["add-output", work, "--run-id", "ocr", "--model-name", "m", "--input", directory]
    with patch.object(
        pq.ParquetFile, "iter_batches", autospec=True, side_effect=pq.ParquetFile.iter_batches
    ) as stream:
        result = run_cli(capsys, *args, envelope=True)
    assert stream.call_count == 2 and "image" not in stream.call_args_list[0].kwargs["columns"]
    assert len(result["warnings"]) == 1 and "inferred status" in result["warnings"][0]
    assert result["data"]["status_counts"] == {"ok": 1, "error": 2, "truncated": 1, "empty": 1}
    rows = ws.read_outputs("ocr").to_pylist()
    assert [row["status"] for row in rows] == ["ok", "error", "error", "truncated", "empty"]
    assert json.loads(rows[0]["blocks_json"]) == blocks
    assert all(row["blocks_json"] is None for row in rows[1:])
    assert "error" not in rows[0] and "image" not in rows[0]
    with pytest.raises(SchemaValidationError, match="No Parquet"):
        read_input(work, "outputs")


@pytest.mark.parametrize("suffix", ["csv", "jsonl", "parquet"])
def test_output_aliases_single_file_and_explicit_status(workspace, tmp_path, suffix):
    source = tmp_path / f"output.{suffix}"
    row = {"id": "p1", "markdown": "", "layout_blocks": {"kind": "heading"}}
    if suffix == "csv":
        source.write_text("id,markdown,layout_blocks\np1,,[]\n")
    elif suffix == "jsonl":
        source.write_text(json.dumps(row))
    else:
        pq.write_table(table(row), source)
    with pytest.warns(UserWarning, match="inferred status"):
        outputs = read_input(source, "outputs")
    workspace.add_output("one", outputs, model_name="m")
    stored = workspace.read_outputs("one").to_pylist()[0]
    assert stored["status"] == "empty"
    assert json.loads(stored["blocks_json"]) == ([] if suffix == "csv" else [row["layout_blocks"]])
    explicit = table(
        OUTPUT | {"error": "not empty", "finish_reason": "length", "blocks_json": None}
    )
    assert workspace.add_output("two", explicit, model_name="m")["status_counts"] == {"ok": 1}


@given(st.sampled_from(["ok", "error", "empty", "truncated"]), st.booleans())
def test_output_inference_respects_explicit_status(status, explicit):
    raw = {"ok": "Hello", "error": "[OCR ERROR]", "empty": "  ", "truncated": "cut"}[status]
    row = {
        "page_id": "p1",
        "raw_text": raw,
        "finish_reason": "length" if status == "truncated" else None,
    }
    if explicit:
        row["status"] = "timeout"
    with TemporaryDirectory() as root:
        workspace = Workspace.create(open_store(root), table(PAGE))
        messages = []
        manifest = workspace.add_output("one", table(row), model_name="m", messages=messages)
        assert manifest["status_counts"] == {("timeout" if explicit else status): 1}
        assert bool(messages) is not explicit


@pytest.mark.parametrize("suffix", ["csv", "jsonl", "parquet"])
def test_init_rules_contract_hashes_and_privacy(tmp_path, capsys, suffix):
    import csv

    metadata, gt = tmp_path / "pages.parquet", tmp_path / "gt.parquet"
    pq.write_table(table(PAGE), metadata)
    pq.write_table(table(GT), gt)
    rules = tmp_path / f"rules.{suffix}"
    second = RULE | {"rule_id": "r2", "page_id": "*", "rule_type": "absent", "severity": "soft"}
    rows = [RULE, second, RULE | {"rule_id": "r3"}]
    if suffix == "csv":
        with rules.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(RULE))
            writer.writeheader()
            writer.writerows(rows)
    elif suffix == "jsonl":
        rules.write_text("\n".join(map(json.dumps, rows)))
    else:
        pq.write_table(table(*rows), rules)
    work = tmp_path / "work"
    report = run_cli(capsys, "init", work, "--metadata", metadata, "--gt", gt, "--rules", rules)
    assert report["rules_rows"] == 3 and "Hello" not in str(report)
    assert run_cli(capsys, "schema", "rules")["rules"] == SCHEMAS["rules"]
    ws = Workspace(open_store(work))
    assert ws.read_rules().to_pylist() == rows
    config = json.loads(ws.store.read_bytes("workspace.json"))
    for name in ("rules", "gt"):
        path = f"{name}/{name}.parquet"
        original = ws.store.read_bytes(path)
        assert config[name + "_sha256"] == hashlib.sha256(original).hexdigest()
        ws.store.write_bytes(path, b"changed")
        with pytest.raises(SchemaValidationError, match=name + "_sha256"):
            ws.inspect()
        ws.store.write_bytes(path, original)


@pytest.mark.parametrize(
    "change",
    [
        {"page_id": "unknown"},
        {"rule_id": " "},
        {"rule_id": "r1"},
        {"rule_type": "unsafe"},
        {"category": " "},
        {"severity": "high"},
        {"params_json": "[1]"},
        {"params_json": "{bad"},
        {"params_json": json.dumps({"regex": True, "pattern": "["})},
        {"params_json": json.dumps({"regex": True, "pattern": "X" * 501})},
        {"params_json": json.dumps({"regex": "true", "pattern": "X"})},
        {"rule_type": "order", "params_json": json.dumps({"before": "abc"})},
        {
            "rule_type": "max_occurrences",
            "params_json": json.dumps({"pattern": "a", "max_count": -1}),
        },
        {"rule_type": "length_range", "params_json": json.dumps({"min_chars": 5, "max_chars": 0})},
    ],
)
def test_private_rules_validation(tmp_path, change):
    invalid = RULE | {"rule_id": "other"} | change
    with pytest.raises(SchemaValidationError):
        Workspace.create(open_store(tmp_path), table(PAGE), rules=table(RULE, invalid))
    assert not list(tmp_path.iterdir())


def test_rule_types_and_default_hard_severity(tmp_path):
    params = {
        "present": {"regex": True, "pattern": "a" * 500},
        "absent": {"pattern": "b"},
        "order": {"before": "first", "after": "second"},
        "max_occurrences": {"pattern": "one"},
        "blank_expect_empty": {},
        "length_range": {"min_chars": 1, "max_chars": 10},
    }
    rows = [
        RULE | {"rule_id": kind, "rule_type": kind, "params_json": json.dumps(obj)}
        for kind, obj in params.items()
    ]
    rules = table(*rows).drop_columns(["severity"])
    ws = Workspace.create(open_store(tmp_path), table(PAGE), rules=rules)
    assert ws.read_rules().to_pylist() == rows


def test_human_inspect_prints_full_sibling_names(workspace, tmp_path, capsys):
    models = ["lighton3_08b", "lighton3_4b"]
    for name in models:
        workspace.add_output(name, table(OUTPUT), model_name=name)
    text = run_cli(capsys, "inspect", tmp_path, as_json=False)
    assert all(f'{name}: "{name}"' in text for name in models)
    assert len(text.splitlines()) <= 7


@pytest.mark.parametrize("path", ["pages/images", ".../p.png", "%2e%2e/x.png", "~x/p.png"])
def test_allowed_image_relpaths_with_verified_png_bytes(tmp_path, path):
    source = tmp_path / "src"
    target = source / path
    target.parent.mkdir(parents=True)
    Image.new("RGB", (1, 2)).save(target, format="PNG")
    metadata = table(PAGE | {"image_relpath": path}).drop_columns(
        ["image_sha256", "width", "height"]
    )
    ws = Workspace.create(open_store(tmp_path / "work"), metadata, images_dir=source)
    assert ws.read_page_image_bytes("p1") == target.read_bytes()


def test_immutable_output_rejects_mismatched_snapshot_and_removed_overwrite(workspace):
    original = workspace.add_output("a", table(OUTPUT), model_name="m")
    manifest = json.dumps(original | {"snapshot_id": "f" * 64}).encode()
    workspace.store.write_bytes("outputs/a/manifest.json", manifest)
    with pytest.raises(WorkspaceError, match="immutable") as err:
        workspace.add_output("a", table(OUTPUT), model_name="m")
    assert err.value.exit_code == 1 and "--run-id" in err.value.remediation_command
    with pytest.raises(TypeError, match="overwrite"):
        workspace.add_output("a", table(OUTPUT), model_name="m", overwrite=True)
    assert workspace.store.read_bytes("outputs/a/manifest.json") == manifest


def test_output_alias_precedence_and_native_list_blocks(workspace):
    row = OUTPUT | {"id": "other", "markdown": "fallback", "blocks_json": [{"type": "title"}]}
    workspace.add_output("a", table(row), model_name="model")
    assert workspace.read_outputs("a").to_pylist() == [
        OUTPUT | {"blocks_json": '[{"type":"title"}]'}
    ]
