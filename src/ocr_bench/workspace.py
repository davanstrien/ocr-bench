"""Private OCR workspaces. Only explicit image requests touch the image layer."""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
import re
import secrets
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError

from ocr_bench.agent_io import (
    COMMITMENT_SCHEME,
    EXIT_RUNTIME_OR_USAGE,
    OUTPUT_STATUSES,
    SCHEMAS,
    SPLIT_POLICIES,
    DocumentSplitOverlapError,
    PrivacyError,
    SchemaValidationError,
    ShardConflictError,
    WorkspaceError,
    WorkspaceNotFoundError,
)

Row = dict[str, Any]
_PAGES = "pages/metadata.parquet"
_GT = "gt/gt.parquet"
_BUCKET = "hf://buckets/"
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_HEX = re.compile(r"[0-9a-f]{64}")


class WorkspaceStore(Protocol):
    def prepare(self) -> None: ...
    def exists(self, path: str) -> bool: ...
    def read_bytes(self, path: str) -> bytes: ...
    def write_bytes(self, path: str, data: bytes) -> None: ...
    def list_files(self, prefix: str) -> list[str]: ...


def _safe_relpath(path: str) -> str:
    if (
        not isinstance(path, str)
        or "\\" in path
        or "\0" in path
        or PureWindowsPath(path).drive
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise SchemaValidationError(
            f"Unsafe relative path: {path!r}",
            hint="Use a relative path with no empty, '.' or '..' segments.",
        )
    return path


class LocalWorkspaceStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def prepare(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, path: str) -> Path:
        target = self.root / _safe_relpath(path)
        if target.resolve() != target:
            raise SchemaValidationError(f"Symlinks are not allowed in workspace path {path!r}")
        return target

    def exists(self, path: str) -> bool:
        return self._path(path).is_file()

    def read_bytes(self, path: str) -> bytes:
        try:
            return self._path(path).read_bytes()
        except FileNotFoundError as exc:
            raise WorkspaceNotFoundError(f"Missing workspace file: {path}") from exc

    def write_bytes(self, path: str, data: bytes) -> None:
        target = self._path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            try:
                tmp.write(data)
                tmp.close()
                os.replace(tmp.name, target)
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    def list_files(self, prefix: str) -> list[str]:
        return sorted(
            p.relative_to(self.root).as_posix()
            for p in self._path(prefix).rglob("*")
            if p.is_file()
        )


class BucketWorkspaceStore:
    def __init__(
        self,
        bucket_id: str,
        prefix: str = "",
        *,
        api: HfApi | None = None,
        private: bool = True,
        allow_public: bool = False,
    ) -> None:
        if not private:
            raise PrivacyError("Workspace bucket creation requires private=True.")
        if len(_safe_relpath(bucket_id).split("/")) != 2:
            raise SchemaValidationError(f"Expected namespace/bucket, got {bucket_id!r}")
        self.bucket_id = bucket_id
        self.prefix = _safe_relpath(prefix) + "/" if prefix else ""
        self.api = api or HfApi()
        if not hasattr(self.api, "bucket_info"):
            raise WorkspaceError(
                "This huggingface-hub version does not support buckets.",
                hint="Install huggingface-hub with bucket support (tested on 1.5.0).",
                remediation_command="ocr-bench doctor --json",
                exit_code=EXIT_RUNTIME_OR_USAGE,
            )
        self.allow_public = allow_public
        self._checked = False

    def _check_visibility(self) -> None:
        # Local workspaces and legacy commands also support pre-bucket Hub clients.
        from huggingface_hub.errors import BucketNotFoundError

        try:
            info = self.api.bucket_info(self.bucket_id)
        except BucketNotFoundError as exc:
            raise WorkspaceNotFoundError(f"Bucket not found: {self.bucket_id}") from exc
        if info.private is not True and not self.allow_public:
            raise PrivacyError(
                f"Refusing non-private bucket {self.bucket_id!r}",
                hint="Use a private bucket for workspace data.",
                remediation_command="ocr-bench init --help",
            )
        self._checked = True

    def prepare(self) -> None:
        self.api.create_bucket(self.bucket_id, private=True, exist_ok=True)
        self._check_visibility()

    def _key(self, path: str) -> str:
        key = self.prefix + _safe_relpath(path)
        if not self._checked:
            self._check_visibility()
        return key

    def exists(self, path: str) -> bool:
        key = self._key(path)
        parent = key.rpartition("/")[0]
        try:
            entries = self.api.list_bucket_tree(
                self.bucket_id, prefix=parent + "/" if parent else None, recursive=False
            )
            return any(entry.path == key and entry.type == "file" for entry in entries)
        except EntryNotFoundError:
            return False

    def list_files(self, prefix: str) -> list[str]:
        key = self._key(prefix) + "/"
        try:
            entries = self.api.list_bucket_tree(self.bucket_id, prefix=key, recursive=True)
            return sorted(
                _safe_relpath(entry.path.removeprefix(self.prefix))
                for entry in entries
                if entry.type == "file" and entry.path.startswith(key)
            )
        except EntryNotFoundError:
            return []

    def read_bytes(self, path: str) -> bytes:
        key = self._key(path)
        with TemporaryDirectory() as tmp:
            local = Path(tmp) / "data"
            try:
                self.api.download_bucket_files(
                    self.bucket_id, [(key, local)], raise_on_missing_files=True
                )
                return local.read_bytes()
            except (EntryNotFoundError, FileNotFoundError) as exc:
                raise WorkspaceNotFoundError(f"Missing workspace file: {path}") from exc

    def write_bytes(self, path: str, data: bytes) -> None:
        key = self.prefix + _safe_relpath(path)
        self._check_visibility()
        self.api.batch_bucket_files(self.bucket_id, add=[(data, key)])


def open_store(uri_or_path: str | Path, *, api: HfApi | None = None) -> WorkspaceStore:
    uri = str(uri_or_path)
    if uri.startswith(_BUCKET):
        parts = uri.removeprefix(_BUCKET).removesuffix("/").split("/", 2)
        return BucketWorkspaceStore(
            "/".join(parts[:2]), parts[2] if len(parts) == 3 else "", api=api
        )
    if "://" in uri or not uri.strip():
        raise WorkspaceError(
            f"Expected a path or hf://buckets/namespace/bucket URI, got {uri!r}",
            exit_code=EXIT_RUNTIME_OR_USAGE,
        )
    return LocalWorkspaceStore(Path(uri))


def compute_salted_commitment(salt: str, manifest_bytes: bytes) -> str:
    return hashlib.sha256(f"ocr-bench-commitment-v1:{salt}:".encode() + manifest_bytes).hexdigest()


def verify_salted_commitment(salt: str, manifest_bytes: bytes, commitment: str) -> bool:
    expected = compute_salted_commitment(salt, manifest_bytes)
    return hmac.compare_digest(expected.encode(), commitment.encode())


def _json_bytes(value: object) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError("Expected JSON-compatible values.") from exc


def _canonical_rows(table: pa.Table) -> bytes:
    return _json_bytes(sorted(table.to_pylist(), key=lambda row: row["page_id"]))


def canonical_page_manifest_bytes(pages_table: pa.Table) -> bytes:
    return _canonical_rows(
        pages_table.drop_columns(
            [name for name in ("render_dpi", "is_blank") if name in pages_table.column_names]
        )
    )


def _invalid(schema: str, message: str, **details: Any) -> SchemaValidationError:
    return SchemaValidationError(
        message,
        details=details,
        hint=f"Check the {schema} schema and IDs.",
        remediation_command=f"ocr-bench schema {schema} --json",
    )


def _slug(name: str, value: str) -> str:
    if not isinstance(value, str) or not _SLUG.fullmatch(value):
        raise SchemaValidationError(
            f"Invalid {name} {value!r}; expected ^{_SLUG.pattern}$", details={name: str(value)}
        )
    return value


def _fields(schema: str, slices: Sequence[str] = ()) -> Row:
    fields = SCHEMAS[schema]["fields"].copy()
    for column in slices:
        if not isinstance(column, str) or not column.strip() or column in fields:
            raise _invalid(schema, f"Invalid or duplicate slice column {column!r}")
        fields[column] = SCHEMAS["pages"]["slice_columns"]
    return fields


_TYPES = {"string": str, "int64": int, "bool": bool, "object": dict, "list[string]": list}
_ARROW = {"string": pa.string(), "int64": pa.int64(), "bool": pa.bool_()}


def _check_columns(schema: str, names: Sequence[str], fields: Row) -> None:
    for name in names:
        if name not in fields or names.count(name) != 1:
            raise _invalid(schema, f"Unknown or duplicate {schema} column {name!r}")
    for name, field in fields.items():
        if field["required"] and name not in names:
            raise _invalid(schema, f"Missing required {schema} column {name!r}", column=name)


def _check_row(schema: str, row: Row, fields: Row) -> None:
    for name, field in fields.items():
        value = row.get(name)
        if value is None and field["nullable"]:
            continue
        kind = field["type"]
        expected = kind
        valid = type(value) is _TYPES[kind]
        if "enum" in field:
            valid = value in field["enum"]
            expected = "one of: " + ", ".join(repr(item) for item in field["enum"])
        elif valid and isinstance(value, list):
            valid = all(isinstance(item, str) and item.strip() for item in value)
        elif valid and type(value) is int:
            valid = -(2**63) <= value < 2**63
            if name in ("width", "height"):
                valid = valid and value > 0
                expected = "positive int64"
        elif (
            valid
            and isinstance(value, str)
            and not field["nullable"]
            and name
            not in (
                "gt_text",
                "raw_text",
                "reason",
                "judge_model",
            )
        ):
            valid = bool(value.strip())
            expected = "non-empty string"
        if not valid:
            page = f" on page_id {row['page_id']!r}" if "page_id" in row else ""
            raise _invalid(
                schema,
                f"Invalid {name} {value!r}{page}; expected {expected}",
                column=name,
                **({"page_id": str(row["page_id"])} if "page_id" in row else {}),
            )


def _table(schema: str, rows: list[Row], fields: Row, columns: Sequence[str]) -> pa.Table:
    arrow_schema = pa.schema(
        [
            pa.field(name, _ARROW[field["type"]], nullable=field["nullable"])
            for name, field in fields.items()
            if name in columns
        ]
    )
    try:
        return pa.Table.from_pylist(rows, schema=arrow_schema)
    except (pa.ArrowException, ValueError, OverflowError, TypeError) as exc:
        raise _invalid(schema, f"Invalid {schema} table: {exc}") from exc


def _validate_table(
    schema: str,
    table: pa.Table,
    *,
    slices: Sequence[str] = (),
    split_policy: str = "document-disjoint",
    page_ids: set[str] | None = None,
) -> pa.Table:
    fields = _fields(schema, slices)
    _check_columns(schema, table.column_names, fields)
    seen: set[str] = set()
    splits: dict[str, set[str]] = {}
    rows = table.to_pylist()
    for row in rows:
        _check_row(schema, row, fields)
        page = row["page_id"]
        if page in seen:
            raise _invalid(schema, f"Duplicate page_id {page!r} in {schema}", page_id=page)
        if page_ids is not None and page not in page_ids:
            raise _invalid(schema, f"Unknown page_id {page!r} in {schema}", page_id=page)
        seen.add(page)
        if schema == "pages":
            image = row["image_relpath"]
            try:
                if image.startswith("pages/images/"):
                    raise SchemaValidationError("Redundant image prefix")
                _safe_relpath(image)
            except SchemaValidationError as exc:
                raise _invalid(
                    schema,
                    f"Unsafe image_relpath {image!r} on page_id {page!r}; "
                    "expected a path relative to pages/images/",
                    page_id=page,
                ) from exc
            splits.setdefault(row["document_id"], set()).add(row["split"])
    if split_policy == "document-disjoint":
        for doc, values in splits.items():
            if len(values) > 1:
                raise DocumentSplitOverlapError(
                    f"document_id {doc!r} appears in multiple splits: {sorted(values)}",
                    hint="Use exactly one split per document_id under document-disjoint.",
                    remediation_command="ocr-bench schema pages --json",
                    details={"document_id": doc, "splits": sorted(values)},
                )
    return _table(schema, rows, fields, table.column_names)


def _decode_object(data: bytes, source: str) -> Row:
    def unique_keys(pairs: list[tuple[str, Any]]) -> Row:
        obj: Row = {}
        for key, value in pairs:
            if key in obj:
                raise SchemaValidationError(f"Duplicate JSON key {key!r} in {source}")
            obj[key] = value
        return obj

    try:
        obj = json.loads(data, object_pairs_hook=unique_keys)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise SchemaValidationError(f"Invalid JSON in {source}") from exc
    if not isinstance(obj, dict):
        raise SchemaValidationError(f"Expected a JSON object in {source}")
    return obj


def _read_parquet(data: bytes, source: str) -> pa.Table:
    try:
        return pq.ParquetFile(pa.BufferReader(data)).read()
    except (pa.ArrowException, OSError, ValueError) as exc:
        raise SchemaValidationError(f"Invalid Parquet file: {source}") from exc


def _parquet(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return sink.getvalue().to_pybytes()


def read_input(
    path: Path, schema: str, *, slices: Sequence[str] = (), rename: dict[str, str] | None = None
) -> pa.Table:
    """Read CLI input without inferring numeric-looking IDs or losing empty OCR strings."""
    fields = _fields(schema, slices)
    aliases = rename or {}

    def input_columns(names: list[str]) -> list[str]:
        for source in aliases:
            if source not in names:
                raise _invalid(schema, f"Missing input column {source!r} in {path}", column=source)
        columns = [aliases.get(name, name) for name in names]
        _check_columns(schema, columns, fields)
        return columns

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        table = _read_parquet(path.read_bytes(), str(path))
        return table.rename_columns(input_columns(table.column_names))
    rows: list[Row] = []
    columns: list[str] = []
    if suffix == ".jsonl" and schema == "outputs":
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                obj = _decode_object(line, f"{path}:{number}")
                names = input_columns(list(obj))
                row = dict(zip(names, obj.values(), strict=True))
                _check_row(schema, row, fields)
                columns.extend(name for name in names if name not in columns)
                rows.append(row)
    elif suffix == ".csv":
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, strict=True)
                columns = input_columns(next(reader, []))
                for values in reader:
                    if not values:
                        continue
                    if len(values) != len(columns):
                        raise _invalid(schema, f"Wrong column count at {path}:{reader.line_num}")
                    row: Row = dict(zip(columns, values, strict=True))
                    for name, value in row.items():
                        field = fields[name]
                        if field["nullable"] and value == "":
                            row[name] = None
                        elif field["type"] == "int64" and re.fullmatch(r"[+-]?\d{1,20}", value):
                            row[name] = int(value)
                        elif field["type"] == "bool" and value.lower() in ("true", "false"):
                            row[name] = value.lower() == "true"
                    _check_row(schema, row, fields)
                    rows.append(row)
        except (csv.Error, UnicodeError) as exc:
            raise _invalid(schema, f"Invalid CSV in {path}: {exc}") from exc
    else:
        raise WorkspaceError(
            f"Unsupported {schema} input format: {path}",
            hint="Use .parquet or .csv (.jsonl also supported for outputs).",
            exit_code=EXIT_RUNTIME_OR_USAGE,
        )
    _check_columns(schema, columns, fields)
    return _table(schema, rows, fields, columns)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _validate_config(config: Row) -> None:
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise SchemaValidationError("Expected workspace.json schema_version 1.")
    for name in ("snapshot_id", "commitment_salt", "salted_commitment"):
        if not isinstance(config.get(name), str) or not _HEX.fullmatch(config[name]):
            raise SchemaValidationError(
                f"Invalid workspace.json {name}; expected 64 hex characters."
            )
    if config.get("commitment_scheme") != COMMITMENT_SCHEME:
        raise SchemaValidationError(f"Expected commitment_scheme {COMMITMENT_SCHEME}")
    if config.get("split_policy") not in SPLIT_POLICIES:
        raise _invalid("pages", f"Invalid split_policy; expected one of {SPLIT_POLICIES}")
    if not isinstance(config.get("slice_columns"), list):
        raise _invalid("pages", "Expected slice_columns list")
    _fields("pages", config["slice_columns"])
    if not isinstance(config.get("created_at"), str) or "active_epoch_id" not in config:
        raise SchemaValidationError("Expected created_at and active_epoch_id in workspace.json")
    if config["active_epoch_id"] is not None:
        _slug("active_epoch_id", config["active_epoch_id"])


def _output_summary(table: pa.Table) -> Row:
    return {
        "content_sha256": hashlib.sha256(_canonical_rows(table)).hexdigest(),
        "row_count": len(table),
        "status_counts": dict(Counter(table["status"].to_pylist())),
    }


def _validate_manifest(manifest: Row, run_id: str, snapshot_id: str) -> None:
    fields = SCHEMAS["outputs"]["manifest"]["fields"]
    _check_columns("outputs", list(manifest), fields)
    _check_row("outputs", manifest, fields)
    if manifest["snapshot_id"] != snapshot_id or manifest["output_run_id"] != run_id:
        raise _invalid(
            "outputs", f"Expected snapshot_id {snapshot_id!r} and output_run_id {run_id!r}"
        )
    if not _HEX.fullmatch(manifest["content_sha256"]):
        raise _invalid("outputs", f"Invalid content_sha256 for output_run_id {run_id!r}")
    counts = manifest["status_counts"]
    for status, count in counts.items():
        if status not in OUTPUT_STATUSES or type(count) is not int or count < 0:
            raise _invalid(
                "outputs",
                f"Invalid status_counts entry {status!r}: {count!r} "
                f"for {run_id!r}; expected nonnegative counts for {OUTPUT_STATUSES}",
            )
    if manifest["row_count"] != sum(counts.values()):
        raise _invalid("outputs", f"Inconsistent row_count for output_run_id {run_id!r}")


def _epoch_dir(epoch_id: str, judge_slug: str) -> str:
    return f"judgments/{_slug('epoch_id', epoch_id)}/{_slug('judge_slug', judge_slug)}"


def _validate_epoch(epoch: Row, epoch_id: str, judge_slug: str, snapshot_id: str) -> None:
    fields = SCHEMAS["votes"]["epoch"]["fields"]
    _check_columns("votes", list(epoch), fields)
    _check_row("votes", epoch, fields)
    for name, expected in [
        ("epoch_id", epoch_id),
        ("judge_slug", judge_slug),
        ("snapshot_id", snapshot_id),
    ]:
        if epoch[name] != expected:
            raise _invalid(
                "votes", f"Expected {name} {expected!r} in epoch {epoch_id!r}/{judge_slug!r}"
            )


def canonicalize_vote_row(row: Row, *, page_ids: set[str] | None = None) -> Row:
    """Orient a vote by run ID. Swapping twice preserves all side-specific fields."""
    fields = SCHEMAS["votes"]["fields"]
    _check_columns("votes", list(row), fields)
    _check_row("votes", row, fields)
    page = row["page_id"]
    if page_ids is not None and page not in page_ids:
        raise _invalid("votes", f"Unknown page_id {page!r}", page_id=page)
    a, b = (_slug(name, row[name]) for name in ("output_run_a", "output_run_b"))
    if a == b:
        raise _invalid("votes", f"Self-comparison of {a!r} on page_id {page!r}")
    vote = row.copy()
    if a > b:
        vote["output_run_a"], vote["output_run_b"] = b, a
        vote["truncated_a"], vote["truncated_b"] = row["truncated_b"], row["truncated_a"]
        for name in ("winner", "shown_first"):
            vote[name] = {"A": "B", "B": "A"}.get(row[name], row[name])
    return vote


_VOTE_KEY = ("page_id", "output_run_a", "output_run_b", "shown_first", "judge_model")


def _union_votes(rows: Iterable[Row]) -> pa.Table:
    votes: dict[tuple[str, ...], Row] = {}
    for row in rows:
        key = tuple(row[name] for name in _VOTE_KEY)
        previous = votes.get(key)
        if previous is not None:
            verdicts = sorted({(v["winner"], v["is_auto_tie"]) for v in (previous, row)})
            if len(verdicts) > 1:
                raise ShardConflictError(
                    f"Conflicting (winner, is_auto_tie) for vote key {key!r}: {verdicts!r}",
                    details={"key": dict(zip(_VOTE_KEY, key, strict=True)), "verdicts": verdicts},
                    hint="Resolve conflicting shards before using this epoch.",
                    remediation_command="ocr-bench schema votes --json",
                )
            # A deterministic minimum also resolves differences in non-verdict telemetry.
            row = min(previous, row, key=_json_bytes)
        votes[key] = row
    fields = _fields("votes")
    return _table("votes", [votes[k] for k in sorted(votes)], fields, list(fields))


class Workspace:
    def __init__(self, store: WorkspaceStore) -> None:
        self.store = store
        self._config = self._read_json("workspace.json")
        _validate_config(self._config)
        self.snapshot_id: str = self._config["snapshot_id"]
        self.slice_columns: list[str] = self._config["slice_columns"]
        self.split_policy: str = self._config["split_policy"]
        self._image_paths: dict[str, str] | None = None

    @classmethod
    def create(
        cls,
        store: WorkspaceStore,
        pages: pa.Table,
        *,
        images_dir: Path | None = None,
        gt: pa.Table | None = None,
        slice_columns: Sequence[str] = (),
        split_policy: str = "document-disjoint",
    ) -> Workspace:
        pages = _validate_table("pages", pages, slices=slice_columns, split_policy=split_policy)
        if gt is not None:
            gt = _validate_table("gt", gt, page_ids=set(pages["page_id"].to_pylist()))
        manifest = canonical_page_manifest_bytes(pages)
        salt = secrets.token_hex(32)
        config = {
            "schema_version": 1,
            "snapshot_id": hashlib.sha256(manifest).hexdigest(),
            "commitment_salt": salt,
            "commitment_scheme": COMMITMENT_SCHEME,
            "salted_commitment": compute_salted_commitment(salt, manifest),
            "split_policy": split_policy,
            "slice_columns": list(slice_columns),
            "active_epoch_id": None,
            "created_at": _now(),
        }
        _validate_config(config)
        store.prepare()
        if (
            store.exists("workspace.json")
            or store.exists(_PAGES)
            or store.exists(_GT)
            or store.list_files("outputs")
            or store.list_files("judgments")
        ):
            raise WorkspaceError(
                "Workspace already exists or contains incomplete workspace data.",
                hint="Choose a new workspace path.",
                remediation_command="ocr-bench init --help",
            )
        if images_dir is not None:
            source = LocalWorkspaceStore(images_dir)
            for image in pages["image_relpath"].to_pylist():
                store.write_bytes(f"pages/images/{image}", source.read_bytes(image))
        if gt is not None:
            store.write_bytes(_GT, _parquet(gt))
        store.write_bytes(_PAGES, _parquet(pages))
        # Publish the workspace marker only after all required layers are in place.
        store.write_bytes("workspace.json", _json_bytes(config))
        return cls(store)

    def _read_json(self, path: str) -> Row:
        return _decode_object(self.store.read_bytes(path), path)

    def _read_table(self, path: str) -> pa.Table:
        return _read_parquet(self.store.read_bytes(path), path)

    def read_pages(self) -> pa.Table:
        pages = _validate_table(
            "pages",
            self._read_table(_PAGES),
            slices=self.slice_columns,
            split_policy=self.split_policy,
        )
        manifest = canonical_page_manifest_bytes(pages)
        if hashlib.sha256(manifest).hexdigest() != self.snapshot_id:
            raise _invalid("pages", f"Page manifest does not match snapshot_id {self.snapshot_id}")
        if not verify_salted_commitment(
            self._config["commitment_salt"], manifest, self._config["salted_commitment"]
        ):
            raise _invalid("pages", "Page manifest does not match salted_commitment.")
        return pages

    def _page_ids(self) -> set[str]:
        return set(self.read_pages()["page_id"].to_pylist())

    def read_page_image_bytes(self, page_id: str) -> bytes:
        if self._image_paths is None:
            pages = self.read_pages()
            self._image_paths = dict(
                zip(pages["page_id"].to_pylist(), pages["image_relpath"].to_pylist(), strict=True)
            )
        if page_id not in self._image_paths:
            raise _invalid("pages", f"Unknown page_id {page_id!r}", page_id=page_id)
        return self.store.read_bytes(f"pages/images/{self._image_paths[page_id]}")

    def _read_gt(self, pages: pa.Table) -> pa.Table:
        return _validate_table(
            "gt", self._read_table(_GT), page_ids=set(pages["page_id"].to_pylist())
        )

    def read_gt(self) -> pa.Table | None:
        return self._read_gt(self.read_pages()) if self.store.exists(_GT) else None

    def read_output_manifest(self, output_run_id: str) -> Row:
        run_id = _slug("output_run_id", output_run_id)
        manifest = self._read_json(f"outputs/{run_id}/manifest.json")
        _validate_manifest(manifest, run_id, self.snapshot_id)
        return manifest

    def add_output(
        self,
        output_run_id: str,
        outputs: pa.Table,
        *,
        model_name: str,
        model_id: str | None = None,
        model_sha: str | None = None,
        recipe_url: str | None = None,
        recipe_sha: str | None = None,
        producer_kind: str = "byo",
        extra: Row | None = None,
        overwrite: bool = False,
    ) -> Row:
        run_id = _slug("output_run_id", output_run_id)
        outputs = _validate_table("outputs", outputs, page_ids=self._page_ids())
        manifest = {
            "snapshot_id": self.snapshot_id,
            "output_run_id": run_id,
            "model_name": model_name,
            "model_id": model_id,
            "model_sha": model_sha,
            "recipe_url": recipe_url,
            "recipe_sha": recipe_sha,
            "producer_kind": producer_kind,
            "created_at": _now(),
            **_output_summary(outputs),
        }
        if extra is not None:
            manifest["extra"] = extra
        _validate_manifest(manifest, run_id, self.snapshot_id)
        data = _json_bytes(manifest)
        path = f"outputs/{run_id}/manifest.json"
        if self.store.exists(path):
            existing = self.read_output_manifest(run_id)
            matches = existing["content_sha256"] == manifest["content_sha256"]
            if not overwrite:
                raise WorkspaceError(
                    f"output_run_id {run_id!r} already exists; "
                    f"same snapshot and content: {matches}",
                    hint="Choose a new --run-id or explicitly pass --overwrite.",
                    remediation_command="ocr-bench add-output --help",
                    details={
                        "output_run_id": run_id,
                        "content_sha256_matches": matches,
                        "existing_content_sha256": existing["content_sha256"],
                        "content_sha256": manifest["content_sha256"],
                    },
                )
        elif not overwrite and self.store.exists(f"outputs/{run_id}/outputs.parquet"):
            raise WorkspaceError(
                f"Incomplete output_run_id {run_id!r}: missing manifest.json.",
                hint="Choose a new --run-id or explicitly pass --overwrite.",
                remediation_command="ocr-bench add-output --help",
                details={"output_run_id": run_id, "content_sha256_matches": None},
            )
        self.store.write_bytes(f"outputs/{run_id}/outputs.parquet", _parquet(outputs))
        self.store.write_bytes(path, data)
        return manifest

    def read_outputs(self, output_run_id: str) -> pa.Table:
        manifest = self.read_output_manifest(output_run_id)
        table = self._read_table(f"outputs/{output_run_id}/outputs.parquet")
        outputs = _validate_table("outputs", table, page_ids=self._page_ids())
        for name, value in _output_summary(outputs).items():
            if value != manifest[name]:
                raise _invalid("outputs", f"Mismatched {name} for output_run_id {output_run_id!r}")
        return outputs

    def write_epoch(self, epoch_id: str, judge_slug: str, metadata: Row) -> None:
        path = f"{_epoch_dir(epoch_id, judge_slug)}/epoch.json"
        epoch = {
            "snapshot_id": self.snapshot_id,
            "epoch_id": epoch_id,
            "judge_slug": judge_slug,
            "created_at": _now(),
            **metadata,
        }
        _validate_epoch(epoch, epoch_id, judge_slug, self.snapshot_id)
        if self.store.exists(path):
            raise WorkspaceError(f"Epoch already exists: {path}")
        self.store.write_bytes(path, _json_bytes(epoch))

    def read_epoch(self, epoch_id: str, judge_slug: str) -> Row:
        epoch = self._read_json(f"{_epoch_dir(epoch_id, judge_slug)}/epoch.json")
        _validate_epoch(epoch, epoch_id, judge_slug, self.snapshot_id)
        return epoch

    def _validated_votes(self, shards: Iterable[pa.Table | Iterable[Row]]) -> Iterable[Row]:
        page_ids = self._page_ids()
        known_runs: set[str] = set()
        for shard in shards:
            if isinstance(shard, pa.Table):
                _check_columns("votes", shard.column_names, _fields("votes"))
                shard = shard.to_pylist()
            for row in shard:
                vote = canonicalize_vote_row(row, page_ids=page_ids)
                for name in ("output_run_a", "output_run_b"):
                    run = vote[name]
                    if run not in known_runs:
                        if not self.store.exists(f"outputs/{run}/manifest.json"):
                            raise _invalid(
                                "votes", f"Unknown {name} {run!r} on page_id {vote['page_id']!r}"
                            )
                        self.read_output_manifest(run)
                        known_runs.add(run)
                yield vote

    def write_vote_shard(
        self, epoch_id: str, judge_slug: str, run_id: str, rows: pa.Table | Iterable[Row]
    ) -> None:
        path = f"{_epoch_dir(epoch_id, judge_slug)}/runs/{_slug('run_id', run_id)}.parquet"
        self.read_epoch(epoch_id, judge_slug)
        if self.store.exists(path):
            raise WorkspaceError(
                f"Vote shard run_id {run_id!r} already exists at {path}",
                hint="Choose a new run_id; vote shards are immutable.",
                remediation_command="ocr-bench schema votes --json",
            )
        table = _union_votes(self._validated_votes([rows]))
        self.store.write_bytes(path, _parquet(table))

    def load_epoch_votes(self, epoch_id: str, judge_slug: str) -> pa.Table:
        self.read_epoch(epoch_id, judge_slug)
        prefix = f"{_epoch_dir(epoch_id, judge_slug)}/runs"
        shards = (
            self._read_table(path)
            for path in self.store.list_files(prefix)
            if path.endswith(".parquet")
        )
        return _union_votes(self._validated_votes(shards))

    def inspect(self) -> Row:
        pages = self.read_pages()
        gt = self._read_gt(pages) if self.store.exists(_GT) else None
        outputs = []
        files = set(self.store.list_files("outputs"))
        for path in sorted(files):
            if not path.endswith(("/manifest.json", "/outputs.parquet")):
                continue
            parts = path.split("/")
            if len(parts) != 3:
                raise _invalid("outputs", f"Invalid output path {path!r}")
            run = parts[1]
            for name in ("manifest.json", "outputs.parquet"):
                if f"outputs/{run}/{name}" not in files:
                    raise WorkspaceNotFoundError(
                        f"Incomplete output_run_id {run!r}: missing {name}."
                    )
            if parts[2] == "manifest.json":
                manifest = self.read_output_manifest(run)
                outputs.append({k: v for k, v in manifest.items() if k != "extra"})
        epochs = []
        for path in self.store.list_files("judgments"):
            if path.endswith("/epoch.json"):
                parts = path.split("/")
                if len(parts) != 4:
                    raise _invalid("votes", f"Invalid epoch path {path!r}")
                epochs.append(self.read_epoch(parts[1], parts[2]))
        public = (
            "schema_version",
            "snapshot_id",
            "commitment_scheme",
            "salted_commitment",
            "split_policy",
            "slice_columns",
            "active_epoch_id",
            "created_at",
        )
        return {
            **{name: self._config[name] for name in public},
            "has_commitment_salt": True,
            "n_pages": len(pages),
            "n_documents": len(set(pages["document_id"].to_pylist())),
            "split_counts": dict(Counter(pages["split"].to_pylist())),
            "gt_rows": len(gt) if gt is not None else None,
            "outputs": outputs,
            "epochs": epochs,
        }
