"""Private OCR workspaces. Only explicit image requests touch the image layer."""

from __future__ import annotations

import csv
import errno
import hashlib
import hmac
import json
import os
import re
import secrets
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from functools import wraps
from io import BytesIO
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Concatenate, ParamSpec, Protocol, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError
from PIL import Image

from ocr_bench._rule_regex import compile_rule_regex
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
    redact_secret,
)
from ocr_bench.judge import is_sentinel

Row = dict[str, Any]
_PAGES = "pages/metadata.parquet"
_GT = "gt/gt.parquet"
_RULES = "rules/rules.parquet"
_IMAGE_FIELDS = ("image_sha256", "width", "height")
_BUCKET = "hf://buckets/"
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_HEX = re.compile(r"[0-9a-f]{64}")


class WorkspaceStore(Protocol):
    location: str

    def prepare(self) -> None: ...
    def exists(self, path: str) -> bool: ...
    def read_bytes(self, path: str) -> bytes: ...
    def write_bytes(self, path: str, data: bytes) -> None: ...
    def write_bytes_exclusive(self, path: str, data: bytes) -> None: ...
    def list_files(self, prefix: str) -> list[str]: ...
    def probe_writable(self, prefix: str) -> None: ...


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
        self.root = root.absolute()
        self.location = str(root)

    def prepare(self) -> None:
        self._reject_symlink(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _reject_symlink(path: Path) -> None:
        if path.is_symlink():
            raise SchemaValidationError(f"Symlinks are not allowed in workspace path {path!s}")

    def _path(self, path: str) -> Path:
        target = self.root
        self._reject_symlink(target)
        for part in _safe_relpath(path).split("/"):
            target /= part
            self._reject_symlink(target)
        return target

    def exists(self, path: str) -> bool:
        return self._path(path).is_file()

    def read_bytes(self, path: str) -> bytes:
        try:
            return self._path(path).read_bytes()
        except FileNotFoundError as exc:
            raise WorkspaceNotFoundError(f"Missing workspace file: {path}") from exc

    def write_bytes(self, path: str, data: bytes) -> None:
        self._write(path, data, exclusive=False)

    def write_bytes_exclusive(self, path: str, data: bytes) -> None:
        try:
            self._write(path, data, exclusive=True)
        except FileExistsError as exc:
            raise WorkspaceError(f"Immutable workspace file already exists: {path}") from exc

    def _write(self, path: str, data: bytes, *, exclusive: bool) -> None:
        target = self._path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            try:
                tmp.write(data)
                tmp.close()
                if not exclusive:
                    os.replace(tmp.name, target)
                    return
                try:
                    os.link(tmp.name, target)
                except OSError as exc:
                    if exc.errno not in (
                        errno.ENOTSUP,
                        errno.EOPNOTSUPP,
                        errno.ENOSYS,
                        errno.EPERM,
                        errno.EXDEV,
                    ):
                        raise
                    # Filesystems without hard links still guarantee a single writer.
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                    fd = os.open(target, flags, 0o600)
                    try:
                        with os.fdopen(fd, "wb") as stream:
                            stream.write(data)
                    except BaseException:
                        target.unlink(missing_ok=True)
                        raise
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    def list_files(self, prefix: str) -> list[str]:
        parent = self._path(prefix)
        if not parent.exists():
            return []
        files = []
        pending = [parent]
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    self._reject_symlink(path)
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(path)
                    elif entry.is_file(follow_symlinks=False):
                        files.append(path.relative_to(self.root).as_posix())
        return sorted(files)

    def probe_writable(self, prefix: str) -> None:
        target = self._path(prefix)
        target.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target, prefix=".ocr-bench-write-probe-", delete=True) as tmp:
            tmp.write(b"probe")
            tmp.flush()


class BucketWorkspaceStore:
    def __init__(
        self,
        bucket_id: str,
        prefix: str = "",
        *,
        api: HfApi | None = None,
        private: bool = True,
    ) -> None:
        if private is not True:
            raise PrivacyError("Workspace bucket creation requires private=True.")
        if len(_safe_relpath(bucket_id).split("/")) != 2:
            raise SchemaValidationError(f"Expected namespace/bucket, got {bucket_id!r}")
        self.bucket_id = bucket_id
        self.prefix = _safe_relpath(prefix) + "/" if prefix else ""
        self.location = f"hf://buckets/{bucket_id}/{self.prefix}".rstrip("/")
        self.api = api or HfApi()
        if not hasattr(self.api, "bucket_info"):
            raise WorkspaceError(
                "This huggingface-hub version does not support buckets.",
                hint="Install huggingface-hub with bucket support (tested on 1.5.0).",
                remediation_command="ocr-bench doctor --json",
                exit_code=EXIT_RUNTIME_OR_USAGE,
            )

    def _check_visibility(self) -> None:
        # Keep local workspaces usable with pre-Bucket Hub clients.
        from huggingface_hub.errors import BucketNotFoundError

        try:
            info = self.api.bucket_info(self.bucket_id)
        except BucketNotFoundError as exc:
            raise WorkspaceNotFoundError(f"Bucket not found: {self.bucket_id}") from exc
        if getattr(info, "private", None) is not True:
            raise PrivacyError(
                f"Refusing non-private bucket {self.bucket_id!r}",
                hint="Use a private bucket for workspace data.",
                remediation_command="ocr-bench init --help",
            )

    def prepare(self) -> None:
        self.api.create_bucket(self.bucket_id, private=True, exist_ok=True)
        self._check_visibility()

    def _key(self, path: str) -> str:
        key = self.prefix + _safe_relpath(path)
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
        self.api.batch_bucket_files(self.bucket_id, add=[(data, self._key(path))])

    def write_bytes_exclusive(self, path: str, data: bytes) -> None:
        """Best effort: the Hub has no conditional put; serialize writers to the same key."""
        if self.exists(path):
            raise WorkspaceError(f"Immutable workspace file already exists: {path}")
        self.write_bytes(path, data)

    def probe_writable(self, prefix: str) -> None:
        probe = f"{prefix.rstrip('/')}/.ocr-bench-write-probe-{secrets.token_hex(8)}"
        key = self._key(probe)
        self.api.batch_bucket_files(self.bucket_id, add=[(b"probe", key)])
        try:
            self.api.batch_bucket_files(self.bucket_id, delete=[key])
        except Exception:
            pass


def open_store(uri_or_path: str | Path, *, api: HfApi | None = None) -> WorkspaceStore:
    uri = str(uri_or_path)
    if uri.startswith(_BUCKET):
        try:
            body = _safe_relpath(uri.removeprefix(_BUCKET).removesuffix("/"))
            parts = body.split("/", 2)
            return BucketWorkspaceStore(
                "/".join(parts[:2]), parts[2] if len(parts) == 3 else "", api=api
            )
        except SchemaValidationError as exc:
            raise WorkspaceError(
                f"Invalid bucket URI: {uri!r}", exit_code=EXIT_RUNTIME_OR_USAGE
            ) from exc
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


def _to_pylist(array: pa.Table | pa.RecordBatch | pa.ChunkedArray) -> list[Any]:
    try:
        return array.to_pylist()
    except (OverflowError, pa.ArrowException, ValueError) as exc:
        raise SchemaValidationError("Invalid or out-of-range Arrow value.") from exc


def _canonical_rows(table: pa.Table) -> bytes:
    return _json_bytes(sorted(_to_pylist(table), key=lambda row: row["page_id"]))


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
        fields[column] = SCHEMAS["pages"]["slice_columns"]["value_field"]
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
            if name in ("width", "height", "render_dpi"):
                valid = valid and value > 0
                expected = "positive int64"
            if name in ("input_tokens", "output_tokens"):
                valid = valid and value >= 0
                expected = "nonnegative int64"
        elif (
            valid
            and isinstance(value, str)
            and not field["nullable"]
            and name not in ("gt_text", "raw_text", "reason")
        ):
            valid = bool(value.strip()) or (
                name == "judge_model" and value == "" and row.get("is_auto_tie") is True
            )
            expected = "non-empty string"
        if not valid:
            page_id = row.get("page_id")
            has_page = name != "page_id" and isinstance(page_id, str)
            page = f" on page_id {page_id!r}" if has_page else ""
            raise _invalid(
                schema,
                f"Invalid {name}{page}; expected {expected} (got {type(value).__name__})",
                column=name,
                **({"page_id": page_id} if has_page else {}),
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
        raise _invalid(schema, f"Invalid {schema} table.") from exc


def _check_blocks(value: str) -> None:
    try:
        blocks = json.loads(value)
        _json_bytes(blocks)  # Reject non-JSON numbers such as NaN.
    except (ValueError, RecursionError, SchemaValidationError) as exc:
        raise _invalid("outputs", "Expected a JSON list in blocks_json.") from exc
    if not isinstance(blocks, list):
        raise _invalid("outputs", "Expected a JSON list in blocks_json.")


def _check_rule(row: Row) -> None:
    params = _decode_object(row["params_json"].encode(), "params_json")
    _json_bytes(params)
    kind = row["rule_type"]
    for name in ("regex", "case_sensitive", "normalize", "fold_long_s"):
        if name in params and type(params[name]) is not bool:
            raise _invalid("rules", f"Expected boolean {name} in params_json.")
    for name in ("min_chars", "max_chars", "max_count"):
        if name in params and (type(params[name]) is not int or params[name] < 0):
            raise _invalid("rules", f"Expected nonnegative integer {name} in params_json.")
    if kind == "length_range":
        if (
            not {"min_chars", "max_chars"} <= params.keys()
            or params["min_chars"] > params["max_chars"]
        ):
            raise _invalid("rules", "Expected min_chars <= max_chars in params_json.")
    patterns = ("before", "after") if kind == "order" else ("pattern",)
    if kind in ("length_range", "blank_expect_empty"):
        patterns = ()
    for name in patterns:
        value = params.get(name)
        if not isinstance(value, str) or not value:
            raise _invalid("rules", f"Expected nonempty {name} in params_json.")
        if len(value) > 500:
            raise _invalid("rules", f"Rule {row['rule_id']!r}: {name} exceeds 500 characters.")
        if params.get("regex"):
            flags = 0 if params.get("case_sensitive") else re.IGNORECASE
            compile_rule_regex(value, flags, row["rule_id"], name)


def _validate_rules_input(table: pa.Table, page_ids: set[str]) -> pa.Table:
    if "severity" not in table.column_names:
        table = table.append_column("severity", pa.array(["hard"] * len(table)))
    return _validate_table("rules", table, page_ids=page_ids)


def _image_metadata(source: LocalWorkspaceStore, row: Row) -> None:
    data = source.read_bytes(row["image_relpath"])
    try:
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise _invalid("pages", f"Invalid image on page_id {row['page_id']!r}.") from exc
    actual = {"width": width, "height": height, "image_sha256": hashlib.sha256(data).hexdigest()}
    for name, value in actual.items():
        if row.setdefault(name, value) != value:
            raise _invalid("pages", f"Mismatched {name} on page_id {row['page_id']!r}.")


def _validate_table(
    schema: str,
    table: pa.Table,
    *,
    slices: Sequence[str] = (),
    split_policy: str = "document-disjoint",
    page_ids: set[str] | None = None,
    images: LocalWorkspaceStore | None = None,
) -> pa.Table:
    fields = _fields(schema, slices)
    columns = table.column_names
    input_fields = fields.copy()
    if images is not None:
        for name in _IMAGE_FIELDS:
            if name not in columns:
                del input_fields[name]
    _check_columns(schema, columns, input_fields)
    image_paths: set[str] = set()
    seen: set[str] = set()
    splits: dict[str, set[str]] = {}
    rows = _to_pylist(table)
    key = "rule_id" if schema == "rules" else "page_id"
    for row in rows:
        _check_row(schema, row, input_fields)
        page = row["page_id"]
        if row[key] in seen:
            raise _invalid(schema, f"Duplicate {key} {row[key]!r} in {schema}", **{key: row[key]})
        if (
            page_ids is not None
            and page not in page_ids
            and not (schema == "rules" and page == "*")
        ):
            raise _invalid(schema, f"Unknown page_id {page!r} in {schema}", page_id=page)
        seen.add(row[key])
        if schema == "rules":
            _check_rule(row)
        if schema == "outputs" and row.get("blocks_json") is not None:
            _check_blocks(row["blocks_json"])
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
            if image.lower() in image_paths:
                raise _invalid(schema, f"Duplicate case-insensitive image_relpath {image!r}.")
            image_paths.add(image.lower())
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
    if images is not None:
        for row in rows:
            _image_metadata(images, row)
        columns.extend(name for name in _IMAGE_FIELDS if name not in columns)
    return _table(schema, rows, fields, columns)


def _decode_object(data: bytes, source: str) -> Row:
    def unique_keys(pairs: list[tuple[str, Any]]) -> Row:
        obj: Row = {}
        for key, value in pairs:
            if key in obj:
                raise SchemaValidationError(f"Duplicate JSON key in {source}")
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
        # Disable Arrow background thread pools to avoid process-exit hangs (apache/arrow#50482).
        return pq.ParquetFile(pa.BufferReader(data), pre_buffer=False).read(use_threads=False)
    except (pa.ArrowException, OSError, ValueError, OverflowError) as exc:
        raise SchemaValidationError(f"Invalid Parquet file: {source}") from exc


def _parquet(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return sink.getvalue().to_pybytes()


_OUTPUT_ALIASES = {
    "page_id": ("id",),
    "raw_text": ("markdown", "text"),
    "blocks_json": ("layout_blocks",),
}
_INFERRED_STATUS = (
    "Missing status column; inferred status from error, OCR sentinels, finish_reason and "
    "empty text (otherwise ok)."
)


def _warn(message: str, messages: list[str] | None) -> None:
    if messages is None:
        warnings.warn(message, stacklevel=3)
    elif message not in messages:
        messages.append(message)


def _output_columns(names: list[str], rename: dict[str, str], *, project: bool) -> dict[str, str]:
    if len(set(names)) != len(names):
        raise _invalid("outputs", "Duplicate output column.")
    for source in rename:
        if source not in names:
            raise _invalid("outputs", f"Missing input column {source!r}", column=source)
    mapping = rename.copy()
    for col in SCHEMAS["outputs"]["fields"]:
        if col not in mapping.values():
            for name in (col, *_OUTPUT_ALIASES.get(col, ())):
                if name in names and name not in mapping:
                    mapping[name] = col
                    break
    if "error" in names and "error" not in mapping:
        mapping["error"] = "error"
    if not project:
        known = set(SCHEMAS["outputs"]["fields"]).union(*_OUTPUT_ALIASES.values())
        for name in names:
            if name not in mapping and name not in known:
                raise _invalid("outputs", f"Unknown outputs column {name!r}")
    return mapping


def _normalize_output(row: Row) -> None:
    error = row.pop("error", None)
    text = row.get("raw_text")
    if "status" not in row:
        if error or is_sentinel(text):
            row["status"] = "error"
        elif row.get("finish_reason") == "length":
            row["status"] = "truncated"
        elif isinstance(text, str) and not text.strip():
            row["status"] = "empty"
        else:
            row["status"] = "ok"
    blocks = row.get("blocks_json")
    if isinstance(blocks, (list, dict)):
        row["blocks_json"] = _json_bytes([blocks] if isinstance(blocks, dict) else blocks).decode()


def _output_table(
    table: pa.Table | pa.RecordBatch, mapping: dict[str, str], messages: list[str] | None
) -> pa.Table:
    fields = _fields("outputs")
    columns = [col for col in mapping.values() if col != "error"]
    if "status" not in columns:
        _warn(_INFERRED_STATUS, messages)
        columns.append("status")
    _check_columns("outputs", columns, fields)
    rows = _to_pylist(table.select(list(mapping)).rename_columns(list(mapping.values())))
    for row in rows:
        _normalize_output(row)
        _check_row("outputs", row, fields)
    return _table("outputs", rows, fields, columns)


def _read_output_parquet(
    path: Path, rename: dict[str, str], messages: list[str] | None
) -> pa.Table:
    directory = path.is_dir()
    paths = sorted(path.glob("*.parquet")) if directory else [path]
    if not paths:
        raise _invalid("outputs", f"No Parquet shards found in {path}.")
    batches = []
    try:
        for shard in paths:
            with pq.ParquetFile(shard, pre_buffer=False) as file:
                mapping = _output_columns(file.schema_arrow.names, rename, project=directory)
                if not file.metadata.num_rows:
                    batches.append(
                        _output_table(
                            file.read(columns=list(mapping), use_threads=False), mapping, messages
                        )
                    )
                for batch in file.iter_batches(columns=list(mapping), use_threads=False):
                    batches.append(_output_table(batch, mapping, messages))
        return pa.concat_tables(batches, promote_options="default")
    except (OverflowError, pa.ArrowException, ValueError) as exc:
        raise _invalid("outputs", f"Invalid output Parquet in {path}.") from exc


def read_input(
    path: Path,
    schema: str,
    *,
    slices: Sequence[str] = (),
    rename: dict[str, str] | None = None,
    derive_images: bool = False,
    messages: list[str] | None = None,
) -> pa.Table:
    """Read CLI input without inferring numeric-looking IDs or losing empty OCR strings."""
    fields = _fields(schema, slices)
    aliases = rename or {}
    suffix = path.suffix.lower()
    if schema == "outputs" and (path.is_dir() or suffix == ".parquet"):
        return _read_output_parquet(path, aliases, messages)
    rows: list[Row] = []
    columns: list[str] = []

    def input_columns(names: list[str]) -> dict[str, str]:
        if schema == "outputs":
            mapping = _output_columns(names, aliases, project=False)
            names = [name for name in mapping.values() if name != "error"]
            if "status" not in names:
                _warn(_INFERRED_STATUS, messages)
                names.append("status")
        else:
            mapping = {name: name for name in names}
            if schema == "pages" and derive_images:
                for field in _IMAGE_FIELDS:
                    if field not in names:
                        fields.pop(field, None)
            if schema == "rules" and "severity" not in names:
                names = [*names, "severity"]
        _check_columns(schema, names, fields)
        columns.extend(name for name in names if name not in columns)
        return mapping

    def append(obj: Row, mapping: dict[str, str]) -> None:
        row = {col: obj[source] for source, col in mapping.items()}
        if schema == "outputs":
            _normalize_output(row)
        if schema == "rules":
            row.setdefault("severity", "hard")
        _check_row(schema, row, fields)
        rows.append(row)

    if suffix == ".parquet":
        table = _read_parquet(path.read_bytes(), str(path))
        input_columns(table.column_names)
        return table
    if suffix == ".jsonl" and schema in ("outputs", "rules"):
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    obj = _decode_object(line, f"{path}:{number}")
                    append(obj, input_columns(list(obj)))
    elif suffix == ".csv":
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, [])
                mapping = input_columns(header)
                for values in reader:
                    if not values:
                        continue
                    if len(values) != len(header):
                        raise _invalid(schema, f"Wrong column count at {path}:{reader.line_num}")
                    row: Row = dict(zip(header, values, strict=True))
                    for source, name in mapping.items():
                        if name == "error" and schema == "outputs":
                            continue
                        value = row[source]
                        field = fields[name]
                        if field["nullable"] and value == "":
                            row[source] = None
                        elif field["type"] == "int64" and re.fullmatch(r"[+-]?\d{1,20}", value):
                            row[source] = int(value)
                        elif field["type"] == "bool" and value.lower() in ("true", "false"):
                            row[source] = value.lower() == "true"
                    append(row, mapping)
        except (csv.Error, UnicodeError) as exc:
            raise _invalid(schema, f"Invalid CSV in {path}: {exc}") from exc
    else:
        raise WorkspaceError(
            f"Unsupported {schema} input format: {path}",
            hint="Use .parquet or .csv (.jsonl also supported for outputs and rules).",
            exit_code=EXIT_RUNTIME_OR_USAGE,
        )
    _check_columns(schema, columns, fields)
    return _table(schema, rows, fields, columns)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _validate_config(config: Row) -> None:
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise SchemaValidationError("Expected workspace.json schema_version 1.")
    hashes = ["snapshot_id", "commitment_salt", "salted_commitment"]
    hashes.extend(k for k in ("gt_sha256", "rules_sha256") if k in config)
    for name in hashes:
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
    if "gt_counts_by_split" in config:
        counts = config["gt_counts_by_split"]
        if not isinstance(counts, dict) or any(
            not isinstance(k, str) or type(v) is not int or v < 0 for k, v in counts.items()
        ):
            raise SchemaValidationError(
                "Invalid workspace.json gt_counts_by_split; expected split -> nonnegative int."
            )


def _output_summary(table: pa.Table) -> Row:
    return {
        "content_sha256": hashlib.sha256(_canonical_rows(table)).hexdigest(),
        "row_count": len(table),
        "status_counts": dict(Counter(_to_pylist(table["status"]))),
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
                "Invalid status_counts entry "
                f"for {run_id!r}; expected nonnegative counts for {OUTPUT_STATUSES}",
            )
    if manifest["row_count"] != sum(counts.values()):
        raise _invalid("outputs", f"Inconsistent row_count for output_run_id {run_id!r}")


def _epoch_dir(epoch_id: str, judge_slug: str) -> str:
    return f"judgments/{_slug('epoch_id', epoch_id)}/{_slug('judge_slug', judge_slug)}"


def _validate_epoch(epoch: Row, epoch_id: str, judge_slug: str, snapshot_id: str) -> None:
    from ocr_bench.backends import unsafe_model_label

    fields = SCHEMAS["votes"]["epoch"]["fields"]
    _check_columns("votes", list(epoch), fields)
    _check_row("votes", epoch, fields)
    if any(unsafe_model_label(m) for m in epoch["judge_models"]) or (
        unsafe_model_label("".join(epoch["judge_models"]))
    ):
        raise PrivacyError(
            "Epoch judge_models must not contain endpoint URLs or credentials.",
            hint=(
                "Store only sanitized model names (without URLs, query strings, or credentials) "
                "in epoch.json."
            ),
        )
    for run, digest in epoch["output_digests"].items():
        _slug("output_run_id", run)
        if not isinstance(digest, str) or not _HEX.fullmatch(digest):
            raise _invalid("votes", f"Invalid output_digests entry for {run!r}.")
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


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _redact_errors(
    method: Callable[Concatenate[Workspace, _P], _T],
) -> Callable[Concatenate[Workspace, _P], _T]:
    """Protect direct API callers as well as the CLI's serialized errors."""

    @wraps(method)
    def checked(self: Workspace, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        try:
            return method(self, *args, **kwargs)
        except WorkspaceError as exc:
            self.redact_error(exc)
            raise

    return checked


class Workspace:
    def __init__(self, store: WorkspaceStore) -> None:
        self.store = store
        self._config = self._read_json("workspace.json")
        try:
            _validate_config(self._config)
        except WorkspaceError as exc:
            salt = self._config.get("commitment_salt")
            if isinstance(salt, str):
                exc.redact(salt)
            raise
        self.snapshot_id: str = self._config["snapshot_id"]
        self.slice_columns: list[str] = self._config["slice_columns"]
        self.split_policy: str = self._config["split_policy"]
        self._image_paths: dict[str, tuple[str, str]] | None = None

    @property
    def salted_commitment(self) -> str:
        return self._config["salted_commitment"]

    @property
    def active_epoch_id(self) -> str | None:
        return self._config["active_epoch_id"]

    def redact(self, obj: Any) -> Any:
        return redact_secret(obj, self._config["commitment_salt"])

    def redact_error(self, exc: WorkspaceError) -> None:
        exc.redact(self._config["commitment_salt"])

    @classmethod
    def create(
        cls,
        store: WorkspaceStore,
        pages: pa.Table,
        *,
        images_dir: Path | None = None,
        gt: pa.Table | None = None,
        rules: pa.Table | None = None,
        slice_columns: Sequence[str] = (),
        split_policy: str = "document-disjoint",
    ) -> Workspace:
        source = LocalWorkspaceStore(images_dir) if images_dir is not None else None
        pages = _validate_table(
            "pages", pages, slices=slice_columns, split_policy=split_policy, images=source
        )
        page_ids = set(_to_pylist(pages["page_id"]))
        layers: dict[str, bytes] = {}
        validated_gt: pa.Table | None = None
        if gt is not None:
            validated_gt = _validate_table("gt", gt, page_ids=page_ids)
            layers[_GT] = _parquet(validated_gt)
        if rules is not None:
            layers[_RULES] = _parquet(_validate_rules_input(rules, page_ids))
        page_splits = dict(
            zip(_to_pylist(pages["page_id"]), _to_pylist(pages["split"]), strict=True)
        )
        gt_counts_by_split: dict[str, int] = {
            split: 0 for split in sorted(set(page_splits.values()))
        }
        if validated_gt is not None:
            for pid in _to_pylist(validated_gt["page_id"]):
                sp = page_splits.get(pid)
                if sp is not None:
                    gt_counts_by_split[sp] = gt_counts_by_split.get(sp, 0) + 1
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
            "gt_counts_by_split": gt_counts_by_split,
            "active_epoch_id": None,
            "created_at": _now(),
        }
        for path, data in layers.items():
            config[f"{path.split('/')[0]}_sha256"] = hashlib.sha256(data).hexdigest()
        _validate_config(config)
        store.prepare()
        if (
            store.exists("workspace.json")
            or store.exists(_PAGES)
            or store.exists(_GT)
            or store.exists(_RULES)
            or store.list_files("outputs")
            or store.list_files("judgments")
        ):
            raise WorkspaceError(
                "Workspace already exists or contains incomplete workspace data.",
                hint="Choose a new workspace path.",
                remediation_command="ocr-bench init --help",
            )
        if source is not None:
            for row in _to_pylist(pages.select(["image_relpath", "image_sha256"])):
                image = row["image_relpath"]
                data = source.read_bytes(image)
                if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
                    raise _invalid("pages", f"Image changed during import: {image!r}.")
                store.write_bytes_exclusive(f"pages/images/{image}", data)
        for path, data in layers.items():
            store.write_bytes_exclusive(path, data)
        store.write_bytes_exclusive(_PAGES, _parquet(pages))
        # Publish the workspace marker only after all required layers are in place.
        store.write_bytes_exclusive("workspace.json", _json_bytes(config))
        return cls(store)

    def _read_json(self, path: str) -> Row:
        return _decode_object(self.store.read_bytes(path), path)

    def _read_table(self, path: str) -> pa.Table:
        return _read_parquet(self.store.read_bytes(path), path)

    @_redact_errors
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
        return set(_to_pylist(self.read_pages()["page_id"]))

    @_redact_errors
    def read_page_image_bytes(self, page_id: str) -> bytes:
        if self._image_paths is None:
            pages = self.read_pages()
            self._image_paths = {
                row["page_id"]: (row["image_relpath"], row["image_sha256"])
                for row in _to_pylist(pages)
            }
        if page_id not in self._image_paths:
            raise _invalid("pages", f"Unknown page_id {page_id!r}", page_id=page_id)
        path, expected = self._image_paths[page_id]
        data = self.store.read_bytes(f"pages/images/{path}")
        if hashlib.sha256(data).hexdigest() != expected:
            raise _invalid("pages", f"Mismatched image_sha256 on page_id {page_id!r}.")
        return data

    def _read_layer(self, schema: str, path: str, pages: pa.Table) -> pa.Table | None:
        key = f"{schema}_sha256"
        if key not in self._config:
            if self.store.exists(path):
                raise _invalid(schema, f"Missing {key} in workspace.json for {path}.")
            return None
        data = self.store.read_bytes(path)
        if hashlib.sha256(data).hexdigest() != self._config[key]:
            raise _invalid(schema, f"Mismatched {key} for {path}.")
        return _validate_table(
            schema, _read_parquet(data, path), page_ids=set(_to_pylist(pages["page_id"]))
        )

    @_redact_errors
    def read_gt(self) -> pa.Table | None:
        return self._read_layer("gt", _GT, self.read_pages())

    @_redact_errors
    def read_rules(self, path: Path | None = None) -> pa.Table | None:
        if path is not None:
            return _validate_rules_input(read_input(path, "rules"), self._page_ids())
        return self._read_layer("rules", _RULES, self.read_pages())

    @_redact_errors
    def read_output_manifest(self, output_run_id: str) -> Row:
        run_id = _slug("output_run_id", output_run_id)
        manifest = self._read_json(f"outputs/{run_id}/manifest.json")
        _validate_manifest(manifest, run_id, self.snapshot_id)
        _json_bytes(manifest)  # Reject non-finite numbers even in nested extra metadata.
        return manifest

    @_redact_errors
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
        messages: list[str] | None = None,
    ) -> Row:
        run_id = _slug("output_run_id", output_run_id)
        mapping = _output_columns(outputs.column_names, {}, project=False)
        if (
            "status" not in mapping
            or "error" in mapping
            or set(mapping) != set(outputs.column_names)
            or any(k != v for k, v in mapping.items())
            or (
                "blocks_json" in mapping
                and not pa.types.is_string(outputs.schema.field("blocks_json").type)
            )
        ):
            outputs = _output_table(outputs, mapping, messages)
        page_ids = self._page_ids()
        outputs = _validate_table("outputs", outputs, page_ids=page_ids)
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
        parquet_path = f"outputs/{run_id}/outputs.parquet"
        if self.store.exists(path) or self.store.exists(parquet_path):
            conflict = WorkspaceError(
                f"Incomplete, invalid or different output run {run_id!r}. "
                "Output runs are immutable so existing judgments cannot silently drift.",
                hint="Choose a new --run-id.",
                remediation_command="ocr-bench add-output <workspace> --run-id <new-run-id> "
                "--model-name <model-name> --input <path>",
                details={"output_run_id": run_id},
            )
            if self.store.exists(parquet_path) and not self.store.exists(path):
                # Never auto-recover an orphan already referenced by an existing judge epoch:
                # original model provenance (model_name/model_id) cannot be verified from
                # outputs.parquet alone and could relabel prior judgments.
                referencing = [
                    f"{ep['epoch_id']}/{ep['judge_slug']}"
                    for ep in self.epochs()
                    if run_id in ep.get("output_digests", {})
                ]
                if referencing:
                    raise WorkspaceError(
                        f"Incomplete output run {run_id!r} is referenced by existing judge "
                        f"epoch(s) {referencing}; refusing automatic recovery because original "
                        "model provenance cannot be verified.",
                        hint="Restore the original manifest.json or import under a new --run-id "
                        "and start a fresh epoch.",
                        remediation_command=conflict.remediation_command,
                        details={"output_run_id": run_id, "epochs": referencing},
                    )
                # Safely complete an unreferenced interrupted import only when the stored
                # Parquet matches the exact validated content hash of the retried input.
                try:
                    existing_table = _validate_table(
                        "outputs", self._read_table(parquet_path), page_ids=page_ids
                    )
                except (HfHubHTTPError, PrivacyError):
                    raise
                except (WorkspaceError, OSError) as exc:
                    raise WorkspaceError(
                        f"Incomplete output run {run_id!r} has unreadable or invalid "
                        "outputs.parquet.",
                        hint=f"Remove incomplete outputs/{run_id}/ before retrying, or choose "
                        "a new --run-id.",
                        remediation_command=conflict.remediation_command,
                        details={"output_run_id": run_id},
                    ) from exc
                if _output_summary(existing_table)["content_sha256"] != manifest["content_sha256"]:
                    raise WorkspaceError(
                        f"Incomplete output run {run_id!r} has different outputs.parquet content. "
                        "Refusing to overwrite mismatched data.",
                        hint="Retry with the exact original input to finish the interrupted "
                        f"import, or remove outputs/{run_id}/ and choose a new --run-id.",
                        remediation_command=conflict.remediation_command,
                        details={"output_run_id": run_id},
                    )
                self.store.write_bytes_exclusive(path, data)
                _warn(
                    f"Recovered interrupted output run '{self.redact(run_id)}' with identical "
                    "content_sha256; wrote missing manifest.json.",
                    messages,
                )
                return manifest
            try:
                existing = self.read_output_manifest(run_id)
            except (HfHubHTTPError, PrivacyError):
                raise
            except (WorkspaceError, OSError) as exc:
                raise conflict from exc
            if existing["content_sha256"] != manifest["content_sha256"] or not self.store.exists(
                parquet_path
            ):
                raise conflict
            _warn(
                f"Output run '{self.redact(run_id)}' already exists with identical content_sha256; "
                "skipped rewrite.",
                messages,
            )
            return existing
        self.store.write_bytes_exclusive(parquet_path, _parquet(outputs))
        self.store.write_bytes_exclusive(path, data)
        return manifest

    @_redact_errors
    def read_outputs(self, output_run_id: str) -> pa.Table:
        manifest = self.read_output_manifest(output_run_id)
        return self._read_verified_outputs(manifest, self._page_ids())

    def _read_verified_outputs(self, manifest: Row, page_ids: set[str]) -> pa.Table:
        output_run_id = manifest["output_run_id"]
        table = self._read_table(f"outputs/{output_run_id}/outputs.parquet")
        outputs = _validate_table("outputs", table, page_ids=page_ids)
        for name, value in _output_summary(outputs).items():
            if value != manifest[name]:
                raise _invalid(
                    "outputs",
                    f"Mismatched {name} for output_run_id {output_run_id!r}",
                    column=name,
                    output_run_id=output_run_id,
                )
        return outputs

    @_redact_errors
    def has_epoch(self, epoch_id: str, judge_slug: str) -> bool:
        return self.store.exists(f"{_epoch_dir(epoch_id, judge_slug)}/epoch.json")

    @_redact_errors
    def probe_epoch_writable(self, epoch_id: str, judge_slug: str) -> None:
        """Verify checkpoint shard storage is writable before spending paid judge calls."""
        self.store.probe_writable(f"{_epoch_dir(epoch_id, judge_slug)}/runs")

    @_redact_errors
    def write_epoch(
        self, epoch_id: str, judge_slug: str, metadata: Row, *, runs: Sequence[str] | None = None
    ) -> None:
        path = f"{_epoch_dir(epoch_id, judge_slug)}/epoch.json"
        epoch = {
            "snapshot_id": self.snapshot_id,
            "epoch_id": epoch_id,
            "judge_slug": judge_slug,
            "created_at": _now(),
            "output_digests": {},
            **metadata,
        }
        _validate_epoch(epoch, epoch_id, judge_slug, self.snapshot_id)
        if self.store.exists(path):
            raise WorkspaceError(f"Epoch already exists: {path}")
        # Freeze the selected run set at creation (all available runs by default).
        digests = {m["output_run_id"]: m["content_sha256"] for m in self.output_manifests()}
        if runs is not None:
            missing = sorted(set(runs) - digests.keys())
            if missing:
                raise _invalid("votes", f"Unknown output runs: {missing}")
            digests = {run: digests[run] for run in runs}
        for run, expected in epoch["output_digests"].items():
            if digests.get(run) != expected:
                raise _invalid("votes", f"Mismatched output_digests for {run!r}.")
        epoch["output_digests"] = digests
        self.store.write_bytes_exclusive(path, _json_bytes(epoch))

    @_redact_errors
    def read_epoch(self, epoch_id: str, judge_slug: str) -> Row:
        epoch = self._read_json(f"{_epoch_dir(epoch_id, judge_slug)}/epoch.json")
        _validate_epoch(epoch, epoch_id, judge_slug, self.snapshot_id)
        return epoch

    def _validated_votes(
        self, shards: Iterable[pa.Table | Iterable[Row]], digests: dict[str, str]
    ) -> Iterable[Row]:
        page_ids = self._page_ids()
        # Every epoch pin must hold, even for runs without votes or an empty shard set.
        for run, digest in digests.items():
            try:
                manifest = self.read_output_manifest(run)
                if manifest["content_sha256"] != digest:
                    raise _invalid(
                        "votes", f"Mismatched output_digests for {run!r}; start a new epoch."
                    )
                self._read_verified_outputs(manifest, page_ids)
            except WorkspaceNotFoundError as exc:
                raise _invalid("votes", f"Unknown or incomplete output_run_id {run!r}.") from exc
        for shard in shards:
            if isinstance(shard, pa.Table):
                _check_columns("votes", shard.column_names, _fields("votes"))
                shard = _to_pylist(shard)
            for row in shard:
                vote = canonicalize_vote_row(row, page_ids=page_ids)
                for name in ("output_run_a", "output_run_b"):
                    run = vote[name]
                    if run not in digests:
                        raise _invalid(
                            "votes",
                            f"Unknown {name} {run!r} on page_id {vote['page_id']!r}: "
                            "missing from output_digests; start a new epoch.",
                        )
                yield vote

    @_redact_errors
    def write_vote_shard(
        self, epoch_id: str, judge_slug: str, run_id: str, rows: pa.Table | Iterable[Row]
    ) -> None:
        path = f"{_epoch_dir(epoch_id, judge_slug)}/runs/{_slug('run_id', run_id)}.parquet"
        epoch = self.read_epoch(epoch_id, judge_slug)
        if self.store.exists(path):
            raise WorkspaceError(
                f"Vote shard run_id {run_id!r} already exists at {path}",
                hint="Choose a new run_id; vote shards are immutable.",
                remediation_command="ocr-bench schema votes --json",
            )
        table = _union_votes(self._validated_votes([rows], epoch["output_digests"]))
        self.store.write_bytes_exclusive(path, _parquet(table))

    def iter_shard_votes(self, epoch_id: str, judge_slug: str) -> Iterable[Row]:
        """Yield validated votes before deduplication discards alternative reasons."""
        epoch = self.read_epoch(epoch_id, judge_slug)
        prefix = f"{_epoch_dir(epoch_id, judge_slug)}/runs"
        shards = (
            self._read_table(path)
            for path in self.store.list_files(prefix)
            if path.startswith(prefix + "/")
            and path.endswith(".parquet")
            and _SLUG.fullmatch(path.removeprefix(prefix + "/").removesuffix(".parquet"))
        )
        try:
            yield from self._validated_votes(shards, epoch["output_digests"])
        except WorkspaceError as exc:
            self.redact_error(exc)
            raise

    @_redact_errors
    def load_epoch_votes(self, epoch_id: str, judge_slug: str) -> pa.Table:
        return _union_votes(self.iter_shard_votes(epoch_id, judge_slug))

    def output_manifests(self) -> Iterable[Row]:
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
                    hint = (
                        f"Re-run add-output --run-id {run} with the original input to complete "
                        f"the interrupted import, or remove incomplete outputs/{run}/."
                        if name == "manifest.json"
                        else f"Remove incomplete outputs/{run}/ and re-import under a new --run-id."
                    )
                    raise WorkspaceNotFoundError(
                        f"Incomplete output_run_id {run!r}: missing {name}.",
                        hint=hint,
                        details={"output_run_id": run, "missing": name},
                    )
            if parts[2] == "manifest.json":
                yield self.read_output_manifest(run)

    @_redact_errors
    def epochs(self) -> list[Row]:
        epochs = []
        for path in self.store.list_files("judgments"):
            if path.endswith("/epoch.json"):
                parts = path.split("/")
                if len(parts) != 4:
                    raise _invalid("votes", f"Invalid epoch path {path!r}")
                epochs.append(self.read_epoch(parts[1], parts[2]))
        return epochs

    @_redact_errors
    def has_gt_for_split(self, split: str) -> bool:
        """Return True if workspace metadata records GT for ``split`` (never reads gt.parquet)."""
        counts = self._config.get("gt_counts_by_split")
        if isinstance(counts, dict):
            return counts.get(split, 0) > 0
        return "gt_sha256" in self._config

    @_redact_errors
    def inspect(self) -> Row:
        pages = self.read_pages()
        gt = self._read_layer("gt", _GT, pages)
        rules = self._read_layer("rules", _RULES, pages)
        outputs = [{k: v for k, v in m.items() if k != "extra"} for m in self.output_manifests()]
        epochs = self.epochs()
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
        split_counts = dict(Counter(_to_pylist(pages["split"])))
        gt_counts_by_split: dict[str, int] = {split: 0 for split in sorted(split_counts)}
        if gt is not None:
            page_splits = dict(
                zip(_to_pylist(pages["page_id"]), _to_pylist(pages["split"]), strict=True)
            )
            for pid in _to_pylist(gt["page_id"]):
                split = page_splits.get(pid)
                if split is not None:
                    gt_counts_by_split[split] = gt_counts_by_split.get(split, 0) + 1
        report = {
            **{name: self._config[name] for name in public},
            "has_commitment_salt": True,
            "n_pages": len(pages),
            "n_documents": len(set(_to_pylist(pages["document_id"]))),
            "split_counts": split_counts,
            "gt_rows": len(gt) if gt is not None else None,
            "gt_counts_by_split": gt_counts_by_split,
            "rules_rows": len(rules) if rules is not None else None,
            "outputs": outputs,
            "epochs": epochs,
        }
        return self.redact(report)
