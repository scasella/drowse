"""Version-one witness codec. The inventory covers content, the external digest pins the seal."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import tempfile
import zipfile
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from drowse import __version__
from drowse.base.atomic import write_bytes_atomic
from drowse.base.integrity import is_sha256_digest
from .errors import WitnessError

PROTOCOLS = {"envelope", "null_arena", "crossed_s4", "multi_foil", "xray", "custom"}
REQUIRED = {"manifest.json", "program.json", "receipts.jsonl", "split_lockbox.json", "claims.json"}
MAX_BYTES = 128 * 1024 * 1024
Row = dict[str, Any]
Source = str | Path | bytes


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (ValueError, TypeError) as exc:
        raise WitnessError("Expected finite, JSON-serializable witness data") from exc


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise WitnessError("Duplicate JSON key")
    return obj


def decode(raw: bytes) -> Any:
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    canonical(obj)  # reject nonfinite constants, including overflowed exponents
    return obj


@dataclass(frozen=True)
class SplitLockbox:
    """SHA-256 digests of canonical items by split.

    An evaluation digest leaks if it also occurs in dev or excluded.
    Verification also rejects evaluation items missing from the lockbox.
    """

    dev_hashes: tuple[str, ...] = ()
    eval_hashes: tuple[str, ...] = ()
    excluded_hashes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, values in asdict(self).items():
            if not isinstance(values, (tuple, list)) or any(not is_sha256_digest(v) for v in values):
                raise WitnessError(f"{name} requires an array of SHA-256 hex digests")
            object.__setattr__(self, name, tuple(dict.fromkeys(values)))

    def append(self, split: str, items: Iterable[Any]) -> SplitLockbox:
        key = split + "_hashes"
        fields = asdict(self)
        if key not in fields:
            raise WitnessError("Expected dev, eval or excluded")
        fields[key] += tuple(sha256(canonical(item)) for item in items)
        return SplitLockbox(**fields)

    @property
    def leaks(self) -> set[str]:
        return set(self.eval_hashes).intersection(self.dev_hashes + self.excluded_hashes)


def _receipt_rows(rows: Iterable[object]) -> Iterable[Row]:
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("trials", []), (list, tuple)):
            raise WitnessError("Expected receipt objects and an array of trials")
        yield row
        yield from _receipt_rows(row.get("trials", []))


def validate_programs(rows: Iterable[Row], programs: dict[str, str]) -> None:
    refs = set()
    for row in _receipt_rows(rows):
        if row.get("steering"):
            digest = row.get("program_sha256")
            if not isinstance(digest, str) or digest not in programs:
                raise WitnessError("Missing program for steered receipt")
            refs.add(digest)
        elif "program_sha256" in row:
            raise WitnessError("Unsteered receipt references a program")
    if refs != programs.keys():
        raise WitnessError("Unreferenced program in witness")


def evaluation_items(rows: Iterable[Row]) -> Iterable[Any]:
    """Cover each original item and each individual prompt, including nested batteries."""
    for row in _receipt_rows(rows):
        if not any(row.get(k) is not None for k in ("item", "prompt", "item_id")):
            raise WitnessError("A receipt needs an item or prompt")
        for key in ("item", "prompt", "item_id"):
            if row.get(key) is not None:
                yield row[key]
                break
        panels = row.get("panels", [])
        if not isinstance(panels, (list, tuple)):
            raise WitnessError("Expected an array of panels")
        for panel in panels:
            if not isinstance(panel, dict) or "prompt" not in panel:
                raise WitnessError("A panel needs a prompt")
            yield panel["prompt"]


@dataclass
class Evidence:
    """Receipts, summary and model fingerprints for a single protocol.

    Steered receipts reference exact program JSON by its SHA-256 digest,
    so repeated trials can share a single archive member.
    """

    protocol: str
    receipts: list[Row]
    summary: Row = field(default_factory=dict)
    programs: dict[str, str] = field(default_factory=dict)
    model_source_fingerprint: str | None = None
    loaded_model_fingerprint: str | None = None

    def record_program(self, row: Row, text: str) -> None:
        digest = sha256(text.encode())
        row["program_sha256"] = digest
        self.programs[digest] = text

    def seal(self, path: str | Path, **kwargs: Any) -> Path:
        return seal_witness_bundle(path, **vars(self), **kwargs)


def inventory(files: dict[str, bytes]) -> dict[str, str]:
    return {k: sha256(v) for k, v in sorted(files.items()) if k != "manifest.json"}


def _bounds(name: str, size: int, total: int) -> None:
    if name not in REQUIRED and not re.fullmatch(r"program-[a-f0-9]{64}\.json", name):
        raise WitnessError(f"Unexpected or unsafe member {name!r}")
    if total > MAX_BYTES or (name == "manifest.json" and size > 1024 * 1024):
        raise WitnessError("Witness exceeds size limit")


def read_members(source: Source) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    total = 0
    if not isinstance(source, bytes):
        path = Path(source)
        if path.is_dir():
            for child in path.iterdir():
                _bounds(child.name, 0, total)
                if len(files) >= 4096 or not stat.S_ISREG(child.lstat().st_mode):
                    raise WitnessError("Expected bounded regular files")
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                with os.fdopen(os.open(child, flags), "rb") as handle:
                    info = os.fstat(handle.fileno())
                    if not stat.S_ISREG(info.st_mode):
                        raise WitnessError("Expected a regular file")
                    total += info.st_size
                    _bounds(child.name, info.st_size, total)
                    raw = handle.read(info.st_size + 1)
                if len(raw) != info.st_size:
                    raise WitnessError("File changed while reading")
                files[child.name] = raw
            return files
        with path.open("rb") as handle:
            source = handle.read(MAX_BYTES + 1)
    if len(source) > MAX_BYTES:
        raise WitnessError("Archive exceeds size limit")
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        if len(archive.infolist()) > 4096:
            raise WitnessError("Too many archive entries")
        for entry in archive.infolist():
            name = entry.filename
            _bounds(name, entry.file_size, total + entry.file_size)
            ratio_limit = 100 * max(entry.compress_size, 1)
            if (
                entry.orig_filename != name
                or name in files
                or entry.flag_bits & 1
                or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or entry.file_size > ratio_limit
            ):
                raise WitnessError("Unsafe archive entry")
            # ZipExtFile itself truncates at file_size. Allow one sentinel byte
            # so an understated length cannot silently hide excess output.
            bounded = copy(entry)
            bounded.file_size += 1
            with archive.open(bounded) as member:
                data = member.read(entry.file_size + 1)
            total += len(data)
            if len(data) != entry.file_size or total > MAX_BYTES or len(data) > ratio_limit:
                raise WitnessError("Truncated or oversized archive entry")
            files[name] = data
    return files


def bundle_bytes(
    *,
    protocol: str,
    receipts: Iterable[Row],
    summary: Row | None = None,
    claims: Iterable[Row] = (),
    split_lockbox: SplitLockbox | Row | None = None,
    program: Any = None,
    programs: dict[str, str] | None = None,
    model_source_fingerprint: str | None = None,
    loaded_model_fingerprint: str | None = None,
    capture_sha256: str | None = None,
    git_revision: str | None = None,
) -> bytes:
    """Build a witness ZIP bounded by MAX_BYTES (128 MiB).

    Members are manifest.json, receipts.jsonl, split_lockbox.json, claims.json
    and program.json (null without steering), plus program-<sha>.json for each
    additional program. Evaluation items are added to the lockbox automatically.
    Sorted ZIP_STORED entries with fixed ZIP metadata give deterministic packing
    for fixed contents. The manifest records a fresh UTC creation time.
    """
    from .metrics import recompute

    rows = list(receipts)
    if protocol not in PROTOCOLS or not rows:
        raise WitnessError("Expected a known protocol and nonempty receipts")
    lock = split_lockbox if isinstance(split_lockbox, SplitLockbox) else SplitLockbox(**(split_lockbox or {}))
    lock = lock.append("eval", evaluation_items(rows))
    texts = dict(programs or {})
    if program is not None:
        raw = program if isinstance(program, str) else program.to_json()
        digest = sha256(raw.encode())
        texts[digest] = raw
        # Apply the default to steered trials without modifying the caller's receipts.
        rows = deepcopy(rows)
        for row in _receipt_rows(rows):
            if row.get("steering"):
                row.setdefault("program_sha256", digest)
    validate_programs(rows, texts)
    files = {"program.json": b"null"}
    for index, (digest, text) in enumerate(texts.items()):
        if digest != sha256(text.encode()) or not isinstance(decode(text.encode()), dict):
            raise WitnessError("Invalid program")
        files[f"program-{digest}.json" if index else "program.json"] = text.encode()
    metrics = recompute(protocol, rows)
    files["claims.json"] = canonical({"summary": {**metrics, **(summary or {})}, "claims": list(claims)})
    files["receipts.jsonl"] = b"".join(canonical(row) + b"\n" for row in rows)
    files["split_lockbox.json"] = canonical(asdict(lock))
    files["manifest.json"] = canonical(
        dict(
            format_version=1,
            created_at_utc=utc_now(),
            drowse_version=__version__,
            model_source_fingerprint=model_source_fingerprint,
            loaded_model_fingerprint=loaded_model_fingerprint,
            capture_sha256=capture_sha256,
            git_revision=git_revision,
            protocol=protocol,
            sha256_inventory=inventory(files),
        )
    )
    if len(files) > 4096:
        raise WitnessError("Too many programs")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in sorted(files.items()):
            _bounds(name, len(data), buf.tell() + len(data))
            archive.writestr(zipfile.ZipInfo(name), data)
    if buf.tell() > MAX_BYTES:
        raise WitnessError("Archive exceeds size limit")
    return buf.getvalue()


def seal_witness_bundle(path: str | Path, **kwargs: Any) -> Path:
    """Publish the bounded witness atomically and return its path.

    A .zip destination receives the archive from ``bundle_bytes``. Otherwise
    stage the same members in a directory and rename it into place.
    """
    dest = Path(path)
    raw = bundle_bytes(**kwargs)
    if dest.suffix == ".zip":
        write_bytes_atomic(dest, raw)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
            for name, content in read_members(raw).items():
                write_bytes_atomic(Path(stage) / name, content)
            try:
                Path(stage).rename(dest)
            except OSError as exc:
                raise WitnessError("Cannot publish witness directory at destination") from exc
    return dest
