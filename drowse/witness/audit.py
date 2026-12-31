"""Local, capability-scoped audit tickets and detached, server-authenticated verdicts."""

from __future__ import annotations

import hmac
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

from drowse.base.atomic import artifact_lock, write_bytes_atomic
from drowse.base.integrity import is_sha256_digest

from .bundle import MAX_BYTES, Evidence, Row, bundle_bytes, canonical, sha256, utc_now
from .errors import AuditDenied, WitnessConflict, WitnessError
from .verifier import verify_witness_bundle

TOKEN_PREFIX = "drowse_audit_v1"  # Whole base64 quanta for the WebSocket subprotocol.


@dataclass(frozen=True)
class AuditTicket:
    audit_id: str
    bundle_sha256: str
    workspace_revision: int | None
    read_only: bool = True


class AuditStore:
    """One app's short-lived capabilities. Only explicitly sealed runs persist."""

    def __init__(self, root: Path):
        self.root = root
        self._lock = RLock()
        self._tickets: dict[str, tuple[AuditTicket, bool]] = {}  # ticket and whether it requires a snapshot
        self._runs: dict[str, tuple[Evidence, int]] = {}
        self._snapshots: dict[str, bytes] = {}

    def retain(self, evidence: Evidence) -> str:
        """Return a transient result ID. Evict runs FIFO above 32 runs or 128 MiB total."""
        size = len(canonical(vars(evidence)))
        if size > MAX_BYTES:
            raise WitnessError("Experiment too large for witness capture")
        key = secrets.token_urlsafe(24)
        with self._lock:
            self._runs[key] = evidence, size
            while len(self._runs) > 32 or sum(size for _, size in self._runs.values()) > MAX_BYTES:
                self._runs.pop(next(iter(self._runs)))
        return key

    def result(self, key: str) -> Evidence:
        with self._lock:
            if key not in self._runs:
                raise WitnessError("Unknown or expired result_id")
            return self._runs[key][0]

    def path(self, digest: str) -> Path:
        if not is_sha256_digest(digest):
            raise WitnessError("Invalid bundle digest")
        return self.root / f"{digest}.drowse-witness.zip"

    def seal(self, evidence: Evidence, **kwargs: Any) -> Row:
        """Persist a witness ZIP by SHA-256 and return its digest, filename and protocol."""
        data = bundle_bytes(**vars(evidence), **kwargs)
        digest = sha256(data)
        dest = self.path(digest)
        write_bytes_atomic(dest, data)
        return dict(bundle_sha256=digest, filename=dest.name, protocol=evidence.protocol)

    def _read(self, digest: str) -> bytes:
        path = self.path(digest)
        if not path.is_file() or path.is_symlink():
            raise WitnessError("No such sealed bundle")
        with path.open("rb") as f:
            data = f.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or sha256(data) != digest:
            raise WitnessConflict("Sealed bundle changed")
        return data

    def read_bytes(self, digest: str) -> bytes:
        return self._read(digest)

    def open_uploaded(self, raw: bytes) -> AuditTicket:
        """Issue a bearer ticket for an uploaded PASS or FAIL_CLAIM witness.

        Uploads share the in-memory snapshot LRU (32 entries, 128 MiB total).
        """
        if len(raw) > MAX_BYTES:
            raise WitnessError("Archive exceeds size limit")
        report = verify_witness_bundle(raw)
        if report.status not in ("PASS", "FAIL_CLAIM"):
            raise WitnessError(f"Cannot audit uploaded bundle: {report.status}")
        return self._issue(sha256(raw), None, raw)

    def open(
        self, *, digest: str | None = None, revision: int | None = None, snapshot: Evidence | None = None
    ) -> AuditTicket:
        """Issue a read-only drowse_audit_v1* bearer ticket for a seal or revision snapshot."""
        if digest is not None:
            self._read(digest)
            return self._issue(digest, revision)
        elif snapshot is None or revision is None:
            raise WitnessError("Choose a sealed bundle or a workspace revision")
        data = bundle_bytes(**vars(snapshot))
        return self._issue(sha256(data), revision, data)

    def _issue(self, digest: str, revision: int | None, data: bytes | None = None) -> AuditTicket:
        ticket = AuditTicket(TOKEN_PREFIX + secrets.token_urlsafe(32), digest, revision)
        with self._lock:
            if data is not None:
                self._snapshots.pop(digest, None)
                self._snapshots[digest] = data
                while sum(map(len, self._snapshots.values())) > MAX_BYTES or len(self._snapshots) > 32:
                    self._snapshots.pop(next(iter(self._snapshots)))
            self._tickets[ticket.audit_id] = ticket, data is not None
            if len(self._tickets) > 1024:
                self._tickets.pop(next(iter(self._tickets)))
        return ticket

    def has_ticket(self, audit_id: str) -> bool:
        with self._lock:
            entry = self._tickets.get(audit_id)
            if entry is None:
                return False
            ticket, snapshot = entry
            if snapshot:
                return ticket.bundle_sha256 in self._snapshots
            return self.path(ticket.bundle_sha256).is_file()

    def resolve(self, audit_id: str, revision: int) -> tuple[AuditTicket, bytes]:
        """Resolve a bearer token to its ticket and bytes, checking any revision pin.

        Tickets expire FIFO after 1024 entries. Snapshot access refreshes its
        LRU position, while disk reads recheck the sealed digest.
        """
        with self._lock:
            entry = self._tickets.get(audit_id)
            if entry is None:
                raise AuditDenied("Unknown or expired audit ticket")
            ticket, snapshot = entry
            if ticket.workspace_revision is not None and revision != ticket.workspace_revision:
                raise WitnessConflict("Workspace revision changed")
            if snapshot:
                data = self._snapshots.pop(ticket.bundle_sha256, None)
                if data is None:
                    if ticket.workspace_revision is not None:
                        raise AuditDenied("Workspace snapshot expired")
                    raise AuditDenied("Snapshot expired")
                self._snapshots[ticket.bundle_sha256] = data
                return ticket, data
        return ticket, self._read(ticket.bundle_sha256)

    def _mac(self, record: Row) -> str:
        path = self.root / "attestation.key"
        with artifact_lock(path):
            if not path.exists():
                write_bytes_atomic(path, secrets.token_bytes(32))
            key = path.read_bytes()
        return hmac.digest(key, canonical(record), "sha256").hex()

    def authentic(self, record: Row) -> bool:
        """Check the record's HMAC-SHA256 signature with this store's persistent key."""
        fields = dict(record)
        signature = fields.pop("signature", "")
        return isinstance(signature, str) and signature.isascii() and hmac.compare_digest(signature, self._mac(fields))

    def sign(
        self, audit_id: str, revision: int, *, auditor_id: str, model: str, verdict: str, findings: list[str]
    ) -> Row:
        """Append a detached HMAC-SHA256 attestation to the bundle's JSONL log.

        The store persists its local signing key in attestation.key and syncs
        the record to disk before returning it.
        """
        ticket, _ = self.resolve(audit_id, revision)
        if verdict not in {"APPROVED", "VETOED"} or not auditor_id.strip() or not model.strip():
            raise WitnessError("Expected auditor, model and verdict")
        record: Row = dict(
            auditor_id=auditor_id,
            model=model,
            verdict=verdict,
            findings=findings,
            bundle_sha256=ticket.bundle_sha256,
            timestamp_utc=utc_now(),
            algorithm="HMAC-SHA256",
        )
        record["signature"] = self._mac(record)
        path = self.root / f"{ticket.bundle_sha256}.attestations.jsonl"
        with artifact_lock(path), path.open("ab") as handle:
            handle.write(canonical(record) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        return record
