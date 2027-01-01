"""Native witness actions. Callers never supply filesystem paths or executable programs."""

import base64
import binascii
from dataclasses import asdict
from typing import Literal, cast

from fastapi import FastAPI, Request, Response
from pydantic import Field, FiniteFloat

from drowse.base.paths import drowse_home
from drowse.witness import replay_witness_bundle, verify_witness_bundle
from drowse.witness.audit import AuditStore
from drowse.witness.bundle import MAX_BYTES
from drowse.witness.capture import capture_loom
from drowse.witness.errors import AuditDenied, WitnessConflict, WitnessError
from drowse.witness.xray import run_model_xray
from .response_models import (
    AuditTicketJSON,
    AttestationJSON,
    WitnessReplayJSON,
    WitnessSealJSON,
    WitnessVerificationJSON,
    ModelXRayJSON,
)
from .runtime import NativeRequest, run_in_thread, session_lock


class Claim(NativeRequest):
    id: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    op: Literal[">=", "<=", ">", "<", "=="]
    threshold: FiniteFloat
    claimed_value: FiniteFloat


class Lockbox(NativeRequest):
    dev_hashes: list[str] = Field(default_factory=list)
    eval_hashes: list[str] = Field(default_factory=list)
    excluded_hashes: list[str] = Field(default_factory=list)


class Seal(NativeRequest):
    result_id: str | None = None
    expected_revision: int | None = None
    claims: list[Claim] = Field(default_factory=list)
    split_lockbox: Lockbox = Field(default_factory=Lockbox)


class XRay(NativeRequest):
    checks: list[str] | None = None
    seed: int = 0
    max_tokens: int = Field(24, ge=1)
    include_envelope: bool = True
    expected_revision: int | None = None


class OpenAudit(NativeRequest):
    bundle_sha256: str | None = None
    workspace_revision: int | None = Field(None, ge=0)


class UploadAudit(NativeRequest):
    bundle_base64: str = Field(min_length=1)


class Audit(NativeRequest):
    audit_id: str | None = None

    def token(self, request: Request) -> str:
        token = getattr(request.state, "audit_id", None)
        if token and self.audit_id and token != self.audit_id:
            raise AuditDenied("Audit ticket mismatch")
        if not token and not self.audit_id:
            raise AuditDenied("An audit ticket is required")
        return token or self.audit_id or ""


class Sign(Audit):
    auditor_id: str
    model: str
    verdict: Literal["APPROVED", "VETOED"]
    findings: list[str]


def register_witness_routes(app: FastAPI) -> None:
    session = app.state.session
    if not hasattr(app.state, "witness"):
        app.state.witness = AuditStore(drowse_home() / "witness")
    store: AuditStore = app.state.witness

    def check(revision: int | None) -> None:
        if revision is not None and revision != session.tree.rev:
            raise WitnessConflict("Workspace revision changed")

    @app.post("/drowse/v1/witness/seal")
    async def seal(req: Seal) -> WitnessSealJSON:
        async with session_lock(app):
            check(req.expected_revision)
            evidence = (
                store.result(req.result_id) if req.result_id is not None else await run_in_thread(capture_loom, session)
            )
            return cast(
                WitnessSealJSON,
                await run_in_thread(
                    store.seal,
                    evidence,
                    split_lockbox=req.split_lockbox.model_dump(),
                    claims=[c.model_dump() for c in req.claims],
                ),
            )

    @app.post("/drowse/v1/witness/xray")
    async def xray(req: XRay) -> ModelXRayJSON:
        async with session_lock(app):
            check(req.expected_revision)
            report = await run_in_thread(run_model_xray, session, **req.model_dump(exclude={"expected_revision"}))
            key = await run_in_thread(store.retain, report.evidence)
            return cast(ModelXRayJSON, dict(report.to_dict(), result_id=key))

    @app.get(
        "/drowse/v1/witness/bundles/{bundle_sha256}",
        response_class=Response,
        responses={200: {"content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}}}},
    )
    async def download(bundle_sha256: str) -> Response:
        raw = await run_in_thread(store.read_bytes, bundle_sha256)
        return Response(
            content=raw,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{bundle_sha256}.drowse-witness.zip"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.post("/drowse/v1/witness/audit/upload")
    async def upload_audit(req: UploadAudit) -> AuditTicketJSON:
        if len(req.bundle_base64) > 4 * ((MAX_BYTES + 2) // 3):
            raise WitnessError("Archive exceeds size limit")
        try:
            raw = base64.b64decode(req.bundle_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise WitnessError("Invalid base64 witness bundle") from exc
        if len(raw) > MAX_BYTES:
            raise WitnessError("Archive exceeds size limit")
        ticket = await run_in_thread(store.open_uploaded, raw)
        return cast(AuditTicketJSON, asdict(ticket))

    @app.post("/drowse/v1/witness/audit/open")
    async def open_audit(req: OpenAudit) -> AuditTicketJSON:
        if (req.bundle_sha256 is None) == (req.workspace_revision is None):
            raise WitnessError("Choose exactly one of bundle_sha256 or workspace_revision")
        async with session_lock(app):
            check(req.workspace_revision)
            snapshot = await run_in_thread(capture_loom, session) if req.workspace_revision is not None else None
            ticket = await run_in_thread(
                store.open, digest=req.bundle_sha256, revision=req.workspace_revision, snapshot=snapshot
            )
            return cast(AuditTicketJSON, asdict(ticket))

    @app.post("/drowse/v1/witness/verify")
    async def verify(req: Audit, request: Request) -> WitnessVerificationJSON:
        _, data = await run_in_thread(store.resolve, req.token(request), session.tree.rev)
        report = await run_in_thread(verify_witness_bundle, data)
        return cast(WitnessVerificationJSON, report.to_dict())

    @app.post("/drowse/v1/witness/replay")
    async def replay(req: Audit, request: Request) -> WitnessReplayJSON:
        async with session_lock(app):
            _, data = await run_in_thread(store.resolve, req.token(request), session.tree.rev)
            result = await run_in_thread(replay_witness_bundle, session, data)
            return cast(WitnessReplayJSON, result.to_dict())

    @app.post("/drowse/v1/witness/sign")
    async def sign(req: Sign, request: Request) -> AttestationJSON:
        async with session_lock(app):
            record = await run_in_thread(
                store.sign, req.token(request), session.tree.rev, **req.model_dump(exclude={"audit_id"})
            )
            return cast(AttestationJSON, record)
