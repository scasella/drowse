"""Session-local cache diagnostics, counterfactual forwards and register handoff."""
from __future__ import annotations

import base64
import binascii
from typing import Literal

from fastapi import APIRouter, FastAPI
from pydantic import Field, StrictInt
from typing_extensions import TypedDict

from drowse.errors import MemorySurgeryError
from drowse.memory.lineage import ReplayParity, RopeCheck, verify_cold_replay_parity
from drowse.memory.register_sidecar import RegisterSidecar, RegisterTelemetry
from drowse.memory.transplant import Component, StateTransplantSpec, TransplantResult, run_state_transplant
from drowse.server.runtime import NativeRequest, exclusive_or_busy, run_in_thread, session_lock
from drowse.session.session import DrowseSession


class MemoryStatus(TypedDict):
    lineage_key: str
    prefix_lineage_key: str | None
    prefix_tokens: int
    hits: int
    misses: int
    lineage_mismatches: int
    aborts: int
    rope: RopeCheck
    sidecar: RegisterTelemetry | None


class StateExport(TypedDict):
    safetensors_base64: str
    sha256: str


class ParityRequest(NativeRequest):
    prompt_prefix: str | list[StrictInt]
    suffix: str | list[StrictInt]
    steering: str | None = None


class TransplantRequest(NativeRequest):
    donor_input: str | list[StrictInt]
    recipient_input: str | list[StrictInt]
    component: Component = "full_KV"
    layers: tuple[StrictInt, ...] | None = None
    kv_heads: tuple[StrictInt, ...] | None = None
    span: tuple[StrictInt, StrictInt] | None = None
    followers: StrictInt = 0
    write_mask_before: bool = True
    decision_cue_token: str | StrictInt | None = None
    max_new_tokens: StrictInt = Field(default=16, ge=1, le=256)


class AttachRequest(NativeRequest):
    n_slots: Literal[16, 32] = 16
    safetensors_base64: str | None = Field(default=None, max_length=65536)


def register_memory_routes(app: FastAPI) -> None:
    session: DrowseSession = app.state.session
    router = APIRouter(prefix="/drowse/v1/memory")

    def resident() -> RegisterSidecar:
        if session.sidecar is None:
            raise MemorySurgeryError("Attach a register sidecar first")
        return session.sidecar

    def snapshot() -> MemoryStatus:
        with exclusive_or_busy(session):
            cache = session.prefix_cache
            entry = cache.entry
            return MemoryStatus(
                lineage_key=session.cache_lineage(bool(entry and entry.static)).digest(),
                prefix_lineage_key=entry.lineage_key.digest() if entry else None,
                prefix_tokens=entry.prefix_len if entry else 0, hits=cache.hits, misses=cache.misses,
                lineage_mismatches=cache.lineage_mismatches, aborts=cache.aborts, rope=session.rope_check,
                sidecar=session.sidecar.telemetry() if session.sidecar else None,
            )

    @router.get("/status")
    async def status() -> MemoryStatus:
        async with session_lock(app):
            return await run_in_thread(snapshot)

    @router.post("/parity")
    async def parity(req: ParityRequest) -> ReplayParity:
        async with session_lock(app):
            return await run_in_thread(verify_cold_replay_parity, session, req.prompt_prefix, req.suffix,
                                       steering=req.steering)

    @router.post("/transplant")
    async def transplant(req: TransplantRequest) -> TransplantResult:
        spec = StateTransplantSpec(req.component, req.layers, req.kv_heads, req.span,
                                   req.followers, req.write_mask_before)
        async with session_lock(app):
            return await run_in_thread(run_state_transplant, session, req.donor_input, req.recipient_input, spec,
                                       decision_cue_token=req.decision_cue_token, max_new_tokens=req.max_new_tokens)

    @router.post("/sidecar/attach")
    async def attach(req: AttachRequest | None = None) -> MemoryStatus:
        def work() -> MemoryStatus:
            with exclusive_or_busy(session):
                options = req or AttachRequest()
                candidate = RegisterSidecar(session.model_info["hidden_dim"],
                                            session.cache_lineage().loaded_model_fingerprint, n_slots=options.n_slots)
                if options.safetensors_base64 is not None:
                    try:
                        payload = base64.b64decode(options.safetensors_base64, validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise MemorySurgeryError("Expected base64 safetensors") from exc
                    candidate.import_state(payload)
                session.attach_sidecar(candidate)
                return snapshot()
        async with session_lock(app):
            return await run_in_thread(work)

    @router.post("/sidecar/reset")
    async def reset() -> MemoryStatus:
        def work() -> MemoryStatus:
            with exclusive_or_busy(session):
                resident().reset()
                return snapshot()
        async with session_lock(app):
            return await run_in_thread(work)

    @router.post("/sidecar/export")
    async def export() -> StateExport:
        def work() -> StateExport:
            with exclusive_or_busy(session):
                bank = resident()
                return StateExport(safetensors_base64=base64.b64encode(bank.export_state()).decode(),
                                   sha256=bank.state.digest(bank.model_fingerprint))
        async with session_lock(app):
            return await run_in_thread(work)

    app.include_router(router)
