"""Session-local cache diagnostics, counterfactual forwards and register handoff."""
from __future__ import annotations

import base64
import binascii
import os
from typing import Literal

from fastapi import APIRouter, FastAPI
from pydantic import Field, StrictInt
from typing_extensions import TypedDict

from drowse.errors import MemorySurgeryError
from drowse.memory.lineage import ReplayParity, RopeCheck, verify_cold_replay_parity
from drowse.memory.register_sidecar import RegisterSidecar, RegisterTelemetry, sidecar_final_norm
from drowse.memory.register_v41 import inspect_safetensors_kind, prototype_slots, resolve_checkpoint_path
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
    sidecar_unavailable: str | None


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
    safetensors_base64: str | None = Field(default=None, max_length=131_072)
    checkpoint_base64: str | None = Field(default=None, max_length=32_000_000)
    checkpoint_path: str | None = Field(default=None, min_length=1, max_length=4096)


class ImportStateRequest(NativeRequest):
    safetensors_base64: str = Field(min_length=1, max_length=131_072)


def _decode(encoded: str) -> bytes:
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MemorySurgeryError("Expected base64 safetensors") from exc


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
            unavailable = None
            try:
                sidecar_final_norm(session._forward_model())
            except MemorySurgeryError as exc:
                unavailable = str(exc)
            return MemoryStatus(
                lineage_key=session.cache_lineage(bool(entry and entry.static)).digest(),
                prefix_lineage_key=entry.lineage_key.digest() if entry else None,
                prefix_tokens=entry.prefix_len if entry else 0, hits=cache.hits, misses=cache.misses,
                lineage_mismatches=cache.lineage_mismatches, aborts=cache.aborts, rope=session.rope_check,
                sidecar=session.sidecar.telemetry() if session.sidecar else None,
                sidecar_unavailable=unavailable,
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
                if options.checkpoint_path is not None and options.checkpoint_base64 is not None:
                    raise MemorySurgeryError("Supply either checkpoint_path or checkpoint_base64")
                fingerprint = session.cache_lineage().loaded_model_fingerprint
                source: bytes | None = None
                if options.checkpoint_path is not None:
                    path = resolve_checkpoint_path(
                        options.checkpoint_path,
                        root=os.getenv("DROWSE_SIDECAR_ROOT") or os.getenv("DROWSE_ADAPTER_ROOT"),
                    )
                    try:
                        source = path.read_bytes()
                    except OSError as exc:
                        raise MemorySurgeryError("Cannot read register file") from exc
                elif options.checkpoint_base64 is not None:
                    source = _decode(options.checkpoint_base64)
                state = _decode(options.safetensors_base64) if options.safetensors_base64 is not None else None
                # A file from Save state can reopen its zero-readback prototype
                # directly. A trained bank also needs the original weights.
                if source is not None and inspect_safetensors_kind(source) != "v41_checkpoint":
                    if state is not None:
                        raise MemorySurgeryError("Supply one saved state, or a trained checkpoint and its state")
                    state, source = source, None
                if source is not None:
                    candidate = RegisterSidecar.from_checkpoint(
                        source, model=session._forward_model(), model_fingerprint=fingerprint,
                    )
                else:
                    slots = options.n_slots
                    if state is not None:
                        if inspect_safetensors_kind(state) != "prototype_state":
                            raise MemorySurgeryError("Load the matching trained checkpoint first, then import its state")
                        slots = prototype_slots(state)
                        if "n_slots" in options.model_fields_set and slots != options.n_slots:
                            raise MemorySurgeryError("Bank size does not match the saved state")
                    candidate = RegisterSidecar(session.model_info["hidden_dim"], fingerprint, n_slots=slots)
                if state is not None:
                    candidate.import_state(state)
                session.attach_sidecar(candidate)
                return snapshot()
        async with session_lock(app):
            return await run_in_thread(work)

    @router.post("/sidecar/import")
    async def import_state(req: ImportStateRequest) -> MemoryStatus:
        def work() -> MemoryStatus:
            with exclusive_or_busy(session):
                resident().import_state(_decode(req.safetensors_base64))
                session.prefix_cache.clear()
                return snapshot()
        async with session_lock(app):
            return await run_in_thread(work)

    @router.post("/sidecar/detach")
    async def detach() -> MemoryStatus:
        def work() -> MemoryStatus:
            with exclusive_or_busy(session):
                session.detach_sidecar()
                return snapshot()
        async with session_lock(app):
            return await run_in_thread(work)

    @router.post("/sidecar/reset")
    async def reset() -> MemoryStatus:
        def work() -> MemoryStatus:
            with exclusive_or_busy(session):
                resident().reset()
                session.prefix_cache.clear()
                return snapshot()
        async with session_lock(app):
            return await run_in_thread(work)

    @router.post("/sidecar/export")
    async def export() -> StateExport:
        def work() -> StateExport:
            with exclusive_or_busy(session):
                bank = resident()
                return StateExport(safetensors_base64=base64.b64encode(bank.export_state()).decode(),
                                   sha256=bank.lineage_digest(bank.model_fingerprint))
        async with session_lock(app):
            return await run_in_thread(work)

    app.include_router(router)
