"""Native LoRA overlays and stateless comparisons on the server's model.

Set DROWSE_ADAPTER_ROOT to a directory to restrict HTTP /load to paths
inside it. The loader resolves symlinks for the source, weights and config.
Unset permits any server-readable location. HTTP /audit uses mounted names
only. The offline CLI is independent of this server setting.
"""

import os

from fastapi import APIRouter, FastAPI
from pydantic import Field, FiniteFloat, model_validator
from typing_extensions import Self

from drowse.adapters import (
    AdapterError,
    audit_adapters,
    capture_adapter_subspace,
    measure_nullspace_leakage,
    preview_collision_repair,
    scan_token_collisions,
)
from drowse.adapters.audit import WeightAudit
from drowse.adapters.collision import CollisionReport, LeakageReport, RepairMode
from drowse.adapters.runtime import AdapterInfo
from drowse.generation.sampling import SamplingConfig
from drowse.server.response_models import AdapterComparison, AdapterList
from drowse.server.runtime import NativeRequest, run_in_thread, session_lock
from drowse.session.session import DrowseSession

MatrixInput = list[list[FiniteFloat]] | dict[str, list[list[FiniteFloat]]]


class MountOptions(NativeRequest):
    scale: FiniteFloat = 1.0
    enabled: bool = True
    layers: tuple[int, ...] | None = None
    sites: tuple[str, ...] | None = None
    positions: tuple[int, ...] | None = None


class LoadAdapter(MountOptions):
    path: str = Field(min_length=1)
    name: str | None = None
    mlx_scale: FiniteFloat | None = None


class AuditRequest(NativeRequest):
    names: list[str] | None = None


class CompareRequest(NativeRequest):
    adapter_old: str | None = None
    adapter_new: str
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=64, ge=1)
    seed: int = 0


class CollisionRequest(NativeRequest):
    texts: list[str] | str
    adapter_old: str | None = None
    adapter_new: str
    stack: bool = True
    top_k: int = Field(default=10, ge=1)
    mode: RepairMode | None = None
    protected_basis_V: MatrixInput | None = None
    protected_texts: list[str] | None = None
    basis_rank: int = Field(default=8, ge=1, le=64)
    collision_positions: list[int] | None = None
    sites: list[str] | None = None


class LeakageRequest(NativeRequest):
    adapter_name: str
    protected_basis_V: MatrixInput | None = None
    heldout_activations_X: MatrixInput | None = None
    protected_texts: list[str] | None = None
    heldout_texts: list[str] | None = None
    basis_rank: int = Field(default=8, ge=1, le=64)
    texts: list[str] = Field(default_factory=lambda: ["The answer is", "1 + 2 ="])

    @model_validator(mode="after")
    def check_inputs(self) -> Self:
        if (self.protected_basis_V is None or self.heldout_activations_X is None) and not self.protected_texts:
            raise AdapterError("Provide protected_basis_V and heldout_activations_X, or protected_texts")
        return self


def _compare(session: DrowseSession, req: CompareRequest) -> AdapterComparison:
    sampling = SamplingConfig(max_tokens=req.max_tokens, seed=req.seed)

    def generate(name: str | None) -> str:
        with session.adapters.use([name] if name else []):
            return session.generate(req.prompt, sampling=sampling, stateless=True, raw=True).first.text

    with session.verification_scope():
        return AdapterComparison(left=generate(req.adapter_old), right=generate(req.adapter_new))


def register_adapter_routes(app: FastAPI) -> None:
    session: DrowseSession = app.state.session
    router = APIRouter(prefix="/drowse/v1/adapters")

    @router.get("")
    async def inventory() -> AdapterList:
        return AdapterList(adapters=session.adapters.list())

    @router.post("/load")
    async def load(req: LoadAdapter) -> AdapterInfo:
        async with session_lock(app):
            return await run_in_thread(session.adapters.load, root=os.getenv("DROWSE_ADAPTER_ROOT"), **req.model_dump())

    @router.patch("/{name}")
    async def update(name: str, req: MountOptions) -> AdapterInfo:
        async with session_lock(app):
            return await run_in_thread(session.adapters.update, name, **req.model_dump(exclude_unset=True))

    @router.delete("/{name}")
    async def unload(name: str) -> AdapterInfo:
        async with session_lock(app):
            return await run_in_thread(session.adapters.unload, name)

    @router.post("/audit")
    async def audit(req: AuditRequest) -> WeightAudit:
        async with session_lock(app):
            names = req.names if req.names is not None else [item["name"] for item in session.adapters.list()]
            adapters = [session.adapters.get(name).adapter for name in names]
        return await run_in_thread(audit_adapters, adapters)

    @router.post("/compare")
    async def compare(req: CompareRequest) -> AdapterComparison:
        async with session_lock(app):
            return await run_in_thread(_compare, session, req)

    @router.post("/collide")
    async def collide(req: CollisionRequest) -> CollisionReport:
        async with session_lock(app):
            if req.mode is None:
                return await run_in_thread(
                    scan_token_collisions,
                    session,
                    req.texts,
                    adapter_old=req.adapter_old,
                    adapter_new=req.adapter_new,
                    top_k=req.top_k,
                    stack=req.stack,
                )
            options = req.model_dump(exclude={"protected_texts", "basis_rank"})
            if req.mode == "input_nullspace" and req.protected_basis_V is None and req.protected_texts:
                options["protected_basis_V"], _ = await run_in_thread(
                    capture_adapter_subspace, session, req.adapter_new, req.protected_texts, rank=req.basis_rank
                )
            return await run_in_thread(preview_collision_repair, session, **options)

    @router.post("/leakage")
    async def leakage(req: LeakageRequest) -> LeakageReport:
        async with session_lock(app):
            if req.protected_basis_V is not None and req.heldout_activations_X is not None:
                v, x = req.protected_basis_V, req.heldout_activations_X
            else:
                assert req.protected_texts  # LeakageRequest.check_inputs
                v, x = await run_in_thread(
                    capture_adapter_subspace,
                    session,
                    req.adapter_name,
                    req.protected_texts,
                    heldout_texts=req.heldout_texts or req.texts,
                    rank=req.basis_rank,
                )
            return await run_in_thread(
                measure_nullspace_leakage, session, req.adapter_name, protected_basis_V=v, heldout_activations_X=x,
                texts=req.texts,
            )

    app.include_router(router)
