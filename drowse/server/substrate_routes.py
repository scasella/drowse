"""Stateless domain projections and pass-major depth inspection."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import FastAPI
from pydantic import Field, FiniteFloat, StrictInt, field_validator
from typing_extensions import NotRequired, TypedDict

from drowse.server.runtime import NativeRequest, exclusive_or_busy, session_lock_or_busy, run_in_thread
from drowse.session.session import DrowseSession
from drowse.substrates import (
    DomainEntry,
    DomainReadoutDictionary,
    LoopedDepthGrid,
    PassRank,
    PathwayDictionary,
    SpectralModeDictionary,
    SubstrateError,
    VocabDictionary,
)


class BackendHealth(TypedDict):
    backend: str
    device: str
    active_ram_bytes: int | None
    peak_ram_bytes: int | None
    swap_delta_mb: float | None
    kv_policy: str
    rope_canary_ok: bool | None
    rope_guard: NotRequired[bool]


class SubstrateInfo(TypedDict):
    n_layers: int
    passes: int
    hidden_dim: int
    dictionaries: list[str]
    model_vocab: bool


_Row = Annotated[list[FiniteFloat], Field(max_length=4096)]
_PassStates = Annotated[list[_Row], Field(max_length=256)]


class DomainRequest(NativeRequest):
    kind: Literal["vocab", "pathway", "spectral"]
    h_transported: list[FiniteFloat] = Field(min_length=1, max_length=65536)
    matrix: list[_Row] | None = Field(default=None, max_length=1024)
    labels: list[str] | None = Field(default=None, max_length=1024)
    ontology_ids: list[str] | None = Field(default=None, max_length=1024)
    top_k: StrictInt = Field(default=10, ge=1, le=256)

    @field_validator("matrix")
    @classmethod
    def bound_matrix(cls, matrix: list[_Row] | None) -> list[_Row] | None:
        if matrix is not None and sum(map(len, matrix)) > 262_144:
            raise ValueError("Expected at most 262144 matrix values")
        return matrix


class DomainResult(TypedDict):
    entries: list[DomainEntry]


class GridRequest(NativeRequest):
    n_layers: StrictInt | None = Field(default=None, ge=1, le=1024)
    passes: StrictInt = Field(default=1, ge=1, le=128)
    states: list[_PassStates] | None = Field(default=None, max_length=64)

    @field_validator("states")
    @classmethod
    def bound_states(cls, states: list[_PassStates] | None) -> list[_PassStates] | None:
        if states is not None:
            if sum(map(len, states)) > 2048:
                raise ValueError("Expected at most 2048 rows across passes")
            if sum(len(row) for block in states for row in block) > 65_536:
                raise ValueError("Expected at most 65536 state values")
        return states


class GridResult(TypedDict):
    selectors: list[str]
    ranks: list[PassRank]


def register_substrate_routes(app: FastAPI) -> None:
    session: DrowseSession = app.state.session

    @app.get("/drowse/v1/session/health")
    def health() -> BackendHealth:
        with exclusive_or_busy(session):
            return BackendHealth(**session.backend.health())

    @app.get("/drowse/v1/substrates/info")
    def info() -> SubstrateInfo:
        model = session.model_info
        return SubstrateInfo(
            n_layers=model["num_layers"],
            hidden_dim=model["hidden_dim"],
            passes=getattr(getattr(session.model, "config", None), "num_loop_passes", 1),
            dictionaries=["vocab", "pathway", "spectral"],
            model_vocab=session.backend.backend_name == "torch",
        )

    @app.post("/drowse/v1/substrates/domain-readout")
    async def domain_readout(req: DomainRequest) -> DomainResult:
        def read() -> DomainResult:
            dictionary: DomainReadoutDictionary
            if req.kind == "vocab" and req.matrix is None:
                with exclusive_or_busy(session):
                    if session.backend.backend_name != "torch":
                        raise SubstrateError("Provide an explicit vocabulary matrix on this backend")
                    dictionary = VocabDictionary.from_model(session.model, session.chat_traits.token_text)
                    return DomainResult(entries=dictionary.readout(req.h_transported, req.top_k))
            if not req.matrix or not req.labels:
                raise SubstrateError("Provide a matrix and labels for this dictionary")
            if req.kind == "pathway":
                dictionary = PathwayDictionary(req.matrix, req.labels, req.ontology_ids or [])
            elif req.kind == "spectral":
                dictionary = SpectralModeDictionary(req.matrix, req.labels)
            else:
                dictionary = VocabDictionary(req.matrix, req.labels)
            return DomainResult(entries=dictionary.readout(req.h_transported, req.top_k))

        if req.kind == "vocab" and req.matrix is None:
            async with session_lock_or_busy(app):
                return await run_in_thread(read)
        return await run_in_thread(read)

    @app.post("/drowse/v1/substrates/looped-grid")
    def looped_grid(req: GridRequest) -> GridResult:
        grid = LoopedDepthGrid(req.n_layers or session.model_info["num_layers"], req.passes)
        if req.states is not None and len(req.states) != req.passes:
            raise SubstrateError("Expected one state matrix per pass")
        return GridResult(
            selectors=[str(grid.unflatten(i)) for i in range(grid.n_layers * grid.passes)],
            ranks=[] if req.states is None else grid.rank_growth(req.states),
        )
