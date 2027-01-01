"""Native compiler and historical probe services."""

from __future__ import annotations

import math
from typing import Annotated, Literal, cast

from fastapi import FastAPI
from pydantic import Field, FiniteFloat, StrictInt

from drowse.compile_out import compile_probe_out, sources
from drowse.reflex.backfill import BackfillReport, backfill_probe_on_path
from drowse.reflex.divergence import DivergenceReport, divergence
from drowse.server.response_models import CompileResponse
from drowse.server.runtime import NativeRequest, run_in_thread, session_lock


class CompileRequest(NativeRequest):
    selector: str = Field(min_length=1)
    texts: list[Annotated[str, Field(max_length=65_536)]] = Field(min_length=4, max_length=2048)
    labels: list[Literal[0, 1]] | None = Field(default=None, min_length=4, max_length=2048)
    domain: Literal["auto", "code", "trace", "prose"] = "auto"
    layer_band: Literal["all", "middle", "late"] = "all"
    layers: list[StrictInt] | None = Field(default=None, min_length=1, max_length=256)
    holdout_frac: FiniteFloat = Field(0.3, gt=0, lt=1)
    seed: int = 0
    max_weights: int = Field(12, ge=1, le=256)
    fidelity_threshold: FiniteFloat = Field(0.88, ge=0, le=1)


class BackfillRequest(NativeRequest):
    leaf_node_id: str | None = None
    max_nodes: int = Field(8, ge=1, le=128)


class DivergenceRequest(NativeRequest):
    node_id: str
    probe_name: str
    mu: FiniteFloat = 0
    sigma: FiniteFloat = Field(1, gt=0)
    conf_floor: FiniteFloat = Field(0.8, ge=0, le=1)
    doubt_ceiling: FiniteFloat = 0
    p_token: list[FiniteFloat | None] | None = None


def register_compiler_routes(app: FastAPI) -> None:
    session = app.state.session

    @app.post("/drowse/v1/compile/distill")
    async def distill(req: CompileRequest) -> CompileResponse:
        async with session_lock(app):
            report = await run_in_thread(compile_probe_out, session, **req.model_dump())
        return cast(CompileResponse, {**report.to_dict(), "sources": sources(report)})

    @app.post("/drowse/v1/probes/{name:path}/backfill")
    async def backfill(name: str, req: BackfillRequest) -> BackfillReport:
        async with session_lock(app):
            return await run_in_thread(
                backfill_probe_on_path,
                session,
                name,
                req.leaf_node_id or session.tree.active_node_id,
                max_nodes=req.max_nodes,
            )

    @app.post("/drowse/v1/reflex/divergence")
    def on_node(req: DivergenceRequest) -> DivergenceReport:
        tree = session.tree
        with tree.lock:
            rows = list(tree.get(req.node_id).tokens or [])
        probabilities = req.p_token
        if probabilities is None:
            probabilities = [math.exp(min(0, r["logprob"])) if r.get("logprob") is not None else None for r in rows]
        readings = [(r.get("measurements") or {}).get("scores", {}).get(req.probe_name) for r in rows]
        return divergence(
            probabilities,
            readings,
            mu=req.mu,
            sigma=req.sigma,
            conf_floor=req.conf_floor,
            doubt_ceiling=req.doubt_ceiling,
        )
