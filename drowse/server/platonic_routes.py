"""Portable pack downloads and cross-model tests on the loaded session."""

from __future__ import annotations

import base64
import binascii
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self, cast

from fastapi import FastAPI
from pydantic import Field, model_validator
from typing_extensions import NotRequired, TypedDict

from drowse.errors import RequestError
from drowse.fit.platonic import export_anchored_pack, transfer_pack
from drowse.server.runtime import NativeRequest, run_in_thread, session_lock_or_busy
from drowse.units.transfer import (
    CircuitSignature,
    CircuitTransferReport,
    ContrastItem,
    extract_circuit_signature,
    match_and_transfer_circuit,
)


class AnchorExportRequest(NativeRequest):
    name: str
    anchor_prompts: list[str] | None = None


class AnchorExport(TypedDict):
    filename: str
    archive_base64: str


class TransferRequest(NativeRequest):
    name: str | None = None
    archive_base64: str | None = None
    n_nulls: int = Field(default=99, ge=1, le=9999)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    save: bool = False


class TransferredLayer(TypedDict):
    source_layer: int
    target_layer: int
    cross_covariance_singular_values: list[float]


class PlatonicTransferResponse(TypedDict):
    source_model_id: str
    target_model_id: str
    layers: list[TransferredLayer]
    reality_score: float
    pearson: float
    spearman: float
    sign_agreement: float
    p_value: float
    verdict: Literal["UNIVERSAL_CONCEPT", "PARTIAL_TRANSFER", "MODEL_SPECIFIC_QUIRK"]
    null_scores: list[float]
    direction_null_scores: list[float]
    direction_p_value: float | None
    excess_reality_score: float | None
    train_indices: list[int]
    held_out_indices: list[int]
    saved_variant: NotRequired[str]


class CircuitExportRequest(NativeRequest):
    units: list[str] = Field(min_length=1, max_length=128)
    probe_prompts: list[str | ContrastItem] = Field(min_length=1, max_length=128)


class CircuitTransferRequest(NativeRequest):
    signature: CircuitSignature
    contrast_items: list[ContrastItem] = Field(min_length=1, max_length=128)
    n_null_circuits: int = Field(default=49, ge=1, le=99)
    seed: int = 0
    depth_tolerance: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def check_scoring_budget(self) -> Self:
        if (1 + self.n_null_circuits) * len(self.contrast_items) > 2048:
            raise RequestError("At most 2048 circuit and contrast pairs can be scored per request")
        return self


def register_platonic_routes(app: FastAPI) -> None:
    session = app.state.session

    @app.post("/drowse/v1/platonic/export-anchors")
    async def export(req: AnchorExportRequest) -> AnchorExport:
        def run() -> AnchorExport:
            with TemporaryDirectory() as root:
                path = export_anchored_pack(session, req.name, root, prompts=req.anchor_prompts)
                return {"filename": path.name, "archive_base64": base64.b64encode(path.read_bytes()).decode()}

        async with session_lock_or_busy(app):
            return await run_in_thread(run)

    @app.post("/drowse/v1/platonic/transfer")
    async def transfer(req: TransferRequest) -> PlatonicTransferResponse:
        def run() -> PlatonicTransferResponse:
            if (req.name is None) == (req.archive_base64 is None):
                raise RequestError("Supply exactly one installed name or archive_base64")
            with TemporaryDirectory() as root:
                if req.archive_base64 is not None:
                    source = Path(root) / "upload.drowse"
                    try:
                        source.write_bytes(base64.b64decode(req.archive_base64, validate=True))
                    except (binascii.Error, ValueError) as exc:
                        raise RequestError("Invalid base64 archive") from exc
                else:
                    assert req.name is not None
                    source = req.name
                return cast(
                    PlatonicTransferResponse,
                    transfer_pack(
                        session,
                        source,
                        n_nulls=req.n_nulls,
                        seed=req.seed,
                        save=req.save,
                    ),
                )

        async with session_lock_or_busy(app):
            return await run_in_thread(run)

    @app.post("/drowse/v1/units/export-circuit")
    async def signature(req: CircuitExportRequest) -> CircuitSignature:
        async with session_lock_or_busy(app):
            return await run_in_thread(extract_circuit_signature, session, req.units, probe_prompts=req.probe_prompts)

    @app.post("/drowse/v1/units/transfer-circuit")
    async def circuit(req: CircuitTransferRequest) -> CircuitTransferReport:
        async with session_lock_or_busy(app):
            return await run_in_thread(
                match_and_transfer_circuit,
                session,
                req.signature,
                contrast_items=req.contrast_items,
                n_null_circuits=req.n_null_circuits,
                seed=req.seed,
                depth_tolerance=req.depth_tolerance,
            )
