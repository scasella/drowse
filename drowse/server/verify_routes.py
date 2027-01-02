"""Serialized native verification jobs. No default steering or loom mutations."""

import threading
from typing import Any, Literal, cast

from fastapi import FastAPI, Request
from pydantic import Field, FiniteFloat, field_validator

from drowse.base.alpha_grid import parse_alpha_list
from drowse.base.integrity import NAME_REGEX
from drowse.base.paths import drowse_home
from drowse.server.operations import ProgressCallback, run_operation
from drowse.server.response_models import (
    CrossedS4JSON, MultiFoilJSON, NullArenaJSON, RivalReportJSON, StabilityEnvelopeJSON,
)
from drowse.server.runtime import NativeRequest, run_in_thread, session_lock
from drowse.store.templates import resolve_template
from drowse.verify import (
    CalibrationReport, CalibrationSpec, CompareSpec, ComparisonReport, EnvelopeThresholds, Trial,
    calibrate_steering, compare_replies, evaluate_stability_envelope, family_of, load_trials, run_null_arena,
    run_rivals,
)
from drowse.verify.counterbalanced import evaluate_items, parse_items
from drowse.verify.nulls import make_scorer
from drowse.witness.audit import AuditStore
from drowse.witness.capture import capture_counterbalanced, capture_envelope, capture_null_arena


class Limits(NativeRequest):
    kl_ceiling: FiniteFloat = EnvelopeThresholds.kl_ceiling
    repetition_ceiling: FiniteFloat = EnvelopeThresholds.repetition_ceiling
    entropy_floor: FiniteFloat = EnvelopeThresholds.entropy_floor
    entropy_floor_ratio: FiniteFloat | None = EnvelopeThresholds.entropy_floor_ratio


class ExperimentRequest(NativeRequest):
    capture: bool = False


class CompareRequest(CompareSpec, NativeRequest):
    """The same experiment document the CLI accepts."""


class CalibrationRequest(CalibrationSpec, NativeRequest):
    """The same case, split and threshold validation as Python."""


class EnvelopeRequest(ExperimentRequest):
    selector: str
    prompts: list[str] = Field(min_length=1)
    alphas: str | list[FiniteFloat] = "0:1:0.1"
    max_tokens: int = Field(32, ge=1)
    thresholds: Limits = Field(default_factory=Limits)


class TemplateRequest(NativeRequest):
    template: str | None = None

    @field_validator("template")
    @classmethod
    def template_selector(cls, value: str | None) -> str | None:
        if value is not None:
            parts = value.split("/")
            if len(parts) > 2 or not all(NAME_REGEX.fullmatch(part) for part in parts):
                raise ValueError("expected a template NAME or NS/NAME")
        return value


class MetricRequest(TemplateRequest):
    """One target and the template, answer pair or probe that scores it."""

    selector: str
    value: str | None = None
    prompts: list[str] | None = None
    positive: str | None = None
    negative: str | None = None
    probe: str | None = None
    layers: list[int] | str | None = None

    def scorer(self) -> Any:
        return make_scorer(
            self.template, self.prompts,
            value=self.value, positive=self.positive, negative=self.negative, probe=self.probe,
        )


class NullRequest(MetricRequest, ExperimentRequest):
    n_nulls: int = Field(99, ge=1)
    alpha: FiniteFloat = 0.5
    seed: int = 0


class RivalsRequest(MetricRequest):
    alpha: FiniteFloat = 0.25
    against: list[str] | None = Field(None, min_length=1)


class CounterbalancedRequest(TemplateRequest, ExperimentRequest):
    protocol: Literal["crossed_s4", "multi_foil"] = "crossed_s4"
    items: list[dict[str, Any]] = Field(min_length=1)
    steering: str | None = None
    clause_bias_threshold: float = Field(0.25, ge=0, le=1)
    n_bootstrap: int = Field(1000, ge=1)
    seed: int = 0


def register_verify_routes(app: FastAPI) -> None:
    session = app.state.session
    if not hasattr(app.state, "witness"):
        app.state.witness = AuditStore(drowse_home() / "witness")

    async def response(result: Any, capture: bool) -> dict[str, Any]:
        if not capture:
            return result.to_dict()
        report, evidence = result
        key = await run_in_thread(app.state.witness.retain, evidence)
        return {**report.to_dict(), "result_id": key}

    @app.post("/drowse/v1/verify/compare", response_model=ComparisonReport)
    async def compare(request: Request, req: CompareRequest) -> Any:
        cancel = threading.Event()

        async def job(progress: ProgressCallback) -> dict[str, Any]:
            report = await run_in_thread(compare_replies, session, req, on_progress=progress, cancel=cancel)
            return report.model_dump(mode="json")

        return await run_operation(request, job, failure="Reply comparison failed", cancel_on_disconnect=cancel)

    @app.post("/drowse/v1/verify/calibrate", response_model=CalibrationReport)
    async def calibrate(request: Request, req: CalibrationRequest) -> Any:
        cancel = threading.Event()

        async def job(progress: ProgressCallback) -> dict[str, Any]:
            report = await run_in_thread(calibrate_steering, session, req, on_progress=progress, cancel=cancel)
            return report.model_dump(mode="json")

        return await run_operation(request, job, failure="Calibration failed", cancel_on_disconnect=cancel)

    @app.post("/drowse/v1/verify/envelope")
    async def envelope(req: EnvelopeRequest) -> StabilityEnvelopeJSON:
        grid = parse_alpha_list(req.alphas) if isinstance(req.alphas, str) else req.alphas
        async with session_lock(app):
            result = await run_in_thread(
                capture_envelope if req.capture else evaluate_stability_envelope,
                session,
                req.selector,
                req.prompts,
                grid,
                max_new_tokens=req.max_tokens,
                thresholds=EnvelopeThresholds(**req.thresholds.model_dump()),
            )
        return cast(StabilityEnvelopeJSON, await response(result, req.capture))

    @app.post("/drowse/v1/verify/null-test")
    async def null_test(req: NullRequest) -> NullArenaJSON:
        trials: list[Trial] = []
        async with session_lock(app):
            result = await run_in_thread(
                capture_null_arena if req.capture else run_null_arena,
                session,
                req.selector,
                scorer=await run_in_thread(req.scorer),
                n_nulls=req.n_nulls,
                alpha=req.alpha,
                seed=req.seed,
                layers=req.layers,
                on_trial=trials.append,
            )
            # Beside the report: a witness bundle must reproduce the report from its own receipts.
            family = family_of(trials[0], await run_in_thread(load_trials, session.model_id))
        return cast(NullArenaJSON, {**await response(result, req.capture), "family": family.to_dict()})

    @app.post("/drowse/v1/verify/rivals")
    async def rivals(req: RivalsRequest) -> RivalReportJSON:
        async with session_lock(app):
            report = await run_in_thread(
                run_rivals,
                session,
                req.selector,
                scorer=await run_in_thread(req.scorer),
                alpha=req.alpha,
                against=req.against,
                layers=req.layers,
            )
        return cast(RivalReportJSON, report.to_dict())

    @app.post("/drowse/v1/verify/counterbalanced")
    async def counterbalanced(req: CounterbalancedRequest) -> CrossedS4JSON | MultiFoilJSON:
        items = parse_items(req.protocol, req.items)
        async with session_lock(app):
            template = await run_in_thread(resolve_template, req.template) if req.template is not None else None
            result = await run_in_thread(
                capture_counterbalanced if req.capture else evaluate_items,
                session,
                items,
                steering=req.steering,
                template=template,
                clause_bias_threshold=req.clause_bias_threshold,
                n_bootstrap=req.n_bootstrap,
                seed=req.seed,
            )
        return cast(CrossedS4JSON | MultiFoilJSON, await response(result, req.capture))
