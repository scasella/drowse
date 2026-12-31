"""Serialized native verification jobs. No default steering or loom mutations."""

from typing import Any, Literal, cast

from fastapi import FastAPI
from pydantic import Field, FiniteFloat, field_validator

from drowse.base.alpha_grid import parse_alpha_list
from drowse.base.integrity import NAME_REGEX
from drowse.base.paths import drowse_home
from drowse.server.response_models import CrossedS4JSON, MultiFoilJSON, NullArenaJSON, StabilityEnvelopeJSON
from drowse.server.runtime import NativeRequest, run_in_thread, session_lock
from drowse.store.templates import resolve_template
from drowse.verify import EnvelopeThresholds, evaluate_stability_envelope, run_null_arena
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


class EnvelopeRequest(ExperimentRequest):
    selector: str
    prompts: list[str] = Field(min_length=1)
    alphas: str | list[FiniteFloat] = "0:1:0.1"
    max_tokens: int = Field(32, ge=1)
    thresholds: Limits = Field(default_factory=Limits)


class TemplateRequest(ExperimentRequest):
    template: str | None = None

    @field_validator("template")
    @classmethod
    def template_selector(cls, value: str | None) -> str | None:
        if value is not None:
            parts = value.split("/")
            if len(parts) > 2 or not all(NAME_REGEX.fullmatch(part) for part in parts):
                raise ValueError("expected a template NAME or NS/NAME")
        return value


class NullRequest(TemplateRequest):
    selector: str
    value: str | None = None
    prompts: list[str] | None = None
    positive: str | None = None
    negative: str | None = None
    probe: str | None = None
    n_nulls: int = Field(99, ge=1)
    alpha: FiniteFloat = 0.5
    seed: int = 0
    layers: list[int] | str | None = None


class CounterbalancedRequest(TemplateRequest):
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
        async with session_lock(app):
            scorer = await run_in_thread(
                make_scorer,
                req.template,
                req.prompts,
                value=req.value,
                positive=req.positive,
                negative=req.negative,
                probe=req.probe,
            )
            result = await run_in_thread(
                capture_null_arena if req.capture else run_null_arena,
                session,
                req.selector,
                scorer=scorer,
                n_nulls=req.n_nulls,
                alpha=req.alpha,
                seed=req.seed,
                layers=req.layers,
            )
        return cast(NullArenaJSON, await response(result, req.capture))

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
