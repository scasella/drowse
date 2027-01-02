"""Choose a small steering intervention on development cases, then test it once.

Every score compares the same two literal completions under the base model
and the intervention. A recipe has to lift the intended behavior *and*
preserve the controls. No held-out score participates in search or fallback.
"""
from __future__ import annotations

import math
import threading
import unicodedata
from dataclasses import replace
from importlib.resources import files
from statistics import fmean
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from typing_extensions import Self

from drowse.generation.scoring import ChoiceScores, choice_sequences
from drowse.model.scene import TurnGrammar
from drowse.steering.grammar import format_layer_clause, split_layer_clause
from drowse.steering.terms import Steering
from drowse.verify.comparison import Progress, StudyHost, StudyModel, check_cancelled, check_context, instructed
from drowse.verify.depth import Band, depth_bands
from drowse.verify.errors import VerifyError
from drowse.verify.nulls import Target, TargetHost, resolve_target

Split = Literal["tune", "holdout"]


class CalibrationHost(StudyHost, TargetHost, Protocol):
    @property
    def tokenizer(self) -> Any: ...
    @property
    def scene_grammar(self) -> TurnGrammar | None: ...
    def score_choices(
        self, messages: list[dict[str, str]], choices: list[str], *, steering: str | None = None,
    ) -> ChoiceScores: ...


class CalibrationCase(BaseModel):
    """The intended answer opening and one contrast, never a generated judge score."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    split: Split
    kind: Literal["target", "preserve"]
    prompt: str = Field(min_length=1, max_length=4096)
    preferred: str = Field(min_length=1, max_length=256)
    other: str = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def check(self) -> Self:
        if not all(value.strip() for value in (self.prompt, self.preferred, self.other)):
            raise ValueError("Give every example a prompt and two nonblank answer openings.")
        if self.preferred.strip() == self.other.strip():
            raise ValueError("The two answer openings must be different.")
        return self


class CalibrationSpec(BaseModel):
    """A preregistered grid, disjoint cases and thresholds in probability units."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    selector: str = Field(min_length=1, max_length=1024)
    cases: list[CalibrationCase] = Field(min_length=4, max_length=64)
    alphas: list[FiniteFloat] = Field(default_factory=lambda: [0.04, 0.08, 0.12, 0.2], min_length=1, max_length=16)
    scan_bands: bool = True
    min_gain: FiniteFloat = Field(default=0.05, gt=0, le=1)
    max_drop: FiniteFloat = Field(default=0.03, ge=0, le=1)
    instruction: str | None = Field(default=None, max_length=2048)
    min_advantage: FiniteFloat | None = Field(default=None, gt=0, le=1)

    @classmethod
    def example(cls) -> Self:
        """The same ten email-opening and control cases the dashboard starts with."""
        source = files("drowse") / "data" / "formal-openings.json"
        return cls.model_validate_json(source.read_bytes())

    @model_validator(mode="after")
    def check(self) -> Self:
        if not self.selector.strip():
            raise ValueError("Choose one push direction or manifold position.")
        if self.instruction is not None and not self.instruction.strip():
            raise ValueError("Supply a written instruction or omit it.")
        if self.min_advantage is not None and not self.instruction:
            raise ValueError("An advantage over prompting requires a written instruction.")
        if any(a == 0 for a in self.alphas) or len(set(self.alphas)) != len(self.alphas):
            raise ValueError("Use distinct nonzero strengths. The baseline already covers zero.")
        if any(not math.isclose(a, float(f"{a:g}"), rel_tol=1e-12) for a in self.alphas):
            raise ValueError("Use at most six significant digits per strength so the recipe reproduces it.")
        for split in ("tune", "holdout"):
            for kind in ("target", "preserve"):
                if not any(row.split == split and row.kind == kind for row in self.cases):
                    raise ValueError(f"Add at least one {kind} example to the {split} set.")
        seen: set[str] = set()
        for i, row in enumerate(self.cases):
            key = " ".join(unicodedata.normalize("NFKC", row.prompt).casefold().split())
            if key in seen:
                raise ValueError(f"Example {i + 1} repeats a prompt. Use distinct prompts across both sets.")
            seen.add(key)
        return self


class CalibrationScore(BaseModel):
    """P(preferred) among the two choices, and their unnormalized log odds in nats."""

    case_index: int
    base: FiniteFloat
    after: FiniteFloat
    base_log_odds: FiniteFloat
    log_odds: FiniteFloat
    preferred_tokens: int
    other_tokens: int


class CalibrationMetrics(BaseModel):
    gain: FiniteFloat
    advantage: FiniteFloat | None
    improved: int
    targets: int
    worst_drop: FiniteFloat
    controls: int
    baseline_misses: int
    regressions: int
    passed: bool
    scores: list[CalibrationScore]


class CalibrationCandidate(BaseModel):
    steering: str
    alpha: FiniteFloat
    band: Band
    layers: list[int]
    tune: CalibrationMetrics


class CalibrationReport(BaseModel):
    format_version: Literal[1] = 1
    model: StudyModel
    spec: CalibrationSpec
    candidates: list[CalibrationCandidate]
    selected: int | None
    holdout: CalibrationMetrics | None
    prompted_tune: CalibrationMetrics | None
    prompted_holdout: CalibrationMetrics | None
    outcome: Literal["no_match", "failed", "passed"]

    @model_validator(mode="after")
    def check_layout(self) -> Self:
        """Keep every score aligned with its case and the selected setting."""
        bands = {row.band for row in self.candidates}
        grid = {(alpha, band) for alpha in self.spec.alphas for band in bands}
        if ("selected" not in bands or len(grid) != len(self.candidates)
                or grid != {(row.alpha, row.band) for row in self.candidates}):
            raise ValueError("Expected one result for each strength and layer range.")
        if self.selected is not None and not 0 <= self.selected < len(self.candidates):
            raise ValueError("The selected calibration setting is missing.")
        if (self.selected is None) != (self.holdout is None):
            raise ValueError("Only a selected setting can have a held-out result.")
        outcome = "no_match" if self.holdout is None else "passed" if self.holdout.passed else "failed"
        if outcome != self.outcome:
            raise ValueError("The calibration outcome conflicts with the held-out result.")
        if (bool(self.spec.instruction) != bool(self.prompted_tune)
                or bool(self.spec.instruction and self.holdout) != bool(self.prompted_holdout)):
            raise ValueError("Instruction scores must cover each tested split.")
        tune = [i for i, case in enumerate(self.spec.cases) if case.split == "tune"]
        held = [i for i, case in enumerate(self.spec.cases) if case.split == "holdout"]
        for candidate in self.candidates:
            if not candidate.layers or any(layer < 0 or layer >= self.model.n_layers for layer in candidate.layers):
                raise ValueError("Each setting needs an in-range layer selection.")
            if [score.case_index for score in candidate.tune.scores] != tune:
                raise ValueError("Tuning scores do not match the tuning examples.")
        for metrics, indices in ((self.prompted_tune, tune), (self.holdout, held), (self.prompted_holdout, held)):
            if metrics and [score.case_index for score in metrics.scores] != indices:
                raise ValueError("Scores do not match the examples for their split.")
        return self


def _preflight(host: CalibrationHost, spec: CalibrationSpec) -> None:
    """Check token identity and context fit. No model call or holdout score."""
    seen: dict[tuple[int, ...], int] = {}
    for index, row in enumerate(spec.cases, 1):
        prompts = [row.prompt]
        if spec.instruction:
            prompts.append(instructed(row.prompt, spec.instruction))
        for prompt in prompts:
            seqs, cuts = choice_sequences(
                host.tokenizer, [{"role": "user", "content": prompt}], [row.preferred, row.other],
                assistant_prefix="", system_prompt=None, scene=host.scene_grammar,
            )
            key = tuple(seqs[0][:cuts[0]])
            if key in seen:
                raise VerifyError(f"Examples {seen[key]} and {index} have identical prompt tokens. "
                                  "Give each case and its instruction control distinct inputs.")
            seen[key] = index
            check_context(host, max(map(len, seqs)))
            left, right = (seq[cut:] for seq, cut in zip(seqs, cuts, strict=True))
            n = min(len(left), len(right))
            if not n or left[:n] == right[:n]:
                raise VerifyError(f"Example {index} needs distinct token sequences. "
                                  "One opening cannot be a prefix of the other.")


def _recipe(target: Target, alpha: float, layers: list[int]) -> str:
    """Let core format the exact recipe we score and hand back to the workbench."""
    if layers == sorted(target.writes):
        return str(target.steering(alpha))
    scope = tuple(layers)
    key = split_layer_clause(target.key)[0] + format_layer_clause(scope)
    if target.position is not None:
        return str(Steering({key: replace(target.position, along=alpha, layers=scope)}))
    return str(Steering({key: alpha}))


def _score(host: CalibrationHost, row: CalibrationCase, steering: str | None, instruction: str | None) -> ChoiceScores:
    prompt = instructed(row.prompt, instruction) if instruction else row.prompt
    scores = host.score_choices(
        [{"role": "user", "content": prompt}], [row.preferred, row.other], steering=steering,
    )
    if not all(math.isfinite(x) for c in scores.choices for x in (c.sum_logprob, c.prob_sum)):
        raise VerifyError("Nonfinite choice scores. Reduce the steering strength or check the model.")
    return scores


def _measure(
    host: CalibrationHost, spec: CalibrationSpec, base: dict[int, ChoiceScores], *,
    steering: str | None = None, instruction: str | None = None, cancel: threading.Event | None,
    prompted: CalibrationMetrics | None = None,
) -> CalibrationMetrics:
    scores: list[CalibrationScore] = []
    gains: list[float] = []
    worst_drop = 0.0
    regressions = 0
    baseline_misses = 0
    for i, before in base.items():
        check_cancelled(cancel)
        row = spec.cases[i]
        left, right = before.choices
        after, other = _score(host, row, steering, instruction).choices
        if left.token_ids != after.token_ids or right.token_ids != other.token_ids:
            raise VerifyError("The answer tokens changed across conditions. Choose different answer openings.")
        scores.append(CalibrationScore(
            case_index=i, base=left.prob_sum, after=after.prob_sum,
            base_log_odds=left.sum_logprob - right.sum_logprob, log_odds=after.sum_logprob - other.sum_logprob,
            preferred_tokens=left.n_tokens, other_tokens=right.n_tokens,
        ))
        delta = after.prob_sum - left.prob_sum
        if row.kind == "target":
            gains.append(delta)
        else:
            worst_drop = max(worst_drop, -delta)
            if left.sum_logprob <= right.sum_logprob:
                baseline_misses += 1
            elif after.sum_logprob <= other.sum_logprob:
                regressions += 1
    gain = fmean(gains)
    advantage = None if prompted is None else gain - prompted.gain
    beats_prompt = (steering is None or spec.min_advantage is None
                    or advantage is not None and advantage >= spec.min_advantage)
    return CalibrationMetrics(
        gain=gain, advantage=advantage, improved=sum(delta > 0 for delta in gains), targets=len(gains),
        worst_drop=worst_drop, regressions=regressions,
        controls=len(scores) - len(gains), baseline_misses=baseline_misses,
        passed=gain >= spec.min_gain and worst_drop <= spec.max_drop and not regressions and beats_prompt,
        scores=scores,
    )


def _select(candidates: list[CalibrationCandidate]) -> int | None:
    """Least absolute strength, then fewest layers, then highest target gain, then input order."""
    return min(
        (i for i, c in enumerate(candidates) if c.tune.passed), default=None,
        key=lambda i: (abs(candidates[i].alpha), len(candidates[i].layers), -candidates[i].tune.gain),
    )


def calibrate_steering(
    host: CalibrationHost, spec: CalibrationSpec, *,
    on_progress: Progress | None = None, cancel: threading.Event | None = None,
) -> CalibrationReport:
    """Search only the tune split. A failed holdout never promotes a runner-up."""
    def baseline(split: Split) -> dict[int, ChoiceScores]:
        result: dict[int, ChoiceScores] = {}
        for i, row in enumerate(spec.cases):
            if row.split == split:
                check_cancelled(cancel)
                result[i] = _score(host, row, None, None)
        return result

    with host.verification_scope():
        check_cancelled(cancel)
        if host.is_base_model:
            raise VerifyError("Calibration uses chat answer openings. Choose a chat model.")
        _preflight(host, spec)
        target = resolve_target(host, spec.selector)
        if host.steering(target.steering(1.0)).role is not None:
            raise VerifyError("Choose a selector without a role override to keep the chat header fixed.")
        if (target.position is not None and not host.manifolds[target.position.manifold].is_affine
                and any(not 0 < a <= 1 for a in spec.alphas)):
            raise VerifyError("Curved manifolds need strengths greater than 0 and at most 1.")
        bands: dict[Band, list[int]] = {"selected": sorted(target.writes)}
        if spec.scan_bands:
            parts = depth_bands(target.writes, len(host.layers))
            if len(parts) > 1:
                bands.update(parts)
        grid: list[tuple[float, Band, list[int], str]] = [
            (a, band, layers, _recipe(target, a, layers))
            for a in spec.alphas for band, layers in bands.items()
        ]
        if len({expr for _, _, _, expr in grid}) != len(grid):
            raise VerifyError("Two settings render as the same recipe. Space the strengths farther apart.")
        if on_progress:
            on_progress("Scoring the unsteered baseline")
        tune = baseline("tune")
        prompted = None
        if spec.instruction:
            if on_progress:
                on_progress("Testing the written instruction")
            prompted = _measure(host, spec, tune, instruction=spec.instruction, cancel=cancel)

        candidates: list[CalibrationCandidate] = []
        for i, (alpha, band, layers, steering) in enumerate(grid):
            check_cancelled(cancel)
            if on_progress:
                on_progress(f"Testing {i + 1}/{len(grid)} · {band} layers · α {alpha:g}")
            metrics = _measure(host, spec, tune, steering=steering, prompted=prompted, cancel=cancel)
            candidates.append(CalibrationCandidate(
                steering=steering, alpha=alpha, band=band, layers=layers, tune=metrics,
            ))
        selected = _select(candidates)
        holdout = prompted_holdout = None
        if selected is not None:
            if on_progress:
                on_progress("Testing the selected recipe on held-out prompts")
            test = baseline("holdout")
            if spec.instruction:
                prompted_holdout = _measure(host, spec, test, instruction=spec.instruction, cancel=cancel)
            holdout = _measure(
                host, spec, test, steering=candidates[selected].steering, prompted=prompted_holdout, cancel=cancel,
            )
        check_cancelled(cancel)
        return CalibrationReport(
            model=StudyModel.read(host), spec=spec, candidates=candidates, selected=selected, holdout=holdout,
            prompted_tune=prompted, prompted_holdout=prompted_holdout,
            outcome="no_match" if holdout is None else "passed" if holdout.passed else "failed",
        )
