"""Does this concept move the metric, or would any concept do?

A matched random write is an easy opponent: most random directions do little.
Here the opponents are the other concepts fitted for the same model, at the
same per-layer dose. Each is scored as fitted and again after
:func:`~drowse.verify.isolate.isolate_writes` removes what the rest explain.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any, Literal
from uuid import uuid4

import torch

from drowse.base.paths import tensor_filename
from drowse.errors import DrowseError
from drowse.generation.scoring import ChoiceScore
from drowse.geometry.profile import Profile
from drowse.geometry.whitener import LayerWhitener
from drowse.model.layers import LayerSelector
from drowse.verify.errors import IsolationError, VerifyError
from drowse.verify.isolate import Isolation, isolate_writes
from drowse.verify.nulls import (
    NullHost, PromptMarginScorer, Target, TargetHost, TemplateChoiceScorer, name_target, resolve_target,
)

Scorer = Callable[[NullHost, str | None], float]
Writes = dict[int, torch.Tensor]

#: A rival counts as matching the target from this fraction of its lift.
MATCH_RATIO = 0.5
_SAME_DIRECTION = 0.999

RivalVerdict = Literal["SPECIFIC", "ENTANGLED", "NONSPECIFIC", "NO_LIFT"]


def log_odds(choices: Sequence[ChoiceScore], index: int) -> float:
    """Log odds of one choice against the rest, from joint log probabilities."""
    rest = [c.sum_logprob for i, c in enumerate(choices) if i != index]
    top = max(rest)
    return choices[index].sum_logprob - top - math.log(sum(math.exp(x - top) for x in rest))


@dataclass(frozen=True)
class LogOddsScorer:
    """A choice scorer's mean log odds.

    Restricted probability has a ceiling, where strong rivals tie with the
    target and the ranking disappears. Log odds keep them apart.
    """

    base: TemplateChoiceScorer | PromptMarginScorer

    def __call__(self, host: NullHost, steering: str | None) -> float:
        base = self.base
        if isinstance(base, TemplateChoiceScorer):
            values = base.template.values
            if not base.template.contexts or len(values) < 2:
                raise VerifyError("log odds need a template with contexts and two or more values")
            if base.value is not None and base.value not in values:
                raise VerifyError("target value is absent from template")
            index = values.index(base.value) if base.value is not None else 0
            return fmean(log_odds(s.choices, index) for s in host.score_template(base.template, steering=steering))
        if base.positive is None or base.negative is None:
            raise VerifyError("a probe has no log odds")
        pair = [base.positive, base.negative]
        return fmean(
            log_odds(host.score_choices([{"role": "user", "content": p}], pair, steering=steering).choices, 0)
            for p in base.prompts
        )


@dataclass(frozen=True)
class Rival:
    """One other concept at the target's dose.

    ``pole`` is the sign that raised the score more, and ``lift`` its lift.
    ``isolated_lift`` is the better pole's lift after isolation, or ``None``
    when the other concepts explain this one fully.
    """

    selector: str
    cosine: float
    pole: int
    lift: float
    isolated_lift: float | None


@dataclass(frozen=True)
class RivalReport:
    selector: str
    alpha: float
    metric: str
    baseline: float
    lift: float
    isolated_lift: float | None
    unique: float | None
    rivals: list[Rival]
    skipped: dict[str, str]
    verdict: RivalVerdict

    @property
    def matching(self) -> list[Rival]:
        """Rivals that reach :data:`MATCH_RATIO` of the target's lift, if it has one."""
        return [r for r in self.rivals if r.lift >= MATCH_RATIO * self.lift > 0]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "matching": len(self.matching)}


def fitted_concepts(model_id: str) -> list[str]:
    """Installed one- and two-pole concepts with a raw fit for ``model_id``.

    Baked directions are left out: they are derived from concepts already here.
    """
    from drowse.store.manifold_authoring import iter_manifold_folders

    filename = tensor_filename(model_id)
    return [
        f"{ns}/{mf.name}"
        for ns, mf in iter_manifold_folders()
        if mf.fit_mode != "baked" and len(mf.node_labels) <= 2 and (mf.folder / filename).is_file()
    ]


def _cosine(metric: LayerWhitener, a: Writes, b: Writes) -> float:
    return fmean(metric.mahalanobis_cosine(i, w, b[i]) for i, w in a.items())


def _opponents(
    host: TargetHost, target: Target, model_id: str, against: Sequence[str] | None, *, every_layer: bool,
) -> tuple[dict[str, Writes], dict[str, str]]:
    """Resolve the other concepts. Only a default roster may skip one."""
    found: dict[str, Writes] = {}
    skipped: dict[str, str] = {}
    own, _ = name_target(target.key, model_id)
    names = [n for n in fitted_concepts(model_id) if n != own] if against is None else against
    for name in dict.fromkeys(names):
        try:
            writes = resolve_target(host, name).writes
        except DrowseError as exc:
            if against is not None:
                raise
            skipped[name] = exc.user_message()[1]
            continue
        shared = target.writes.keys() & writes.keys()
        missing = len(target.writes) - len(shared)
        if not shared or (every_layer and missing):
            skipped[name] = f"not fitted at {missing} of the {len(target.writes)} target layers"
        elif abs(_cosine(target.metric, {i: target.writes[i] for i in shared}, writes)) > _SAME_DIRECTION:
            skipped[name] = "same direction as the target"
        else:
            found[name] = {i: writes[i] for i in target.writes if i in shared}
    if not found:
        why = "; ".join(f"{name}: {reason}" for name, reason in skipped.items())
        raise VerifyError("no other fitted concept to compare with" + (f" ({why})" if why else ""))
    return found, skipped


def isolate_target(
    host: TargetHost, selector: str, model_id: str, against: Sequence[str] | None = None,
) -> tuple[Isolation, list[str]]:
    """Isolate one selector from ``against`` (default: every other fitted concept)."""
    target = resolve_target(host, selector)
    others, _ = _opponents(host, target, model_id, against, every_layer=False)
    return isolate_writes(target.metric, target.writes, list(others.values())), list(others)


def judge(lift: float, isolated: float | None, rivals: Sequence[Rival]) -> RivalVerdict:
    """Name the pattern. These are effect-size ratios, not significance tests."""
    if lift <= 0:
        return "NO_LIFT"
    if all(r.lift < MATCH_RATIO * lift for r in rivals):
        return "SPECIFIC"
    if isolated is not None and isolated > 0 and all(
        (r.isolated_lift or 0.0) < MATCH_RATIO * isolated for r in rivals
    ):
        return "ENTANGLED"
    return "NONSPECIFIC"


def run_rivals(
    host: NullHost,
    selector: str,
    *,
    scorer: Scorer,
    alpha: float = 0.25,
    against: Sequence[str] | None = None,
    layers: LayerSelector = None,
) -> RivalReport:
    """Score the target and every rival at one matched per-layer dose.

    The built-in choice scorers are read as log odds. ``SPECIFIC`` means no
    rival reaches half the target's lift. ``ENTANGLED`` means one does, but
    the target's isolated part still beats every isolated rival two to one.
    ``NONSPECIFIC`` means the score cannot tell this concept from others.
    """
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha == 0:
        raise VerifyError("alpha must be finite and nonzero")
    metric_name = "score"
    if isinstance(scorer, TemplateChoiceScorer) or isinstance(scorer, PromptMarginScorer) and scorer.probe is None:
        scorer, metric_name = LogOddsScorer(scorer), "log odds"
    with host.verification_scope():
        target = resolve_target(host, selector, layers)
        metric, dose = target.metric, {
            i: target.metric.mahalanobis_norm(i, w) for i, w in target.writes.items()
        }
        others, skipped = _opponents(host, target, host.model_id, against, every_layer=True)
        baseline = scorer(host, None)
        name = f"verify_{uuid4().hex}"

        def lift(writes: Writes, sign: int = 1) -> float:
            matched = {i: w * (dose[i] / metric.mahalanobis_norm(i, w)) for i, w in writes.items()}
            host.registry.put_profile(name, Profile(matched))
            try:
                value = scorer(host, f"{sign * alpha} {name}") - baseline
            finally:
                host.registry.pop_profile(name)
            if not math.isfinite(value):
                raise VerifyError("scorer returned a nonfinite change")
            return value

        def isolated(writes: Writes, rest: list[Writes]) -> Isolation | None:
            try:
                return isolate_writes(metric, writes, rest)
            except IsolationError:
                return None

        own = isolated(target.writes, list(others.values()))
        target_lift = lift(target.writes)
        own_lift = lift(own.writes) if own is not None else None
        rivals = []
        for key, writes in others.items():
            fitted = {sign: lift(writes, sign) for sign in (1, -1)}
            pole = max(fitted, key=lambda sign: fitted[sign])
            part = isolated(writes, [target.writes, *(w for k, w in others.items() if k != key)])
            rivals.append(Rival(
                key, _cosine(metric, target.writes, writes), pole, fitted[pole],
                max(lift(part.writes, 1), lift(part.writes, -1)) if part is not None else None,
            ))
    rivals.sort(key=lambda r: -r.lift)
    return RivalReport(
        selector, alpha, metric_name, baseline, target_lift, own_lift,
        own.mean_unique if own is not None else None, rivals, skipped, judge(target_lift, own_lift, rivals),
    )
