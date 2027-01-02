"""Matched random directions in a fitted write span or the neutral activation span."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, replace
from statistics import fmean
from typing import Any, Literal, Protocol
from uuid import uuid4

import numpy as np
import torch

from drowse.base.paths import tensor_filename_for_variant
from drowse.errors import ManifoldArityError, WhitenerError
from drowse.generation.results import RunSet
from drowse.generation.sampling import SamplingConfig
from drowse.generation.scoring import ChoiceScores
from drowse.geometry.manifold import Manifold
from drowse.geometry.profile import Profile
from drowse.geometry.whitener import LayerWhitener
from drowse.model.layers import LayerSelector, resolve_layer_selector
from drowse.steering.composer import SteeringScope, affine_manifold_push
from drowse.steering.grammar import ManifoldTerm, split_layer_clause
from drowse.steering.terms import Steering, term_entry
from drowse.steering.triggers import Trigger
from drowse.store.manifold_authoring import iter_manifold_folders
from drowse.store.templates import TemplateFolder, resolve_template
from drowse.verify.counterbalanced import ChoiceHost
from drowse.verify.errors import NullArenaError, VerifyError, nonblank
from drowse.verify.trials import Trial, metric_digest, now, record_trial


class TargetHost(Protocol):
    def verification_scope(self) -> AbstractContextManager[None]: ...

    def steering(self, value: str | Steering) -> SteeringScope: ...

    @property
    def whitener(self) -> LayerWhitener | None: ...

    @property
    def profiles(self) -> Mapping[str, dict[int, torch.Tensor]]: ...

    @property
    def manifolds(self) -> Mapping[str, Manifold]: ...

    @property
    def layers(self) -> Any: ...

    def generate(
        self,
        input: Any,
        *,
        steering: str | Steering | None = None,
        sampling: SamplingConfig | None = None,
        stateless: bool = False,
        thinking: bool | None = None,
        system_prompt: str | None = None,
    ) -> RunSet: ...


class ProfileRegistry(Protocol):
    def put_profile(self, name: str, tensors: Profile) -> None: ...
    def pop_profile(self, name: str) -> object: ...


class NullHost(TargetHost, ChoiceHost, Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def registry(self) -> ProfileRegistry: ...

    def score_template(self, template: TemplateFolder, *, steering: str | None = None) -> list[ChoiceScores]: ...


@dataclass(frozen=True)
class Target:
    writes: dict[int, torch.Tensor]
    bases: dict[int, torch.Tensor]
    metric: LayerWhitener
    key: str
    position: ManifoldTerm | None

    def steering(self, alpha: float) -> Steering:
        """Reuse the resolved selector, including its variant and layer clause."""
        if not alpha:
            return Steering({})
        if self.position is not None:
            return Steering({self.key: replace(self.position, along=alpha)})
        return Steering({self.key: alpha})


def resolve_target(host: TargetHost, selector: str, layers: LayerSelector = None) -> Target:
    """Use the composer's selector resolution, including bare poles and layer clauses.

    A curved position has no single write. Its directional control is the
    chord from the neutral foot, compared to nulls through the same linear path.
    """
    metric = host.whitener
    if metric is None:
        raise WhitenerError("verification requires a covering LayerWhitener")
    scope = host.steering(f"1 {selector}")
    if len(scope.entries) != 1:
        raise VerifyError("choose one vector or manifold position")
    key, entry = next(iter(scope.entries.items()))
    if (
        not isinstance(entry, (tuple, ManifoldTerm))
        or term_entry(entry) != (1.0, Trigger.BOTH)
        or isinstance(entry, ManifoldTerm)
        and entry.onto
    ):
        raise VerifyError("expected one unconditional push selector without coefficients")
    active = scope.term_layers()[key].layers
    selected = sorted(set(resolve_layer_selector(layers, active, n_layers=len(host.layers), allow_sample=False)))
    if not selected or not set(selected).issubset(active):
        raise VerifyError("choose a nonempty subset of the target layers")
    if not metric.covers_all(selected):
        raise WhitenerError("whitener does not cover every target layer")
    bases: dict[int, torch.Tensor] = {}
    if isinstance(entry, ManifoldTerm):
        m = host.manifolds[entry.manifold]
        if m.is_affine:
            basis, coords = affine_manifold_push(m, entry.position)
            source = {i: coords[i] @ basis[i] for i in selected}
        else:
            pos = m.resolve_position(entry.position)
            if len(pos) != m.domain.intrinsic_dim:
                raise ManifoldArityError(
                    f"manifold {m.name!r} has intrinsic dimension {m.domain.intrinsic_dim}; "
                    f"position has {len(pos)} coordinate(s)"
                )
            source = {
                i: m.manifold_point(i, pos) - m.manifold_point(i, m.origin.get(i, torch.zeros_like(m.node_coords[0])))
                for i in selected
            }
        bases = {i: m.layers[i].basis.detach().cpu().float() for i in selected}
    else:
        source = host.profiles[split_layer_clause(key)[0]]
    writes = {i: source[i].detach().cpu().float().reshape(-1) for i in selected}
    return Target(writes, bases, metric, key, entry if isinstance(entry, ManifoldTerm) else None)


def name_target(key: str, model_id: str) -> tuple[str, str]:
    """The ``ns/name`` concept behind a resolved key, and one spelling of its direction.

    A key may be bare or qualified and may leave out a one- or two-pole
    concept's default position. All of those are one target. The layer clause
    is dropped, since a trial lists its layers. A direction that lives only in
    the session keeps its own name.
    """
    selector = split_layer_clause(key)[0]
    head, _, position = selector.partition("%")
    path, _, variant = head.partition(":")
    ns, _, name = path.rpartition("/")
    filename = tensor_filename_for_variant(model_id, variant or None)
    found = [
        (home, folder) for home, folder in iter_manifold_folders(ns or None)
        if folder.name == name and filename is not None and (folder.folder / filename).is_file()
    ]
    if len(found) != 1:
        return path, selector
    concept, labels = f"{found[0][0]}/{name}", found[0][1].node_labels
    if len(labels) == 1:
        position = ""
    elif len(labels) == 2:
        position = position or labels[0]
    return concept, concept + (f":{variant}" if variant else "") + (f"%{position}" if position else "")


def _neutral_frame(metric: LayerWhitener, layer: int) -> torch.Tensor:
    """Whiten the small row Gram. Discard the centering null mode and dependencies."""
    z, _, _ = metric.woodbury_factors(layer, device=torch.device("cpu"), dtype=torch.float32)
    eig, axes = torch.linalg.eigh(metric.subspace_gram(layer, z).double())
    keep = eig > eig.max() * 1e-6
    if not keep.any():
        raise NullArenaError(f"no neutral span at layer {layer}")
    return (axes[:, keep].T @ z.double()) / eig[keep].sqrt()[:, None]


def matched_nulls(
    metric: LayerWhitener,
    layer: int,
    target: torch.Tensor,
    basis: torch.Tensor | None,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw a batch of CPU fp32 writes, verifying norms *after* rounding."""
    norm = metric.mahalanobis_norm(layer, target)
    if not math.isfinite(norm) or norm <= 0:
        raise NullArenaError(f"target needs a nonzero finite write at layer {layer}")
    # With at least two fitted axes the null tests a uniform direction in the
    # whole write span. Enforcing orthogonality would remove one of those axes.
    # A 1D span offers only a sign flip, so draw in the neutral span instead,
    # orthogonal to the target in the Mahalanobis inner product.
    frame = _neutral_frame(metric, layer) if basis is None or len(basis) < 2 else basis.double()
    coeff = torch.randn((count, len(frame)), generator=generator, dtype=torch.float64)
    if basis is None or len(basis) < 2:
        # Remove only the target's projection IN this span. Subtracting the
        # ambient target from a sampled write would leak outside the data span.
        axis = frame @ metric.apply_inv(layer, target).double()
        if axis.norm() > 1e-7 * norm:
            if len(frame) == 1:
                raise NullArenaError(f"no orthogonal neutral direction at layer {layer}")
            axis = axis / axis.norm()
            coeff -= (coeff @ axis)[:, None] * axis
    rows = (coeff @ frame).float()
    rows *= (norm / metric.mahalanobis_norms(layer, rows))[:, None]
    relative = (metric.mahalanobis_norms(layer, rows) / norm - 1).abs()
    if not (relative < 1e-4).all():
        raise NullArenaError(f"could not match Mahalanobis norms at layer {layer}")
    return rows


@dataclass(frozen=True)
class TemplateChoiceScorer:
    """Return mean restricted-choice probability in [0, 1] for the given value (default first)."""

    template: TemplateFolder
    value: str | None = None

    def __call__(self, host: NullHost, steering: str | None) -> float:
        if not self.template.contexts or not self.template.values:
            raise NullArenaError("Template scoring requires contexts and values")
        if self.value is not None and self.value not in self.template.values:
            raise VerifyError("target value is absent from template")
        index = self.template.values.index(self.value) if self.value is not None else 0
        return fmean(s.choices[index].prob_sum for s in host.score_template(self.template, steering=steering))


@dataclass(frozen=True)
class PromptMarginScorer:
    """Return the mean restricted probability difference (positive minus negative,
    in [-1, 1]) or the mean axis-0 coordinate in the attached probe's own units.
    """

    prompts: Sequence[str]
    positive: str | None = None
    negative: str | None = None
    probe: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.prompts, (list, tuple))
            or not self.prompts
            or any(not nonblank(p) for p in self.prompts)
        ):
            raise VerifyError("supply nonblank prompts")
        if self.probe is not None:
            if not nonblank(self.probe) or self.positive is not None or self.negative is not None:
                raise VerifyError("choose either a probe or a pair of completions")
        elif self.positive == self.negative or not all(map(nonblank, (self.positive, self.negative))):
            raise VerifyError("supply distinct positive and negative completions")

    def __call__(self, host: NullHost, steering: str | None) -> float:
        scores = []
        for prompt in self.prompts:
            if self.probe is not None:
                result = host.generate(
                    prompt,
                    steering=steering or Steering({}),
                    stateless=True,
                    thinking=False,
                    sampling=SamplingConfig(max_tokens=1, seed=0),
                ).first
                reading = result.probe_readings.get(self.probe)
                if reading is None or not reading.coords:
                    raise NullArenaError(f"no reading from probe {self.probe!r}")
                scores.append(reading.coords[0])
            else:
                assert self.positive is not None and self.negative is not None
                pos, neg = host.score_choices(
                    [{"role": "user", "content": prompt}], [self.positive, self.negative], steering=steering
                ).choices
                scores.append(pos.prob_sum - neg.prob_sum)
        return fmean(scores)


def make_scorer(
    template: str | None,
    prompts: Sequence[str] | None,
    *,
    value: str | None = None,
    positive: str | None = None,
    negative: str | None = None,
    probe: str | None = None,
) -> TemplateChoiceScorer | PromptMarginScorer:
    """Build a scorer returning a template probability, a two-choice probability
    margin or a probe coordinate, averaged over contexts or prompts.
    """
    if template is not None and prompts is None and all(x is None for x in (positive, negative, probe)):
        return TemplateChoiceScorer(resolve_template(template), value)
    if template is None and prompts is not None and value is None:
        return PromptMarginScorer(prompts, positive, negative, probe)
    raise VerifyError("choose a template or prompts with a completion pair or probe")


Verdict = Literal["VERIFIED_CAUSAL", "BORDERLINE", "INDISTINGUISHABLE_FROM_NULL"]


@dataclass(frozen=True)
class NullArenaResult:
    selector: str
    alpha: float
    seed: int
    target_delta: float
    null_deltas: list[float]
    null_mean: float
    null_p95: float
    null_max: float
    p_value: float
    percentile: float
    verdict: Verdict

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_null_arena(
    host: NullHost,
    selector: str,
    *,
    scorer: Callable[[NullHost, str | None], float],
    n_nulls: int = 99,
    seed: int = 0,
    alpha: float = 0.5,
    layers: LayerSelector = None,
    record: bool = True,
    on_trial: Callable[[Trial], None] | None = None,
) -> NullArenaResult:
    """Compare signed lifts over one shared unsteered score.

    Ties count against the target. The one-sided p-value is
    ``(1 + count(d >= observed)) / (1 + n_nulls)``. For ``observed > 0``,
    p <= 0.01 gives ``VERIFIED_CAUSAL`` and 0.01 < p <= 0.05 gives
    ``BORDERLINE``. All other outcomes are ``INDISTINGUISHABLE_FROM_NULL``.

    The verdict looks at this test alone. Unless ``record`` is off, the test
    also joins the model's :mod:`~drowse.verify.trials` log and ``on_trial``
    receives the entry, which ``family_of`` corrects for the others.
    """
    if (
        type(n_nulls) is not int
        or n_nulls < 1
        or type(alpha) not in (int, float)
        or not math.isfinite(alpha)
        or type(seed) is not int
        or not -(2**63) <= seed < 2**64
    ):
        raise VerifyError("expected positive n_nulls, a finite alpha and a 64-bit seed")
    rng = torch.Generator().manual_seed(seed)
    with host.verification_scope():
        target = resolve_target(host, selector, layers)
        draws = {
            i: matched_nulls(target.metric, i, w, target.bases.get(i), n_nulls, rng) for i, w in target.writes.items()
        }
        baseline = scorer(host, None)
        name = f"verify_{uuid4().hex}"

        def delta(writes: dict[int, torch.Tensor]) -> float:
            host.registry.put_profile(name, Profile(writes))
            try:
                value = scorer(host, f"{alpha} {name}") - baseline
                if not math.isfinite(value):
                    raise NullArenaError("scorer returned a nonfinite change")
                return value
            finally:
                host.registry.pop_profile(name)

        observed = delta(target.writes)
        nulls = [delta({i: rows[k] for i, rows in draws.items()}) for k in range(n_nulls)]
    tail = sum(d >= observed for d in nulls)
    p = (1 + tail) / (1 + n_nulls)
    verdict: Verdict = "INDISTINGUISHABLE_FROM_NULL"
    if observed > 0 and p <= 0.05:
        verdict = "VERIFIED_CAUSAL" if p <= 0.01 else "BORDERLINE"
    if record:
        trial = Trial(
            now(), name_target(target.key, host.model_id)[1], metric_digest(scorer), float(alpha), seed, sorted(target.writes),
            n_nulls, observed, p,
        )
        try:
            record_trial(host.model_id, trial)
        except OSError as exc:
            warnings.warn(f"this null test was not recorded, so later corrections will miss it: {exc}", stacklevel=2)
        if on_trial is not None:
            on_trial(trial)
    return NullArenaResult(
        selector,
        alpha,
        seed,
        observed,
        nulls,
        fmean(nulls),
        float(np.quantile(nulls, 0.95)),
        max(nulls),
        p,
        100 * (n_nulls - tail) / n_nulls,
        verdict,
    )
