"""Empirical coherence limits, measured on each intervention's own response prefixes."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Any, Literal, Protocol

import torch

from drowse.fit.naturalness import trajectory_naturalness
from drowse.generation.render import PromptRenderer
from drowse.generation.sampling import INHERIT_SYSTEM_PROMPT, SamplingConfig
from drowse.geometry.domains import ManifoldDomain
from drowse.geometry.subspace import LayerSubspace
from drowse.model.chat import logits_keep_kwarg
from drowse.steering.terms import Steering
from drowse.verify.errors import InvalidEnvelopeError, nonblank
from drowse.verify.nulls import TargetHost, resolve_target

Zone = Literal["safe", "caution", "collapse"]
BehaviorManifold = tuple[LayerSubspace, ManifoldDomain, torch.Tensor]


class EnvelopeHost(TargetHost, Protocol):
    @property
    def model(self) -> torch.nn.Module: ...

    @property
    def renderer(self) -> PromptRenderer: ...


@dataclass(frozen=True)
class EnvelopeThresholds:
    """Hard limits in nats and token fractions. Caution begins halfway to a ceiling.

    With a finite nonnegative baseline, the effective entropy floor is
    ``min(entropy_floor, baseline_entropy * entropy_floor_ratio)``. This keeps
    a confident, low-entropy baseline from triggering collapse at alpha = 0.
    Set the ratio to ``None`` to use the absolute floor alone.
    """

    kl_ceiling: float = 2.0
    repetition_ceiling: float = 0.5
    entropy_floor: float = 0.5
    entropy_floor_ratio: float | None = 0.4

    def __post_init__(self) -> None:
        limits = (self.kl_ceiling, self.repetition_ceiling, self.entropy_floor)
        if (
            any(type(v) not in (int, float) or not math.isfinite(v) for v in limits)
            or self.kl_ceiling <= 0
            or not 0 < self.repetition_ceiling <= 1
            or self.entropy_floor <= 0
        ):
            raise InvalidEnvelopeError("expected positive KL and entropy thresholds and repetition in (0, 1]")

        ratio = self.entropy_floor_ratio
        if ratio is not None and (type(ratio) not in (int, float) or not 0 < ratio < 0.5):
            raise InvalidEnvelopeError("entropy_floor_ratio must be null or strictly between 0 and 0.5")

    def zone(self, kl: float, repeat: float, entropy: float, *, baseline_entropy: float | None = None) -> Zone:
        floor = self.entropy_floor
        if (baseline_entropy is not None and 0 <= baseline_entropy < math.inf
                and self.entropy_floor_ratio is not None):
            floor = min(floor, baseline_entropy * self.entropy_floor_ratio)
        if (
            not all(map(math.isfinite, (kl, repeat, entropy)))
            or entropy < 0
            or kl >= self.kl_ceiling
            or repeat >= self.repetition_ceiling
            or (floor > 0 and entropy <= floor)
        ):
            return "collapse"
        if kl * 2 >= self.kl_ceiling or repeat * 2 >= self.repetition_ceiling or (floor > 0 and entropy <= 2 * floor):
            return "caution"
        return "safe"


@dataclass(frozen=True)
class EnvelopePoint:
    """Token-weighted measurements at one steering coefficient.

    ``mean_kl`` (steered relative to baseline) and ``mean_entropy`` are in nats.
    ``repetition_rate`` is the fraction of tokens in repeated trigrams.
    ``perplexity`` is exp(mean negative log likelihood). ``target_shift`` is
    the mean change in the target's Mahalanobis dual coordinate across layers.
    ``naturalness_dist`` averages the Bhattacharyya distance derived from each
    step's Hellinger distance to the behavior manifold. Optional measurements
    are ``None`` when unavailable or nonfinite.
    """

    alpha: float
    mean_kl: float | None
    repetition_rate: float
    mean_entropy: float | None
    perplexity: float | None
    target_shift: float | None
    naturalness_dist: float | None
    zone: Zone


@dataclass(frozen=True)
class StabilityEnvelope:
    selector: str
    points: list[EnvelopePoint]
    safe_max_alpha: float | None
    caution_max_alpha: float | None
    collapse_alpha: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def repeated_tokens(ids: list[int]) -> int:
    """Count every token belonging to a repeated trigram, once even on overlap."""
    grams = list(zip(ids, ids[1:], ids[2:]))
    counts = Counter(grams)
    return len({i + j for i, gram in enumerate(grams) if counts[gram] > 1 for j in range(3)})


@torch.inference_mode()
def _forward(
    host: EnvelopeHost,
    ids: torch.Tensor,
    n: int,
    reads: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Only the n predictors, starting at the last prompt token. Hooks run after injection."""
    projections: list[torch.Tensor] = []

    def capture(module: Any, args: Any, output: Any, *, read: torch.Tensor) -> None:
        h = output if isinstance(output, torch.Tensor) else output[0]
        projections.append(h[0, -n:].float() @ read.to(h.device))

    with ExitStack() as stack:
        for i, read in reads.items():
            handle = host.layers[i].register_forward_hook(partial(capture, read=read))
            stack.callback(handle.remove)
        model = getattr(host.model, "_orig_mod", host.model)
        keep = logits_keep_kwarg(model)
        kwargs = {keep: n} if keep else {}
        logits = model(input_ids=ids, use_cache=False, **kwargs).logits[0, -n:].float().cpu()
    # Sharded layers can produce projections on different devices.
    return logits, torch.stack([p.to(ids.device) for p in projections]).mean(0).cpu() if projections else None


def _trace(
    host: EnvelopeHost,
    prompt: str,
    steering: Steering,
    sampling: SamplingConfig,
    reads: dict[int, torch.Tensor],
) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor | None]:
    system = host.renderer.resolve_system_prompt(INHERIT_SYSTEM_PROMPT)
    result = host.generate(
        prompt, stateless=True, thinking=False, steering=steering, sampling=sampling, system_prompt=system
    ).first
    tokens = result.tokens
    if not tokens or result.finish_reason == "cancelled":
        raise InvalidEnvelopeError("scan requires a completed response with at least one token")
    with host.steering(steering):
        prefix = host.renderer.prepare_input(
            prompt,
            stateless=True,
            thinking=False,
            system_prompt=system,
            user_role=sampling.user_role,
            assistant_role=sampling.assistant_role,
        )
        if prefix.shape[1] != result.prompt_tokens:
            raise InvalidEnvelopeError("generation and replay prompt lengths disagree")
        ids = torch.cat((prefix, prefix.new_tensor([tokens[:-1]])), dim=1)
        logits, score = _forward(host, ids, len(tokens), reads)
    # Replay exactly the same IDs, including role labels and byte fragments.
    if steering.alphas:
        reference, base_score = _forward(host, ids, len(tokens), reads)
    else:
        reference, base_score = logits, score
    shift = score - base_score if score is not None and base_score is not None else None
    return tokens, logits, reference, shift


def _point(
    host: EnvelopeHost,
    steering: Steering,
    prompts: Sequence[str],
    alpha: float,
    sampling: SamplingConfig,
    thresholds: EnvelopeThresholds,
    reads: dict[int, torch.Tensor],
    behavior: BehaviorManifold | None,
    on_trial: Callable[[float, dict[str, float | None]], None] | None,
    baseline_entropy: float | None = None,
) -> EnvelopePoint:
    """Aggregate per-prompt totals over generated tokens.

    ``on_trial(alpha, totals)`` receives ``None`` for missing or nonfinite
    scores. Only a nonfinite score adds ``"nonfinite": True``, so replay can
    distinguish collapse from an optional read that was never requested.
    """
    n = repeated = 0
    kl = entropy = nll = shift = distance = 0.0
    for prompt in prompts:
        ids, logits, base, change = _trace(host, prompt, steering, sampling, reads)
        n += len(ids)
        repeated += repeated_tokens(ids)
        logp = logits.log_softmax(-1)
        p = logp.exp()
        scores = {
            "kl": float((p * (logp - base.log_softmax(-1))).sum()),
            "entropy": -float((p * logp).sum()),
            "nll": -float(logp[torch.arange(len(ids)), ids].sum()),
        }
        kl += scores["kl"]
        entropy += scores["entropy"]
        nll += scores["nll"]
        if reads and change is not None:
            scores["target_shift"] = float(change.sum())
            shift += scores["target_shift"]
        if behavior is not None:
            if behavior[0].mean.numel() != p.shape[1]:
                raise InvalidEnvelopeError("behavior manifold vocabulary does not match model logits")
            scores["naturalness_dist"] = (
                float(trajectory_naturalness(p, *behavior).sum()) if torch.isfinite(p).all() else math.nan
            )
            distance += scores["naturalness_dist"]
        if on_trial is not None:
            observed = {k: v if math.isfinite(v) else None for k, v in scores.items()}
            # An unavailable read is neutral. A nonfinite read forces collapse.
            if None in observed.values():
                observed["nonfinite"] = True
            observed.setdefault("target_shift", None)
            observed.setdefault("naturalness_dist", None)
            on_trial(alpha, observed)
    rate = repeated / n
    zone = thresholds.zone(kl / n, rate, entropy / n, baseline_entropy=entropy / n if alpha == 0 else baseline_entropy)
    perplexity = math.exp(nll / n) if nll / n < 709 else math.inf

    if not all(map(math.isfinite, (perplexity, shift, distance))):
        zone = "collapse"

    def finite(value: float) -> float | None:
        return value if math.isfinite(value) else None

    return EnvelopePoint(
        alpha,
        finite(max(kl / n, 0.0)),
        rate,
        finite(entropy / n),
        finite(perplexity),
        finite(shift / n) if reads else None,
        finite(distance / n) if behavior else None,
        zone,
    )


def evaluate_stability_envelope(
    host: EnvelopeHost,
    selector: str,
    prompts: Sequence[str],
    alphas: Sequence[float],
    *,
    max_new_tokens: int = 32,
    sampling: SamplingConfig | None = None,
    thresholds: EnvelopeThresholds = EnvelopeThresholds(),
    behavior_manifold: BehaviorManifold | None = None,
    on_trial: Callable[[float, dict[str, float | None]], None] | None = None,
) -> StabilityEnvelope:
    """Token-weighted raw KL, entropy, response perplexity and dual-coordinate shift.

    Pass a fitted (behavior surface, domain, node coordinates) triple for
    Hellinger-space naturalness. Summary bounds cover the contiguous positive
    sweep from zero. Negative observations are retained as individual points.
    """
    if (
        not nonblank(selector)
        or not prompts
        or isinstance(prompts, str)
        or not all(map(nonblank, prompts))
        or type(max_new_tokens) is not int
        or max_new_tokens < 1
        or not alphas
        or any(type(a) not in (int, float) or not math.isfinite(a) for a in alphas)
    ):
        raise InvalidEnvelopeError("supply a selector, nonblank prompts, finite alphas and a positive token count")
    config = sampling or SamplingConfig()
    config = replace(config, max_tokens=max_new_tokens, seed=config.seed if config.seed is not None else 0)
    with host.verification_scope():
        target = resolve_target(host, selector)
        reads = {}
        for layer, write in target.writes.items():
            norm = target.metric.mahalanobis_norm(layer, write)
            if norm > 0:
                reads[layer] = target.metric.apply_inv(layer, write) / norm

        def measure(alpha: float, baseline_entropy: float | None = None) -> EnvelopePoint:
            return _point(host, target.steering(alpha), prompts, alpha, config, thresholds, reads,
                          behavior_manifold, on_trial, baseline_entropy)

        base = measure(0.0)
        points = [base if alpha == 0 else measure(alpha, base.mean_entropy) for alpha in sorted({0.0, *alphas})]
    safe = caution = collapse = None
    for point in points:
        if point.alpha < 0:
            continue
        if point.zone == "collapse":
            collapse = point.alpha
            break
        if point.zone == "caution" or caution is not None:
            caution = point.alpha
        else:
            safe = point.alpha
    return StabilityEnvelope(selector, points, safe, caution, collapse)
