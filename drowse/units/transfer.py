"""Cross-scale circuit matching on probe responses, tested by joint mean ablation."""

from __future__ import annotations

import random
from collections.abc import Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

import torch
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from drowse.errors import RequestError, SteeringCompositionError
from drowse.geometry.platonic import relative_depth
from drowse.model.readout import get_output_projection, get_unembedding
from drowse.model.tokens import last_content_index
from drowse.model.units import attn_neuron_writes
from drowse.naming import HeadRef, OvNeuronRef, parse_unit_ref
from drowse.units.runtime import UnitsRuntime, UnitsUnavailableError


class CircuitHost(Protocol):
    """Provide isolated unit reads and completion scoring for circuit transfer.

    ``_profiles`` tokenizes raw prompts for matching. ``_margins`` uses
    chat-templated user messages to score full completion pairs.
    """

    @property
    def model_id(self) -> str: ...
    @property
    def model(self) -> Any: ...
    @property
    def tokenizer(self) -> Any: ...
    @property
    def units(self) -> Any: ...
    @property
    def device(self) -> torch.device: ...
    def verification_scope(self) -> AbstractContextManager[None]: ...
    def score_choices(self, messages: list[dict[str, str]], choices: list[str], *, steering: str | None) -> Any: ...


class ContrastItem(BaseModel):
    """Positive minus negative joint log probability. A tie is never a hit."""

    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=4096)
    positive: str = Field(default="yes", min_length=1, max_length=512)
    negative: str = Field(default="no", min_length=1, max_length=512)
    direction: Literal[-1, 1] | None = None


class UnitSignature(BaseModel):
    """Normalized probe profile and relative depth of a softmax Q head or gated OV neuron.

    ``effect_sign`` records the sign of the mean ablated minus baseline
    log-probability margin on the source probes.
    """

    model_config = ConfigDict(extra="forbid")
    unit: str
    kind: Literal["head", "ov"]
    relative_depth: float = Field(ge=0, le=1)
    profile: list[FiniteFloat] = Field(min_length=1, max_length=128)
    top_probe_indices: list[int] = Field(default_factory=list, max_length=8)
    effect_sign: Literal[-1, 0, 1]


class CircuitSignature(BaseModel):
    """Source units, ordered matching probes and joint ablation effect sign.

    The target reuses these prompts for matching only. Held-out
    ``contrast_items`` must have strictly disjoint prompt texts.
    """

    model_config = ConfigDict(extra="forbid")
    source_model_id: str
    n_layers: int = Field(ge=1)
    probe_prompts: list[ContrastItem] = Field(min_length=1, max_length=128)
    units: list[UnitSignature] = Field(min_length=1, max_length=128)
    effect_sign: Literal[-1, 0, 1]

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass(frozen=True)
class CircuitTransferReport:
    """One-to-one unit matches and held-out changes in positive-minus-negative
    log-probability margins under joint ablation.

    Only shifts strictly in the predicted direction count as hits. The
    one-sided p-value counts tied or better rates from random circuits.
    """

    source_model_id: str
    target_model_id: str
    matches: dict[str, str]
    similarities: dict[str, float]
    shifts: list[float]
    predicted_directions: list[int]
    fraction_predicted_direction: float
    null_rates: list[float]
    p_value: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ref(name: str, runtime: UnitsRuntime | None = None) -> HeadRef | OvNeuronRef:
    try:
        ref = parse_unit_ref(name)
        if runtime is not None:
            runtime.check(ref)
    except RequestError as exc:
        raise SteeringCompositionError(str(exc)) from exc
    if isinstance(ref, OvNeuronRef) or isinstance(ref, HeadRef) and not ref.deltanet:
        return ref
    raise SteeringCompositionError(f"{name}: expected an attention Q head or gated OV neuron")


def _items(values: Sequence[Any]) -> list[ContrastItem]:
    if isinstance(values, str) or not 1 <= len(values) <= 128:
        raise RequestError("Supply 1–128 contrasts")
    try:
        items = [ContrastItem(prompt=v) if isinstance(v, str) else ContrastItem.model_validate(v) for v in values]
    except ValidationError as exc:
        raise RequestError(f"Invalid contrast: {exc}") from exc
    if any(not item.prompt.strip() or item.positive == item.negative for item in items):
        raise RequestError("Contrasts require a prompt and distinct positive and negative completions")
    return items


def _margins(host: CircuitHost, probes: list[ContrastItem], units: Sequence[str] = ()) -> torch.Tensor:
    steering = " + ".join(f"!{unit}" for unit in units) or None
    values = []
    for item in probes:
        positive, negative = host.score_choices(
            [{"role": "user", "content": item.prompt}],
            [item.positive, item.negative],
            steering=steering,
        ).choices
        values.append(positive.sum_logprob - negative.sum_logprob)
    result = torch.tensor(values, dtype=torch.float64)
    if not torch.isfinite(result).all():
        raise UnitsUnavailableError("Nonfinite choice scores in circuit test")
    return result


@torch.inference_mode()
def _profiles(host: CircuitHost, probes: list[ContrastItem], units: Sequence[str]) -> dict[str, torch.Tensor]:
    """One forward per probe for all candidates. Read the neutral-relative
    write through the first distinguishing token pair's logit-lens covector.
    The exact behavioral test below scores the full completions separately.
    """
    runtime: UnitsRuntime = host.units.runtime
    refs = [_ref(name, runtime) for name in units]
    layers = sorted({ref.layer for ref in refs})
    stats = runtime.stats()
    model = getattr(host.model, "_orig_mod", host.model)
    readout = get_unembedding(model)
    projection = get_output_projection(model)
    gain = runtime.anatomy().final_norm.gain(device=readout.device)
    contrasts = []
    for p in probes:
        a, b = [host.tokenizer.encode(text, add_special_tokens=False) for text in (p.positive, p.negative)]
        pair = next(((i, j) for i, j in zip(a, b) if i != j), None)
        if pair is None:
            raise RequestError("Probe choices need a distinct token before either completion ends")
        u = readout[pair[0]].float() - readout[pair[1]].float()
        if projection is not None:
            u = u @ projection.float()
        contrasts.append(u * gain)
    covectors = torch.stack(contrasts).cpu()
    captured: dict[int, list[torch.Tensor]] = {i: [] for i in layers}

    # Hooks stay installed across prompts, each with its own pooling index.
    position = [0]

    def tap(layer: int):
        def collect(module: Any, args: tuple[torch.Tensor, ...]) -> None:
            captured[layer].append(args[0][0, position[0]].float().clone())

        return collect

    with ExitStack() as stack:
        for layer in layers:
            handle = runtime.layer(layer).mixer.out.register_forward_pre_hook(tap(layer))
            stack.callback(handle.remove)
        for p in probes:
            ids = host.tokenizer(p.prompt, return_tensors="pt")["input_ids"]
            if not ids.shape[1]:
                raise RequestError("Empty probe token sequence")
            position[0] = last_content_index(ids[0].tolist(), host.tokenizer)
            model(input_ids=ids.to(host.device), use_cache=False)
    outputs = {}
    for layer in layers:
        lay = runtime.layer(layer)
        delta = torch.stack(captured[layer]).cpu() - stats.layer(layer).head_mean.flatten()
        effects = delta * (covectors @ attn_neuron_writes(lay))
        heads = effects.reshape(len(probes), lay.mixer.n_heads, -1).sum(-1)
        if not torch.isfinite(effects).all():
            raise UnitsUnavailableError(f"Nonfinite circuit profile at L{layer}")
        for ref in refs:
            if ref.layer == layer:
                outputs[str(ref)] = (heads if isinstance(ref, HeadRef) else effects)[:, ref.index]
    return outputs


def extract_circuit_signature(
    host: CircuitHost,
    units: Sequence[str],
    *,
    probe_prompts: Sequence[Any],
) -> CircuitSignature:
    """Measure source signs with actual per-unit and joint ablations."""
    probes = _items(probe_prompts)
    with host.verification_scope():
        runtime: UnitsRuntime = host.units.runtime
        refs = [_ref(unit, runtime) for unit in units]
        if not 1 <= len(refs) <= 128 or len(set(refs)) != len(refs):
            raise SteeringCompositionError("Supply 1–128 distinct circuit units")
        names = list(map(str, refs))
        profiles = _profiles(host, probes, names)
        baseline = _margins(host, probes)

        def sign(group: list[str]) -> Literal[-1, 0, 1]:
            effect = float((_margins(host, probes, group) - baseline).mean())
            return 1 if effect > 0 else -1 if effect < 0 else 0

        signatures = []
        for ref in refs:
            profile = torch.nn.functional.normalize(profiles[str(ref)], dim=0)
            signatures.append(
                UnitSignature(
                    unit=str(ref),
                    kind="head" if isinstance(ref, HeadRef) else "ov",
                    relative_depth=relative_depth(ref.layer, runtime.n_layers),
                    profile=profile.tolist(),
                    effect_sign=sign([str(ref)]),
                    top_probe_indices=profile.abs().argsort(descending=True, stable=True)[:8].tolist(),
                )
            )
        return CircuitSignature(
            source_model_id=host.model_id,
            n_layers=runtime.n_layers,
            probe_prompts=probes,
            units=signatures,
            effect_sign=sign(names) if len(names) > 1 else signatures[0].effect_sign,
        )


def _assign(preferences: dict[str, list[str]]) -> dict[str, str]:
    """Greedy assignment with augmenting paths for overlapping bands."""
    owner: dict[str, str] = {}

    def place(src: str, seen: set[str]) -> bool:
        for dst in preferences[src]:
            if dst not in owner:
                owner[dst] = src
                return True
        for dst in preferences[src]:
            if dst not in seen:
                seen.add(dst)
                if place(owner[dst], seen):
                    owner[dst] = src
                    return True
        return False

    for name in sorted(preferences, key=lambda key: len(preferences[key])):
        if not place(name, set()):
            raise SteeringCompositionError(f"No one-to-one depth-band match for {name}")
    return {src: dst for dst, src in owner.items()}


def match_and_transfer_circuit(
    target_host: CircuitHost,
    signature: CircuitSignature,
    *,
    contrast_items: Sequence[Any],
    n_null_circuits: int = 49,
    seed: int = 0,
    depth_tolerance: int = 1,
) -> CircuitTransferReport:
    """Match on the original probes only. Freeze predictions before target scoring."""
    if (
        type(n_null_circuits) is not int or n_null_circuits < 1
        or type(depth_tolerance) is not int or depth_tolerance < 0
    ):
        raise RequestError("Use a positive null count and nonnegative depth tolerance")
    items = _items(contrast_items)
    probes = _items(signature.probe_prompts)
    if {p.prompt for p in probes} & {p.prompt for p in items}:
        raise RequestError("Use held-out contrast prompts distinct from signature probes")
    predicted = [p.direction or signature.effect_sign for p in items]
    if not all(predicted):
        raise RequestError("Source circuit has zero mean effect. Specify direction for each contrast.")
    rng = random.Random(seed)
    with target_host.verification_scope():
        runtime: UnitsRuntime = target_host.units.runtime
        bands: dict[str, list[str]] = {}
        for unit in signature.units:
            ref = _ref(unit.unit)
            if (
                str(ref) != unit.unit
                or ref.kind != unit.kind
                or unit.unit in bands
                or ref.layer >= signature.n_layers
                or abs(relative_depth(ref.layer, signature.n_layers) - unit.relative_depth) > 1e-6
                or len(unit.profile) != len(probes)
            ):
                raise SteeringCompositionError(f"Inconsistent circuit signature for {unit.unit}")
            center = round(unit.relative_depth * (runtime.n_layers - 1))
            bands[unit.unit] = [
                str(runtime.ref(unit.kind, layer, index))
                for layer in range(
                    max(0, center - depth_tolerance), min(runtime.n_layers, center + depth_tolerance + 1)
                )
                if unit.kind != "head" or not runtime.layer(layer).mixer.deltanet
                for index in range(runtime.count(unit.kind, layer))
            ]
        _assign(bands)
        candidates = sorted(set().union(*bands.values()))
        profiles = _profiles(target_host, probes, candidates)
        scores = {}
        ranked = {}
        for unit in signature.units:
            names = bands[unit.unit]
            # Even a finite double can overflow when its norm is squared.
            v = torch.tensor(unit.profile, dtype=torch.float64)
            scale = v.abs().max()
            v = v / scale if scale > 0 else v
            values = torch.cosine_similarity(v[None], torch.stack([profiles[name] for name in names]).double())
            if not torch.isfinite(values).all():
                raise SteeringCompositionError(f"Nonfinite circuit similarity for {unit.unit}")
            scores[unit.unit] = dict(zip(names, values.tolist(), strict=True))
            ranked[unit.unit] = sorted(names, key=scores[unit.unit].__getitem__, reverse=True)
        # Give the strongest cosine first choice among equally constrained bands.
        priority = sorted(ranked, key=lambda key: -scores[key][ranked[key][0]])
        matches = _assign({key: ranked[key] for key in priority})
        baseline = _margins(target_host, items)
        cache: dict[tuple[str, ...], torch.Tensor] = {}

        def evaluate(group: dict[str, str]) -> tuple[torch.Tensor, float]:
            key = tuple(sorted(group.values()))
            if key not in cache:
                cache[key] = _margins(target_host, items, key) - baseline
            shifts = cache[key]
            return shifts, float((shifts * torch.tensor(predicted) > 0).double().mean())

        shifts, observed = evaluate(matches)
        nulls = []
        for _ in range(n_null_circuits):
            random_group = _assign({k: rng.sample(v, len(v)) for k, v in bands.items()})
            nulls.append(evaluate(random_group)[1])
    return CircuitTransferReport(
        signature.source_model_id,
        target_host.model_id,
        matches,
        {k: scores[k][v] for k, v in matches.items()},
        shifts.tolist(),
        predicted,
        observed,
        nulls,
        (1 + sum(v >= observed for v in nulls)) / (1 + n_null_circuits),
    )
