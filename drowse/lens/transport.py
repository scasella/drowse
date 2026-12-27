"""Transport: per-document block linear maps and Jacobian sweeps via ``relp`` and ``rslens``.

Each decoder block is, on a fixed document, a fixed linear map of its input
residual.  :func:`linearize` delegates the primal and map construction to
:func:`relp.layers.linearize` (covering ``rules="relp"`` with ``_scores_norm``
for R/S lenses and ``rules="standard"`` for J/K lenses); :func:`jvp` and
:func:`vjp` are :mod:`relp.layers`'s forward and adjoint maps; and
:func:`document_estimate` delegates per-document R/S sweeps to
:mod:`rslens.transport`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
import torch.nn as nn
from relp._device import promote_work_dtype
from relp.adapters import from_module
from relp.layers import Layer, jvp, linearize as _relp_linearize, vjp
from relp.rules import RULES, Rules
from relp.spec import StackSpec
from rslens.transport import Accumulator, r_lens_doc, s_lens_doc, target_layers

from drowse.model.blocks import ModelSpec, to_relp_stack_spec


def rules_for(kind: str) -> Rules:
    """``"relp"`` for R and S, ``"standard"`` for J and K."""
    if kind in ("R", "S"):
        return "relp"
    if kind in ("J", "K"):
        return "standard"
    raise ValueError(f"lens kind must be J, R, K or S, got {kind!r}")


def valid_rows(n_tokens: int, skip_first: int) -> int:
    """The number of valid positions ``[skip_first, n_tokens − 1)``."""
    return max(0, int(n_tokens) - 1 - int(skip_first))


def blocks_needed(
    direction: str, n_layers: int, layers: Mapping[str, Sequence[int]],
) -> list[int]:
    """The blocks whose maps a sweep over ``layers`` (``{site: layers}``) reads."""
    out = [int(layer) for layer in layers.get("out", ())]
    mid = [int(layer) for layer in layers.get("mid", ())]
    if not (out or mid):
        return []
    if direction == "output":
        lowest = min([layer + 1 for layer in out] + mid)
        return list(range(lowest, n_layers))
    return list(range(max(out + mid) + 1))


def _to_stack_spec(spec: ModelSpec | StackSpec | nn.Module) -> StackSpec:
    if isinstance(spec, StackSpec):
        return spec
    if isinstance(spec, ModelSpec):
        return to_relp_stack_spec(spec)
    return from_module(spec)


@torch.no_grad()
def linearize(
    spec: ModelSpec | StackSpec | nn.Module,
    ids: torch.Tensor,
    *,
    rules: Rules,
    skip_first: int,
    blocks: Sequence[int] | None = None,
) -> dict[int, Layer]:
    """Run the primal over one document via :func:`relp.layers.linearize` and
    return ``{layer_idx: Layer}`` for the requested blocks."""
    if rules not in RULES:
        raise ValueError(f"rules must be one of {RULES}, got {rules!r}")
    if valid_rows(int(ids.numel()), skip_first) <= 0:
        raise ValueError(
            f"a {int(ids.numel())}-token document leaves no valid position "
            f"after the first {skip_first}"
        )
    stack = _to_stack_spec(spec)
    wanted = set(range(stack.n_layers)) if blocks is None else {int(b) for b in blocks}
    if not wanted:
        return {}
    maps = _relp_linearize(
        stack, ids, skip_first=int(skip_first), rules=rules, max_layer=max(wanted),
    )
    return {index: layer_map for index, layer_map in enumerate(maps) if index in wanted}


@torch.no_grad()
def document_estimate(
    spec: ModelSpec | StackSpec | nn.Module,
    ids: torch.Tensor,
    *,
    kind: str,
    layers: Mapping[str, Sequence[int]],
    skip_first: int,
    dim_batch: int = 256,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, dict[int, torch.Tensor]]:
    """One document's lens estimate at ``layers`` (``{site: layers}``), in
    working precision, oriented as :class:`JacobianLens` holds them: ``J_L``
    ``[d_final, d]`` for output kinds, ``K_L`` ``[d, d_emb]`` for input kinds.
    """
    from drowse.lens.key import FAMILY_DIRECTION, LensKey

    key = LensKey(kind)
    rules = rules_for(kind)
    direction = FAMILY_DIRECTION[key.family]
    if valid_rows(int(ids.numel()), skip_first) <= 0:
        raise ValueError(
            f"a {int(ids.numel())}-token document leaves no valid position "
            f"after the first {skip_first}"
        )
    active = {site: [int(layer) for layer in wanted] for site, wanted in layers.items() if wanted}
    if not active:
        return {}

    stack = _to_stack_spec(spec)
    embed_w = stack.embed_weight
    device = embed_w.device if embed_w is not None else ids.device
    work = promote_work_dtype(embed_w.dtype if embed_w is not None else torch.float32)
    d = stack.d_model

    if direction == "output":
        acc_layers = {site: target_layers("R", site, stack.n_layers) for site in active}
        acc = Accumulator(acc_layers, d, device="cpu", doc_weighting="equal", dtype=work)
        r_lens_doc(
            stack, ids, acc, 0, dim_batch=int(dim_batch), skip_first=int(skip_first),
            rules=rules, cancel_check=cancel_check,
        )
    else:
        max_layer = max(layer for wanted in active.values() for layer in wanted)
        maps = _relp_linearize(
            stack, ids, skip_first=int(skip_first), rules=rules, max_layer=max_layer,
        )
        acc_layers = {site: max_layer + 1 for site in active}
        acc = Accumulator(acc_layers, d, device="cpu", doc_weighting="equal", dtype=work)
        s_lens_doc(
            stack, ids, acc, 0, dim_batch=int(dim_batch), maps=maps,
            skip_first=int(skip_first), rules=rules, cancel_check=cancel_check,
        )

    out: dict[str, dict[int, torch.Tensor]] = {site: {} for site in layers}
    for site, wanted in active.items():
        mean = acc.mean(site, half=0)
        for layer in wanted:
            out[site][layer] = mean[layer].to(device=device)
    return out


__all__ = [
    "RULES",
    "Layer",
    "Rules",
    "blocks_needed",
    "document_estimate",
    "jvp",
    "linearize",
    "rules_for",
    "valid_rows",
    "vjp",
]
