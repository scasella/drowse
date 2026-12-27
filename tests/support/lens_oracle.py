"""The autograd lens oracle: every kind and site by brute-force autograd.

Computes per-document lens estimates by autograd through the model's own
``transformers`` modules, applying :func:`relp.rules.relp_rules` for RelP
kinds (R, S) and plain autograd for standard kinds (J, K):

- output kinds: ``J_L[r] = mean_{t∈V} Σ_{t'∈V} ∂h_final(t')[r] / ∂h_L(t)``,
  read through a zero perturbation added to the site;
- input kinds: ``K_L[r] = Σ_{s∈V} mean_{t∈V} ∂h_L(t)[r] / ∂e(s)``, ``e`` the
  residual stream's input (``inputs_embeds``, the scaled embedding).

``V`` is the valid positions ``[skip_first, T − 1)``.  A site's residual is
reached through the module whose output is added to it: the block itself
(``out``), or the attention (its output norm on a sandwich block) for
``mid``.  Rows come ``batch`` at a time from replicated forwards, so the
oracle also runs on a real model for a handful of layers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from typing import Any, cast

import torch
from relp.rules import relp_rules
from torch import nn

from drowse.lens.key import LensKey
from drowse.model.blocks import model_spec

__all__ = ["oracle_estimate", "oracle_lens"]


def _first(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _with_first(output: Any, value: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        return (value, *output[1:])
    return value


def _mid_writer(model: Any, layer: int) -> nn.Module:
    """The module whose output the block adds to form its ``mid`` residual."""
    block = model_spec(model).blocks[layer]
    if block.attn_out_norm is not None:
        return block.attn_out_norm.module
    return block.attn.module


def _decoder(model: Any) -> nn.Module:
    return cast(nn.Module, model.get_decoder()) if hasattr(model, "get_decoder") else model


def oracle_estimate(
    model: Any,
    ids: torch.Tensor,
    *,
    kind: str,
    layers: Mapping[str, Sequence[int]],
    skip_first: int,
    batch: int = 64,
) -> dict[str, dict[int, torch.Tensor]]:
    """One document's lens estimate at ``layers`` (``{site: layers}``) by
    autograd, oriented as :class:`~drowse.lens.jlens.JacobianLens` holds it.

    Runs in the model's own precision (an fp64 model gives fp64 truth);
    returns CPU tensors in ``promote(dtype, fp32)``.
    """
    key = LensKey(kind)
    spec = model_spec(model)
    blocks = [block.module for block in spec.blocks]
    n_layers = len(blocks)
    device = spec.embed.weight.device
    dtype = spec.embed.weight.dtype
    work = torch.promote_types(dtype, torch.float32)
    ids = ids.to(device=device, dtype=torch.long)
    T = int(ids.numel())
    valid = torch.arange(skip_first, T - 1, device=device)
    if not valid.numel():
        raise ValueError("document leaves no valid position")
    d = spec.d_model
    decoder = _decoder(model)
    out: dict[str, dict[int, torch.Tensor]] = {
        site: {int(layer): torch.zeros(d, d, dtype=work) for layer in wanted}
        for site, wanted in layers.items()
    }
    with ExitStack() as stack, torch.enable_grad():
        if key.relp:
            stack.enter_context(relp_rules(model, rules="relp"))
        for start in range(0, d, batch):
            rows = list(range(start, min(start + batch, d)))
            b = len(rows)
            if key.family == "R":
                _output_rows(
                    decoder, blocks, model, ids, valid, rows, out,
                    n_layers=n_layers, d=d, dtype=dtype, work=work, b=b,
                )
            else:
                _input_rows(
                    decoder, blocks, model, spec, ids, valid, rows, out,
                    d=d, dtype=dtype, work=work, b=b,
                )
    return out


def _output_rows(
    decoder: nn.Module, blocks: list[nn.Module], model: Any, ids: torch.Tensor,
    valid: torch.Tensor, rows: list[int], out: dict[str, dict[int, torch.Tensor]],
    *, n_layers: int, d: int, dtype: torch.dtype, work: torch.dtype, b: int,
) -> None:
    T = int(ids.numel())
    device = ids.device
    probes: dict[tuple[str, int], torch.Tensor] = {}
    handles = []
    final: list[torch.Tensor] = []

    def add_probe(site: str, layer: int) -> Callable[..., Any]:
        def hook(_m: nn.Module, _args: Any, output: Any) -> Any:
            probe = torch.zeros(b, T, d, device=device, dtype=dtype, requires_grad=True)
            probes[(site, layer)] = probe
            return _with_first(output, _first(output) + probe)
        return hook

    try:
        for site, wanted in out.items():
            for layer in wanted:
                module = blocks[layer] if site == "out" else _mid_writer(model, layer)
                handles.append(module.register_forward_hook(add_probe(site, layer)))
        handles.append(blocks[n_layers - 1].register_forward_hook(
            lambda _m, _a, output: final.append(_first(output)),
        ))
        decoder(input_ids=ids[None].expand(b, T), use_cache=False)
        cot = torch.zeros(b, T, d, device=device, dtype=final[-1].dtype)
        index = torch.arange(b, device=device)
        cot[index[:, None], valid[None, :], torch.tensor(rows, device=device)[:, None]] = 1
        names = list(probes)
        grads = torch.autograd.grad(final[-1], [probes[n] for n in names], grad_outputs=cot)
    finally:
        for handle in handles:
            handle.remove()
    for (site, layer), grad in zip(names, grads):
        out[site][layer][rows] = grad[:, valid].to(work).mean(1).cpu()


def _input_rows(
    decoder: nn.Module, blocks: list[nn.Module], model: Any, spec: Any, ids: torch.Tensor,
    valid: torch.Tensor, rows: list[int], out: dict[str, dict[int, torch.Tensor]],
    *, d: int, dtype: torch.dtype, work: torch.dtype, b: int,
) -> None:
    T = int(ids.numel())
    device = ids.device
    index = torch.arange(b, device=device)
    row_index = torch.tensor(rows, device=device)
    with torch.no_grad():
        embeds = spec.embed(ids)
    for site, wanted in out.items():
        for layer in wanted:
            e = embeds[None].expand(b, T, d).clone().requires_grad_(True)
            captured: list[torch.Tensor] = []
            if site == "out":
                handle = blocks[layer].register_forward_hook(
                    lambda _m, _a, output: captured.append(_first(output)),
                )
            else:
                norm = spec.blocks[layer].mlp_in_norm.module
                handle = norm.register_forward_pre_hook(
                    lambda _m, args: captured.append(args[0]),
                )
            try:
                decoder(inputs_embeds=e, use_cache=False)
            finally:
                handle.remove()
            target = captured[0]
            cot = torch.zeros_like(target)
            cot[index[:, None], valid[None, :], row_index[:, None]] = 1.0 / valid.numel()
            (grad,) = torch.autograd.grad(target, [e], grad_outputs=cot)
            out[site][layer][rows] = grad[:, valid].to(work).sum(1).cpu()


def oracle_lens(
    model: Any,
    rows: Sequence[Sequence[int]],
    *,
    kind: str,
    layers: Mapping[str, Sequence[int]],
    skip_first: int,
    batch: int = 64,
) -> dict[str, dict[int, torch.Tensor]]:
    """The equal-weight mean of :func:`oracle_estimate` over documents."""
    usable = [list(row) for row in rows if len(row) - 1 - skip_first > 0]
    total: dict[str, dict[int, torch.Tensor]] | None = None
    for row in usable:
        est = oracle_estimate(
            model, torch.tensor(row), kind=kind, layers=layers,
            skip_first=skip_first, batch=batch,
        )
        if total is None:
            total = est
        else:
            for site, matrices in est.items():
                for layer, matrix in matrices.items():
                    total[site][layer] += matrix
    if total is None:
        raise ValueError("no usable document")
    for matrices in total.values():
        for matrix in matrices.values():
            matrix /= len(usable)
    return total
