"""Unit directions: what each unit kind reads and writes, from the weights.

Pure functions of a layer's :class:`~drowse.model.anatomy.LayerAnatomy` (and
:func:`head_read_rows` of a dense :class:`~drowse.model.blocks.BlockSpec`),
in fp32 on CPU, delegating pure-tensor weight extraction to
:mod:`rslens.units` over :class:`relp.BlockSpec`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal, NamedTuple

import torch
from relp.adapters import block_to_spec
from relp.spec import BlockSpec as RelpBlockSpec, DenseMLPSpec
from rslens.units import (
    head_write_subspaces,
    mlp_read_directions,
    mlp_write_directions,
    ov_gate_read_directions,
    ov_value_read_directions,
    ov_write_directions,
    qk_key_read_directions,
    qk_query_read_directions,
)

from drowse.errors import RequestError
from drowse.model.anatomy import LayerAnatomy
from drowse.model.blocks import BlockSpec

Pole = Literal["+", "-"]


class UnitIndexError(RequestError):
    """A unit index outside its layer (400)."""


def _check(kind: str, index: int, count: int, layer: int) -> int:
    index = int(index)
    if not 0 <= index < count:
        raise UnitIndexError(
            f"{kind} {index} is outside block {layer} "
            f"({count} {kind}s, 0..{count - 1})"
        )
    return index


def _check_pole(pole: Pole) -> Pole:
    if pole not in ("+", "-"):
        raise ValueError(f"pole must be '+' or '-', got {pole!r}")
    return pole


def _single_mlp_block(lay: LayerAnatomy, n: int) -> RelpBlockSpec:
    """Slice ``lay``'s :class:`relp.BlockSpec` to neuron ``n`` so single-neuron
    reads avoid materializing the full ``[d, d_ff]`` weight matrix."""
    block = lay.to_block_spec()
    mlp = block.mlp
    assert mlp is not None
    if isinstance(mlp, DenseMLPSpec):
        sliced = DenseMLPSpec(
            wg=mlp.wg[n : n + 1],
            wu=None if mlp.wu is None else mlp.wu[n : n + 1],
            wd=mlp.wd[:, n : n + 1],
            act_name=mlp.act_name,
        )
    else:
        routed = mlp.num_experts * mlp.intermediate_dim
        if n < routed:
            e, i = divmod(n, mlp.intermediate_dim)
            gu = mlp.gate_up_proj[e]
            sliced = DenseMLPSpec(
                wg=gu[i : i + 1],
                wu=gu[mlp.intermediate_dim + i : mlp.intermediate_dim + i + 1],
                wd=mlp.down_proj[e, :, i : i + 1],
                act_name=mlp.act_name,
            )
        else:
            assert mlp.shared_expert is not None
            j = n - routed
            se = mlp.shared_expert
            sliced = DenseMLPSpec(
                wg=se.wg[j : j + 1],
                wu=None if se.wu is None else se.wu[j : j + 1],
                wd=se.wd[:, j : j + 1],
                act_name=se.act_name,
            )
    return replace(block, mlp=sliced)


# -- neurons ----------------------------------------------------------------------

def neuron_writes(lay: LayerAnatomy) -> torch.Tensor:
    """Every neuron's ``+``-pole write, ``[d_model, d_ff]`` (column ``n``)."""
    return mlp_write_directions(lay.to_block_spec()).cpu()


def neuron_write(lay: LayerAnatomy, n: int) -> torch.Tensor:
    """Neuron ``n``'s ``+``-pole write ``s · γ_out ⊙ W_down[:, n]``, ``[d_model]``."""
    n = _check("MLP neuron", n, lay.d_ff, lay.layer)
    return mlp_write_directions(_single_mlp_block(lay, n))[:, 0].cpu()


def neuron_read_rows(lay: LayerAnatomy) -> tuple[torch.Tensor, torch.Tensor]:
    """``(â, b̂)``: every neuron's unit gate and up rows times ``γ_in``,
    ``[d_ff, d_model]`` (an ungated MLP's ``b̂`` is zero)."""
    reads = mlp_read_directions(lay.to_block_spec())
    if reads.neg is None:
        pos = reads.pos.cpu()
        return pos, torch.zeros_like(pos)
    a = 0.5 * (reads.pos + reads.neg)
    b = 0.5 * (reads.pos - reads.neg)
    return a.cpu(), b.cpu()


def neuron_reads(lay: LayerAnatomy, pole: Pole) -> torch.Tensor:
    """Every neuron's read direction ``â ± b̂`` for ``pole``, ``[d_ff, d_model]``
    (ungated: ``±â``)."""
    _check_pole(pole)
    reads = mlp_read_directions(lay.to_block_spec())
    if pole == "+":
        return reads.pos.cpu()
    return (-reads.pos if reads.neg is None else reads.neg).cpu()


def neuron_read(lay: LayerAnatomy, n: int, pole: Pole) -> torch.Tensor:
    """Neuron ``n``'s read direction for ``pole``: ``â + b̂`` or ``â − b̂``
    (ungated: ``±â``), ``[d_model]``."""
    n = _check("MLP neuron", n, lay.d_ff, lay.layer)
    _check_pole(pole)
    reads = mlp_read_directions(_single_mlp_block(lay, n))
    if pole == "+":
        return reads.pos[0].cpu()
    return (-reads.pos[0] if reads.neg is None else reads.neg[0]).cpu()


# -- heads and OV neurons ------------------------------------------------------

def attn_neuron_writes(lay: LayerAnatomy) -> torch.Tensor:
    """Every output projection input coordinate's write ``γ_mix_out ⊙ W_O[:, n]``,
    ``[d_model, n_heads·head_dim]``, as it lands at ``mid`` (before the
    layer scalar)."""
    return ov_write_directions(lay.to_block_spec()).cpu()


def attn_neuron_write(lay: LayerAnatomy, n: int) -> torch.Tensor:
    """OV neuron ``n``'s write ``γ_mix_out ⊙ W_O[:, n]``, ``[d_model]``."""
    n = _check("OV neuron", n, lay.mixer.width, lay.layer)
    return ov_write_directions(lay.to_block_spec())[:, n].cpu()


def head_write_matrix(lay: LayerAnatomy, h: int) -> torch.Tensor:
    """Head ``h``'s write ``γ_mix_out ⊙ W_O[:, h·hd:(h+1)·hd]``,
    ``[d_model, head_dim]``: ``W_O^h z`` for the head's output ``z`` as it
    lands at ``mid``."""
    h = _check("head", h, lay.mixer.n_heads, lay.layer)
    return head_write_subspaces(lay.to_block_spec())[h].cpu().contiguous()


class AttnRows(NamedTuple):
    """Every OV neuron's read rows at the mixer's input, ``[n, d]``,
    times its input norm's gain: ``value`` (at the positions its head
    attends to) and ``gate`` (at its own)."""

    value: torch.Tensor
    gate: torch.Tensor


def attn_neuron_rows(lay: LayerAnatomy) -> AttnRows:
    """The value and gate rows of a gated layer's OV neurons."""
    if not lay.mixer.gated:
        raise UnitIndexError(f"layer {lay.layer}'s mixer is not gated: it has no OV neurons")
    block = lay.to_block_spec()
    gate = ov_gate_read_directions(block)
    if gate is None:
        raise UnitIndexError(f"layer {lay.layer}'s mixer is not gated: it has no OV neurons")
    return AttnRows(
        value=ov_value_read_directions(block).cpu(),
        gate=gate.cpu(),
    )


class QueryRows(NamedTuple):
    """Every QK neuron's rows at the mixer's input, ``[n, d]``, times the
    input norm's gain and the convolution's summed taps: ``key`` (writes
    its slot) and ``query`` (reads it back)."""

    key: torch.Tensor
    query: torch.Tensor


def query_neuron_rows(lay: LayerAnatomy) -> QueryRows:
    """The key and query rows of a DeltaNet layer's QK neurons."""
    if not lay.mixer.deltanet:
        raise UnitIndexError(f"layer {lay.layer} is not a Gated DeltaNet layer: it has no QK neurons")
    block = lay.to_block_spec()
    return QueryRows(
        key=qk_key_read_directions(block).cpu(),
        query=qk_query_read_directions(block).cpu(),
    )


# -- dense head inputs ------------------------------------------------------------

class HeadReads(NamedTuple):
    """One query head's read rows as the residual sees them, ``[head_dim, d_model]``."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor


def head_read_rows(spec: BlockSpec, h: int) -> HeadReads:
    """Head ``h``'s query, key and value rows times ``γ_attn`` (its KV head's
    for k, v), on a dense block's description."""
    attn = spec.attn
    h = _check("head", h, attn.n_heads, spec.layer)
    hd = attn.head_dim
    kv = attn.kv_head(h)
    block = block_to_spec(spec.module, spec.layer)
    return HeadReads(
        query=qk_query_read_directions(block)[h * hd : (h + 1) * hd].cpu(),
        key=qk_key_read_directions(block)[kv * hd : (kv + 1) * hd].cpu(),
        value=ov_value_read_directions(block)[h * hd : (h + 1) * hd].cpu(),
    )


__all__ = [
    "AttnRows",
    "HeadReads",
    "Pole",
    "QueryRows",
    "UnitIndexError",
    "attn_neuron_rows",
    "attn_neuron_write",
    "attn_neuron_writes",
    "head_read_rows",
    "head_write_matrix",
    "neuron_read",
    "neuron_read_rows",
    "neuron_reads",
    "neuron_write",
    "neuron_writes",
    "query_neuron_rows",
]
