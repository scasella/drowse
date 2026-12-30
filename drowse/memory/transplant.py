"""Live projection edits and crossed attention / DeltaNet cache experiments.

Spans are zero-based and half-open. The boundary after the followers must
precede the deciding query. A literal cue is appended as a separate token,
never merged by re-tokenizing the prompt. All arms use the same split.
"""
from __future__ import annotations

import copy
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Literal, get_args

import torch
from typing_extensions import TypedDict

from drowse.errors import MemorySurgeryError, UnsupportedBlockError
from drowse.generation.decode import GenerationConfig, GenerationState, generate_steered
from drowse.memory.lineage import TokenInput, token_ids
from drowse.model.anatomy import Anatomy, Mixer, model_anatomy
from drowse.model.chat import logits_keep_kwarg

Component = Literal["pre_rope_K", "V", "full_KV", "deltanet_recurrent", "deltanet_conv", "factorial"]


@dataclass(frozen=True)
class StateTransplantSpec:
    component: Component = "full_KV"
    layers: tuple[int, ...] | None = None
    kv_heads: tuple[int, ...] | None = None
    span: tuple[int, int] | None = None
    followers: int = 0
    write_mask_before: bool = True


class TransplantArm(TypedDict):
    token_ids: list[int]
    text: str
    logit_margin: float
    margin_delta: float
    max_abs_logit_diff: float
    k_mse: float | None
    projected_mse: float | None
    projected_recovery: float | None


class TransplantResult(TypedDict):
    query_position: int
    query_token_id: int
    span: list[int]
    margin_tokens: list[int]
    arms: dict[str, TransplantArm]


@dataclass
class _Target:
    layer: int
    mixer: Mixer
    heads: list[int]


def _targets(anatomy: Anatomy, spec: StateTransplantSpec) -> tuple[list[_Target], list[_Target]]:
    if spec.component not in get_args(Component):
        raise MemorySurgeryError("Unknown transplant component")
    recurrent = spec.component.startswith("deltanet")
    attention: list[_Target] = []
    delta: list[_Target] = []
    indices = range(anatomy.n_layers) if spec.layers is None else spec.layers
    if len(set(indices)) != len(indices):
        raise MemorySurgeryError("Select each layer only once")
    for index in indices:
        if type(index) is not int or not 0 <= index < anatomy.n_layers:
            raise MemorySurgeryError(f"Invalid decoder layer {index}")
        mix = anatomy.layers[index].mixer
        if spec.component != "factorial" and mix.deltanet != recurrent:
            if spec.layers is not None:
                raise MemorySurgeryError(f"Layer {index} cannot supply {spec.component}")
            continue
        heads = list(range(mix.n_kv_heads) if spec.kv_heads is None else spec.kv_heads)
        if not heads or len(set(heads)) != len(heads) or any(type(h) is not int or not 0 <= h < mix.n_kv_heads for h in heads):
            raise MemorySurgeryError(f"Layer {index} has {mix.n_kv_heads} KV heads")
        if mix.n_heads % mix.n_kv_heads or mix.head_dim <= 0:
            raise MemorySurgeryError(f"Unsupported head layout on layer {index}")
        if not mix.deltanet and not all(hasattr(mix.module, f"{p}_proj") for p in "qkv"):
            raise MemorySurgeryError("Live surgery requires separate Q, K and V projections")
        (delta if mix.deltanet else attention).append(_Target(index, mix, heads))
    if (recurrent or spec.component == "factorial") and not delta:
        raise MemorySurgeryError("Select a hybrid model with DeltaNet layers")
    if not recurrent and not attention:
        raise MemorySurgeryError("Select at least one attention layer")
    return attention, delta


# Normalized K before rotation, and V before the attention kernel.
Rows = dict[tuple[int, str], torch.Tensor]


def _projection_view(target: _Target, kind: str, seq_len: int, args: tuple[Any, ...],
                     out: torch.Tensor) -> torch.Tensor:
    """Expose [batch, token, head, channel] without copying the projection."""
    mix = target.mixer
    heads = mix.n_heads if kind == "Q" else mix.n_kv_heads
    dim = mix.head_dim
    if out.shape == (1, seq_len, heads * dim):
        return out.view(1, seq_len, heads, dim)
    if kind == "Q" and out.shape == (1, seq_len, heads * 2 * dim):
        return out.view(1, seq_len, heads, 2 * dim)[..., :dim]
    if out.shape == (1, heads, seq_len, dim):
        # Gemma normalizes after transposing, Qwen before. For a square
        # layout the norm input retains the strides even if its output doesn't.
        if heads != seq_len:
            return out.transpose(1, 2)
        if seq_len > 1:
            source = args[0] if args else None
            if not isinstance(source, torch.Tensor) or source.shape != out.shape or source.stride(1) == source.stride(2):
                raise MemorySurgeryError(f"Ambiguous {kind} projection layout on layer {target.layer}")
            if source.stride(1) < source.stride(2):
                return out.transpose(1, 2)
    if out.shape == (1, seq_len, heads, dim):
        return out
    raise MemorySurgeryError(f"Unexpected {kind} projection layout on layer {target.layer}")


def _projection(target: _Target, kind: str, seq_len: int, span: slice, rows: Rows, donor: Rows | None):
    def hook(_module: Any, args: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
        key = target.layer, kind
        patch = donor.get(key) if donor is not None else None
        edited = out.contiguous().clone() if patch is not None else out
        view = _projection_view(target, kind, seq_len, args, edited)
        if patch is not None:
            view[:, span, target.heads] = patch
        rows[key] = view[:, span, target.heads].clone()
        return edited
    return hook


def _prefill(model: Any, ids: torch.Tensor, targets: list[_Target], span: slice,
             patches: Rows | None = None) -> tuple[Any, Rows]:
    rows: Rows = {}
    with ExitStack() as stack:
        for t in targets:
            module: Any = t.mixer.module
            for kind, proj in (("K", getattr(module, "k_norm", None) or module.k_proj), ("V", module.v_proj)):
                handle = proj.register_forward_hook(_projection(t, kind, ids.shape[1], span, rows, patches))
                stack.callback(handle.remove)
        keep = logits_keep_kwarg(model)
        cache = model(input_ids=ids, use_cache=True, **({keep: 1} if keep else {})).past_key_values
    if cache is None or len(rows) != 2 * len(targets):
        raise MemorySurgeryError("The model did not expose all requested projections and cache states")
    # Reject legacy or incomplete caches before passing them back into decode.
    for target in targets:
        _attention_rows(cache, target, span, "K")
    return cache, rows


def _query_hooks(stack: ExitStack, target: _Target, seq_len: int, queries: dict[int, torch.Tensor]) -> None:
    """Capture the first forward's final query, including Q normalization and partial RoPE."""
    module: Any = target.mixer.module
    mix = target.mixer
    positions: Any = None

    def before(_module: Any, args: Any, kwargs: Any) -> None:
        nonlocal positions
        positions = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)

    def capture(_module: Any, args: tuple[Any, ...], out: torch.Tensor) -> None:
        if target.layer in queries:
            return
        q = _projection_view(target, "Q", seq_len, args, out)[0, -1]
        if not (isinstance(positions, tuple) and len(positions) == 2
                and all(isinstance(x, torch.Tensor) and x.ndim >= 2 and x.numel() for x in positions)):
            raise MemorySurgeryError("Attention does not expose rotary position embeddings")
        cos, sin = (x.reshape(-1, x.shape[-1])[-1] for x in positions)
        width = cos.shape[-1]
        if sin.shape != cos.shape or width > mix.head_dim or width % 2:
            raise MemorySurgeryError("Unexpected rotary position embedding width")
        rotated = q[:, :width]
        left, right = rotated.chunk(2, dim=-1)
        q = torch.cat((rotated * cos + torch.cat((-right, left), -1) * sin, q[:, width:]), -1)
        queries[target.layer] = q.float().clone()

    stack.callback(module.register_forward_pre_hook(before, with_kwargs=True).remove)
    point = getattr(module, "q_norm", None) or module.q_proj
    stack.callback(point.register_forward_hook(capture).remove)


def _attention_rows(cache: Any, target: _Target, span: slice, kind: str) -> torch.Tensor:
    layers = getattr(cache, "layers", None)
    if layers is None or target.layer >= len(layers):
        raise MemorySurgeryError("The model did not expose the requested attention cache layer")
    layer = layers[target.layer]
    values = getattr(layer, "keys" if kind == "K" else "values", None)
    expected = (1, target.mixer.n_kv_heads, span.stop, target.mixer.head_dim)
    if not isinstance(values, torch.Tensor) or values.shape != expected:
        raise MemorySurgeryError("The selected span requires an uncompressed attention cache")
    return values[0, :, span]


def _copy_delta(dst: Any, src: Any, target: _Target, kind: str) -> None:
    """Copy selected key groups, including their associated value heads and Q/K conv channels."""
    getter = "get_" + kind + "_state"
    read = getattr(src, getter, None)
    if read is None:
        raise MemorySurgeryError(f"Missing DeltaNet {kind} cache")
    a, b = getattr(dst, getter)(target.layer), read(target.layer)
    if a is None or b is None or a.shape != b.shape:
        raise MemorySurgeryError(f"Incompatible DeltaNet {kind} state")
    mix = target.mixer
    if len(target.heads) == mix.n_kv_heads:
        a.copy_(b)
        return
    values = [h for h in range(mix.n_heads) if mix.kv_head(h) in target.heads]
    if kind == "recurrent" and a.shape[1] == mix.n_heads:
        a[:, values] = b[:, values]
    elif kind == "conv" and a.shape[1] == 2 * mix.query_width + mix.width:
        for offset, dim, heads in ((0, mix.key_dim, target.heads), (mix.query_width, mix.key_dim, target.heads),
                                   (2 * mix.query_width, mix.head_dim, values)):
            for h in heads:
                section = slice(offset + h * dim, offset + (h + 1) * dim)
                a[:, section] = b[:, section]
    else:
        raise MemorySurgeryError(f"Unrecognized DeltaNet {kind} head layout")


def _errors(targets: list[_Target], queries: dict[int, torch.Tensor], span: slice,
            state: tuple[Any, Rows], donor: tuple[Any, Rows]) -> tuple[float | None, float | None]:
    """P(q_recipient · (K_arm − K_donor)) over the m selected columns per query head."""
    isotropic, projected = [], []
    for target in targets:
        mix, layer = target.mixer, target.layer
        isotropic.append((state[1][layer, "K"].float() - donor[1][layer, "K"].float()).flatten())
        heads = [h for h in range(mix.n_heads) if mix.kv_head(h) in target.heads]
        groups = [mix.kv_head(h) for h in heads]
        keys = _attention_rows(state[0], target, span, "K")[groups].float()
        reference = _attention_rows(donor[0], target, span, "K")[groups].float()
        scale = getattr(mix.module, "scaling", mix.head_dim ** -0.5)
        diff = ((keys - reference) * queries[layer][heads, None]).sum(-1) * scale
        projected.append((diff - diff.mean(-1, keepdim=True)).flatten())
    if not targets:
        return None, None
    return float(torch.cat(isotropic).square().mean()), float(torch.cat(projected).square().mean())


def _continue(host: Any, model: Any, cache: Any, tail: torch.Tensor, offset: int, count: int,
              targets: list[_Target], queries: dict[int, torch.Tensor]) -> tuple[list[int], torch.Tensor]:
    logits: list[torch.Tensor] = []

    def record(_module: Any, _args: Any, out: Any) -> None:
        logits.append(out.logits[0, -1].float().clone())

    with ExitStack() as stack:
        for t in targets:
            _query_hooks(stack, t, tail.shape[1], queries)
        stack.callback(model.register_forward_hook(record).remove)
        ids = generate_steered(model, host.tokenizer, tail, GenerationConfig(max_new_tokens=count, temperature=0),
                               GenerationState(), past_key_values=copy.deepcopy(cache),
                               cache_position_offset=offset, steering_active=False, traits=host.chat_traits)
    if any(t.layer not in queries for t in targets):
        raise MemorySurgeryError("Decision query was not captured")
    return ids, torch.stack(logits)


@torch.inference_mode()
def run_state_transplant(host: Any, donor_input: TokenInput, recipient_input: TokenInput,
                         spec: StateTransplantSpec, *, decision_cue_token: int | str | None = None,
                         max_new_tokens: int = 16) -> TransplantResult:
    """Cross the prefix states, then greedily decode each arm from the recipient suffix.

    Pre-write masking edits the live projections, so later layers recompute.
    Post-write masking edits the completed cache. Recurrence is a boundary
    state: pre-write masking feeds recipient history before the donor span,
    post-write imports the donor's entire state at the boundary.
    """
    with host.memory_scope() as (model, _):
        try:
            attention, delta = _targets(model_anatomy(model), spec)
        except UnsupportedBlockError as exc:
            raise MemorySurgeryError(str(exc)) from exc
        left, right = token_ids(host, donor_input), token_ids(host, recipient_input)
        if decision_cue_token is not None:
            if type(decision_cue_token) is int:
                cue = token_ids(host, [decision_cue_token])
            elif isinstance(decision_cue_token, str):
                cue = token_ids(host, decision_cue_token)
            else:
                raise MemorySurgeryError("Decision cue must be a token ID or text")
            if cue.numel() != 1:
                raise MemorySurgeryError("Decision cue must encode as exactly one token")
            left, right = torch.cat((left, cue), 1), torch.cat((right, cue), 1)
        limit = min(left.numel(), right.numel()) - 1
        start, stop = spec.span if spec.span is not None else (0, limit)
        end = stop + spec.followers
        if not 0 <= start < stop <= end <= limit or max_new_tokens < 1:
            raise MemorySurgeryError("Span and followers must precede the final query and decode at least one token")
        span = slice(start, end)
        donor = _prefill(model, left[:, :end], attention, span)
        recipient = _prefill(model, right[:, :end], attention, span)
        recurrent_source = donor[0]
        if delta and spec.write_mask_before and start:
            history = torch.cat((right[:, :start], left[:, span]), 1)
            recurrent_source, _ = _prefill(model, history, [], span)
        queries: dict[int, torch.Tensor] = {}

        def decode(cache: Any, ids: torch.Tensor, capture: bool = False):
            return _continue(host, model, cache, ids[:, end:], end, max_new_tokens,
                             attention if capture else [], queries)

        base_tokens, baseline = decode(recipient[0], right, True)
        _, reference = decode(donor[0], left)
        positive = int(reference[0].argmax())
        negative = next(int(i) for i in baseline[0].topk(2).indices if i != positive)

        def margin(logits: torch.Tensor) -> float:
            return float(logits[0, positive] - logits[0, negative])

        base_metrics = _errors(attention, queries, span, recipient, donor)
        base_error = base_metrics[1]
        arms: dict[str, TransplantArm] = {}
        factorial = spec.component == "factorial"
        modes = ["S_00", "S_10", "S_01", "S_11"] if factorial else ["S_00", spec.component]
        for name in modes:
            swap_kv = name in ("S_10", "S_11", "pre_rope_K", "V", "full_KV")
            swap_delta = name in ("S_01", "S_11", "deltanet_recurrent", "deltanet_conv")
            kinds = {"pre_rope_K": ("K",), "V": ("V",)}.get(name, ("K", "V"))
            cache, rows = recipient
            if swap_kv and spec.write_mask_before and not factorial:
                patches = {key: value for key, value in donor[1].items() if key[1] in kinds}
                cache, rows = _prefill(model, right[:, :end], attention, span, patches)
            elif swap_kv or swap_delta:
                # Factorial arms must hold *all* other boundary states fixed.
                # A live K/V write here would contaminate downstream recurrence.
                cache, rows = copy.deepcopy(cache), dict(rows)
                if swap_kv:
                    for t in attention:
                        for kind in kinds:
                            dst = _attention_rows(cache, t, span, kind)
                            dst[t.heads] = _attention_rows(donor[0], t, span, kind)[t.heads]
                            rows[t.layer, kind] = donor[1][t.layer, kind]
                if swap_delta:
                    for t in delta:
                        for kind in ("recurrent", "conv"):
                            if factorial or name == f"deltanet_{kind}":
                                _copy_delta(cache, recurrent_source, t, kind)
            if name == "S_00":
                mse, error = base_metrics
                tokens, logits = base_tokens, baseline
            else:
                mse, error = _errors(attention, queries, span, (cache, rows), donor)
                tokens, logits = decode(cache, right)
            common = min(len(reference), len(logits))
            arms[name] = TransplantArm(
                token_ids=tokens, text=host.tokenizer.decode(tokens),
                logit_margin=margin(logits), margin_delta=margin(logits) - margin(baseline),
                max_abs_logit_diff=float((logits[:common] - reference[:common]).abs().max()),
                k_mse=mse, projected_mse=error,
                projected_recovery=1 - error / base_error if base_error and error is not None else None,
            )
        return TransplantResult(query_position=right.numel() - 1, query_token_id=int(right[0, -1]),
                                span=[start, end], margin_tokens=[positive, negative], arms=arms)
