"""Live projection edits and crossed attention / DeltaNet cache experiments.

Spans are zero-based and half-open. The boundary after the followers must
precede the deciding query. A literal cue is appended as a separate token,
never merged by re-tokenizing the prompt. All arms use the same split.
"""
from __future__ import annotations

import copy
import math
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, get_args

import numpy as np
import torch
from typing_extensions import TypedDict

from drowse.backends.mlx_backend import ModuleWrapper
from drowse.errors import DrowseError, MemorySurgeryError, UnsupportedBlockError
from drowse.generation.decode import GenerationConfig, GenerationState, generate_steered, sampler_candidates
from drowse.memory.lineage import TokenInput, token_ids
from drowse.model.anatomy import Anatomy, Mixer, model_anatomy
from drowse.model.chat import logits_keep_kwarg

Component = Literal["pre_rope_K", "V", "full_KV", "deltanet_recurrent", "deltanet_conv", "factorial"]


@dataclass(frozen=True)
class StateTransplantSpec:
    """Select pre_rope_K, V or full_KV for attention, deltanet_recurrent or
    deltanet_conv for one DeltaNet state, or factorial to cross both families.

    ``followers`` extends the half-open span's stop before the final query.
    With ``write_mask_before``, patch live attention projections and build
    DeltaNet state from recipient history followed by the donor span. Otherwise
    copy completed cache entries and use donor history for DeltaNet. Factorial
    attention swaps always use the completed cache to isolate recurrence.
    """

    component: Component = "full_KV"
    layers: tuple[int, ...] | None = None
    kv_heads: tuple[int, ...] | None = None
    span: tuple[int, int] | None = None
    followers: int = 0
    write_mask_before: bool = True


class TransplantArm(TypedDict):
    """Greedy continuation and first-step margin change relative to S_00.

    ``projected_mse`` averages squared, scaled recipient-query projections of
    cached key differences from the donor, centered over positions per head.
    ``projected_recovery`` is 1 - projected_mse / S_00 projected_mse, or
    ``None`` for zero baseline error or unavailable attention measurements.
    """

    token_ids: list[int]
    text: str
    logit_margin: float
    margin_delta: float
    max_abs_logit_diff: float
    k_mse: float | None
    projected_mse: float | None
    projected_recovery: float | None


class TransplantResult(TypedDict):
    """Shared query, extended span, margin token pair and named transplant arms.

    S_00 is the untouched recipient. A single swap uses its component name.
    Factorial S_10 swaps attention KV, S_01 swaps both DeltaNet states and
    S_11 swaps both families.
    """

    query_position: int
    query_token_id: int
    span: list[int]
    margin_tokens: list[int]
    arms: dict[str, TransplantArm]


@dataclass(frozen=True)
class _MLXMixer:
    module: Any
    n_heads: int
    n_kv_heads: int
    head_dim: int
    scale: float
    mx: Any

    def kv_head(self, head: int) -> int:
        return head // (self.n_heads // self.n_kv_heads)


@dataclass
class _Target:
    layer: int
    mixer: Mixer | _MLXMixer
    heads: list[int]

    @property
    def all_heads(self) -> bool:
        return self.heads == list(range(self.mixer.n_kv_heads))

    def tensor(self, value: Any) -> torch.Tensor:
        if isinstance(self.mixer, _MLXMixer):
            return _mlx_tensor(self.mixer.mx, value)
        return value.float()


def _indices(selected: object, count: int, label: str) -> list[int]:
    if selected is None:
        return list(range(count))
    if (not isinstance(selected, (tuple, list)) or not selected
            or any(type(i) is not int or not 0 <= i < count for i in selected)
            or len(set(selected)) != len(selected)):
        raise MemorySurgeryError(f"Select unique {label} indices in [0, {count})")
    return list(selected)


def _targets(anatomy: Anatomy, spec: StateTransplantSpec) -> tuple[list[_Target], list[_Target]]:
    if spec.component not in get_args(Component):
        raise MemorySurgeryError("Unknown transplant component")
    recurrent = spec.component.startswith("deltanet")
    attention: list[_Target] = []
    delta: list[_Target] = []
    for index in _indices(spec.layers, anatomy.n_layers, "decoder layer"):
        mix = anatomy.layers[index].mixer
        if spec.component != "factorial" and mix.deltanet != recurrent:
            if spec.layers is not None:
                raise MemorySurgeryError(f"Layer {index} cannot supply {spec.component}")
            continue
        heads = _indices(spec.kv_heads, mix.n_kv_heads, "KV head")
        if mix.n_kv_heads <= 0 or mix.n_heads % mix.n_kv_heads or mix.head_dim <= 0:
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
Rows = dict[tuple[int, str], Any]  # Backend-native arrays, [1, span, selected heads, dim].


def _mlx_targets(backend: Any, spec: StateTransplantSpec) -> list[_Target]:
    if spec.component not in ("pre_rope_K", "V", "full_KV"):
        raise MemorySurgeryError("MLX live surgery supports attention K/V components only")
    if backend.kv_policy is not None:
        raise MemorySurgeryError("The selected span requires an uncompressed attention cache")
    targets = []
    for i in _indices(spec.layers, len(backend.layers), "decoder layer"):
        attn = getattr(backend.layers[i], "self_attn", None)
        if attn is None:
            if spec.layers is not None:
                raise MemorySurgeryError(f"Layer {i} cannot supply {spec.component}")
            continue
        n, kv = getattr(attn, "n_heads", None), getattr(attn, "n_kv_heads", None)
        if (type(n) is not int or type(kv) is not int or n <= 0 or kv <= 0 or n % kv
                or not all(callable(getattr(attn, p, None)) for p in ("k_proj", "v_proj", "q_proj", "rope"))):
            raise MemorySurgeryError(f"Unsupported MLX attention layout on layer {i}")
        scale = float(attn.scale)
        if not math.isfinite(scale) or scale <= 0:
            raise MemorySurgeryError(f"Invalid attention scale on layer {i}")
        dim = getattr(attn, "head_dim", None)
        if dim is None:
            for name, divisor in (("k_norm", 1), ("v_proj", kv), ("k_proj", kv)):
                weight = getattr(getattr(attn, name, None), "weight", None)
                if weight is not None and weight.shape[0] % divisor == 0:
                    dim = int(weight.shape[0]) // divisor
                    break
            else:
                dim = round(1 / scale**2)
        if type(dim) is not int or dim <= 0:
            raise MemorySurgeryError(f"Invalid attention head width on layer {i}")
        mix = _MLXMixer(attn, n, kv, dim, scale, backend.mx)
        targets.append(_Target(i, mix, _indices(spec.kv_heads, kv, "KV head")))
    if not targets:
        raise MemorySurgeryError("Select at least one attention layer")
    return targets


def _mlx_tensor(mx: Any, array: Any) -> torch.Tensor:
    return torch.from_numpy(np.array(array.astype(mx.float32), copy=True))


def _mlx_buffer(cache: Any, target: _Target, span: slice, kind: str) -> Any:
    """mlx-lm allocates capacity in blocks. Only the prefix through offset is live."""
    layer = cache.layers[target.layer]
    values = layer.keys if kind == "K" else layer.values
    shape = getattr(values, "shape", ())
    if (len(shape) != 4 or shape[:2] != (1, target.mixer.n_kv_heads) or shape[3] != target.mixer.head_dim
            or shape[2] < span.stop or getattr(layer, "offset", None) != span.stop):
        raise MemorySurgeryError("The selected span requires an uncompressed attention cache")
    return values


def _mlx_wrap(stack: ExitStack, target: _Target, kind: str, length: int, apply: Any) -> None:
    """Observe normalized Q/K when present, otherwise reshape the linear output."""
    mix = target.mixer
    assert isinstance(mix, _MLXMixer)
    attn: Any = mix.module
    proj = kind.lower() + "_proj"
    norm = kind.lower() + "_norm"
    name = norm if kind != "V" and getattr(attn, norm, None) is not None else proj
    heads = mix.n_heads if kind == "Q" else mix.n_kv_heads
    shape = (1, length, heads, mix.head_dim)
    flat = (1, length, heads * mix.head_dim)
    axes = (0, 2, 1, 3)
    projected = None

    def install(attr: str, hook: Any) -> None:
        original = getattr(attn, attr)
        setattr(attn, attr, ModuleWrapper(original, hook))
        stack.callback(setattr, attn, attr, original)

    # MLX does not expose strides. Only square norms need the adapted
    # projection from this forward to distinguish token and head axes.
    if name == norm and length == heads > 1:
        def observe(_x: Any, out: Any) -> Any:
            nonlocal projected
            projected = out
            return out

        install(proj, observe)

    def wrapped(x: Any, out: Any) -> Any:
        if out.shape == flat:
            return apply(out.reshape(shape)).reshape(flat)
        if out.shape == (1, heads, length, mix.head_dim):
            transposed = length != heads
            if length == heads > 1:
                if projected is None or projected.shape != flat or x.shape != shape:
                    raise MemorySurgeryError(f"Ambiguous {kind} projection layout on layer {target.layer}")
                tokens = projected.reshape(shape)
                direct = bool(mix.mx.allclose(x, tokens, rtol=0, atol=0))
                transposed = bool(mix.mx.allclose(x, tokens.transpose(*axes), rtol=0, atol=0))
                if direct == transposed:
                    raise MemorySurgeryError(f"Ambiguous {kind} projection layout on layer {target.layer}")
            if transposed:
                return apply(out.transpose(*axes)).transpose(*axes)
        if out.shape != shape:
            raise MemorySurgeryError(f"Unexpected {kind} projection layout on layer {target.layer}")
        return apply(out)

    install(name, wrapped)


def _mlx_chunk(model: Any, cache: Any, ids: torch.Tensor, offset: int, *, keep: int,
               targets: list[_Target], span: slice | None = None, patches: Rows | None = None,
               queries: dict[int, torch.Tensor] | None = None) -> tuple[Any, Rows]:
    backend = model.backend
    mx = backend.mx
    length = ids.shape[1]
    rows: Rows = {}
    rotated_queries: dict[int, Any] = {}
    with ExitStack() as stack:
        # Wrap the adapted projection, so the donor already includes its LoRA update.
        for adapter in getattr(model, "overlays", ()):
            backend.apply_adapter_overlay(stack, adapter, offset)
        if span is not None and offset + length > span.start:
            start = max(offset, span.start)
            local = slice(start - offset, length)
            source = slice(start - span.start, offset + length - span.start)

            def edit(view: Any, target: _Target, key: tuple[int, str]) -> Any:
                if patches is not None and key in patches:
                    if target.all_heads:
                        view[:, local] = patches[key][:, source]
                    else:
                        for j, head in enumerate(target.heads):
                            view[:, local, head, :] = patches[key][:, source, j, :]
                selected = view[:, local]
                rows[key] = selected if target.all_heads else mx.take(selected, mx.array(target.heads), axis=2)
                return view

            for target in targets:
                for kind in ("K", "V"):
                    hook = partial(edit, target=target, key=(target.layer, kind))
                    _mlx_wrap(stack, target, kind, length, hook)
        if queries is not None:
            def capture(view: Any, target: _Target) -> Any:
                attn: Any = target.mixer.module
                q = view[:, -1:].transpose(0, 2, 1, 3)
                rotated = attn.rope(q, offset=offset + length - 1)
                if rotated.shape != q.shape:
                    raise MemorySurgeryError("Unexpected MLX rotary query layout")
                rotated_queries[target.layer] = rotated[0, :, 0].astype(mx.float32)
                return view

            for target in targets:
                _mlx_wrap(stack, target, "Q", length, partial(capture, target=target))
        result = backend.forward_step(ids.cpu().numpy(), kv_cache=cache, logits_to_keep=keep, eval_cache=True)
        if rows:
            if len(rows) != len(targets) * 2:
                raise MemorySurgeryError("The model did not expose all requested projections")
            mx.eval(*rows.values())
        if queries is not None:
            if len(rotated_queries) != len(targets):
                raise MemorySurgeryError("Decision query was not captured")
            mx.eval(*rotated_queries.values())
            queries.update({i: _mlx_tensor(mx, q) for i, q in rotated_queries.items()})
    return result, rows


def _mlx_prefill(model: Any, ids: torch.Tensor, targets: list[_Target], span: slice,
                 patches: Rows | None) -> tuple[Any, Rows]:
    cache = None
    parts: dict[tuple[int, str], list[Any]] = {}
    for offset in range(0, ids.shape[1], 512):
        step, rows = _mlx_chunk(model, cache, ids[:, offset:offset + 512], offset, keep=0,
                                targets=targets, span=span, patches=patches)
        cache = step.kv_cache
        for key, value in rows.items():
            parts.setdefault(key, []).append(value)
    for t in targets:
        for kind in ("K", "V"):
            _mlx_buffer(cache, t, span, kind)
            if sum(part.shape[1] for part in parts.get((t.layer, kind), [])) != span.stop - span.start:
                raise MemorySurgeryError("Incomplete MLX projection capture")
    return cache, {key: model.backend.mx.concatenate(values, axis=1) for key, values in parts.items()}


def _mlx_continue(host: Any, model: Any, cache: Any, tail: torch.Tensor, offset: int, count: int,
                  targets: list[_Target], queries: dict[int, torch.Tensor]) -> tuple[list[int], torch.Tensor]:
    cache = copy.deepcopy(cache)
    logits, tokens = [], []
    config = GenerationConfig(max_new_tokens=count, temperature=0)
    eos = getattr(getattr(host, "chat_traits", None), "eos_ids", ())
    while tail.shape[1] > 512:
        step, _ = _mlx_chunk(model, cache, tail[:, :512], offset, keep=0, targets=[])
        cache, tail, offset = step.kv_cache, tail[:, 512:], offset + 512
    for i in range(count):
        step, _ = _mlx_chunk(model, cache, tail, offset, keep=1, targets=targets,
                             queries=queries if i == 0 else None)
        cache, offset = step.kv_cache, offset + tail.shape[1]
        row = _mlx_tensor(model.backend.mx, step.logits[0, -1])
        if row.ndim != 1 or len(row) < 2 or not torch.isfinite(row).all():
            raise MemorySurgeryError("Invalid MLX decision logits")
        logits.append(row)
        token, _ = sampler_candidates(row[None], config, 1)
        if int(token) in eos:
            break
        tokens.append(int(token))
        tail = token.view(1, 1)
    return tokens, torch.stack(logits)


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
    if targets and isinstance(targets[0].mixer, _MLXMixer):
        return _mlx_prefill(model, ids, targets, span, patches)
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
    if isinstance(target.mixer, _MLXMixer):
        return target.tensor(_mlx_buffer(cache, target, span, kind)[0, :, span])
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
    assert isinstance(mix, Mixer)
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
        key_diff = target.tensor(state[1][layer, "K"]) - target.tensor(donor[1][layer, "K"])
        isotropic.append(key_diff.flatten().cpu())
        heads = [h for h in range(mix.n_heads) if mix.kv_head(h) in target.heads]
        groups = [mix.kv_head(h) for h in heads]
        keys = _attention_rows(state[0], target, span, "K")[groups].float()
        reference = _attention_rows(donor[0], target, span, "K")[groups].float()
        scale = mix.scale if isinstance(mix, _MLXMixer) else getattr(mix.module, "scaling", mix.head_dim ** -0.5)
        diff = ((keys - reference) * queries[layer][heads, None]).sum(-1) * scale
        projected.append((diff - diff.mean(-1, keepdim=True)).flatten().cpu())
    if not targets:
        return None, None
    return float(torch.cat(isotropic).square().mean()), float(torch.cat(projected).square().mean())


def _continue(host: Any, model: Any, cache: Any, tail: torch.Tensor, offset: int, count: int,
              targets: list[_Target], queries: dict[int, torch.Tensor]) -> tuple[list[int], torch.Tensor]:
    if getattr(getattr(model, "backend", None), "backend_name", None) == "mlx":
        return _mlx_continue(host, model, cache, tail, offset, count, targets, queries)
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
        backend = getattr(model, "backend", None)
        if backend is not None and getattr(backend, "backend_name", None) == "mlx":
            try:
                targets = _mlx_targets(backend, spec)
                return _run(host, model, donor_input, recipient_input, spec, decision_cue_token, max_new_tokens,
                            targets, [])
            except DrowseError:
                raise
            except (AttributeError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
                raise MemorySurgeryError("Unsupported MLX attention, projection or cache layout") from exc
            finally:
                backend.clear_cache()
        try:
            attention, delta = _targets(model_anatomy(model), spec)
        except UnsupportedBlockError as exc:
            raise MemorySurgeryError(str(exc)) from exc
        return _run(host, model, donor_input, recipient_input, spec, decision_cue_token, max_new_tokens,
                    attention, delta)


def _resolve_cue_and_span(
    host: Any, donor_input: TokenInput, recipient_input: TokenInput, spec: StateTransplantSpec,
    decision_cue_token: int | str | None, max_new_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, slice]:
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
    bounds = spec.span if spec.span is not None else (0, limit)
    if (type(bounds) not in (tuple, list) or len(bounds) != 2
            or any(type(i) is not int for i in bounds) or type(spec.followers) is not int
            or type(max_new_tokens) is not int):
        raise MemorySurgeryError("Span, followers and token count must be integers")
    start, stop = bounds
    end = stop + spec.followers
    if not 0 <= start < stop <= end <= limit or max_new_tokens < 1:
        raise MemorySurgeryError("Span and followers must precede the final query and decode at least one token")
    span = slice(start, end)
    return left, right, span


def _swap_arm_state(
    name: str, spec: StateTransplantSpec, model: Any, right: torch.Tensor, span: slice,
    attention: list[_Target], delta: list[_Target], donor: tuple[Any, Rows],
    recipient: tuple[Any, Rows], recurrent_source: Any,
) -> tuple[Any, Rows]:
    factorial = spec.component == "factorial"
    swap_kv = name in ("S_10", "S_11", "pre_rope_K", "V", "full_KV")
    swap_delta = name in ("S_01", "S_11", "deltanet_recurrent", "deltanet_conv")
    kinds = {"pre_rope_K": ("K",), "V": ("V",)}.get(name, ("K", "V"))
    if swap_kv and spec.write_mask_before and not factorial:
        patches = {key: value for key, value in donor[1].items() if key[1] in kinds}
        return _prefill(model, right[:, :span.stop], attention, span, patches)

    # Factorial arms must hold *all* other boundary states fixed.
    # A live K/V write here would contaminate downstream recurrence.
    cache, rows = copy.deepcopy(recipient[0]), dict(recipient[1])
    if swap_kv:
        for t in attention:
            for kind in kinds:
                if isinstance(t.mixer, _MLXMixer):
                    # Assign on the owning buffer. MLX slices are not writable views.
                    dst = _mlx_buffer(cache, t, span, kind)
                    src = _mlx_buffer(donor[0], t, span, kind)
                    if t.all_heads:
                        dst[:, :, span, :] = src[:, :, span, :]
                    else:
                        for head in t.heads:
                            dst[:, head, span, :] = src[:, head, span, :]
                else:
                    dst = _attention_rows(cache, t, span, kind)
                    dst[t.heads] = _attention_rows(donor[0], t, span, kind)[t.heads]
                rows[t.layer, kind] = donor[1][t.layer, kind]
    if swap_delta:
        for t in delta:
            for kind in ("recurrent", "conv"):
                if factorial or name == f"deltanet_{kind}":
                    _copy_delta(cache, recurrent_source, t, kind)
    return cache, rows


def _run(host: Any, model: Any, donor_input: TokenInput, recipient_input: TokenInput,
         spec: StateTransplantSpec, decision_cue_token: int | str | None, max_new_tokens: int,
         attention: list[_Target], delta: list[_Target]) -> TransplantResult:
    left, right, span = _resolve_cue_and_span(
        host, donor_input, recipient_input, spec, decision_cue_token, max_new_tokens
    )
    start, end = span.start, span.stop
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
        if name == "S_00":
            mse, error = base_metrics
            tokens, logits = base_tokens, baseline
        else:
            state = _swap_arm_state(
                name, spec, model, right, span, attention, delta, donor, recipient, recurrent_source
            )
            mse, error = _errors(attention, queries, span, state, donor)
            tokens, logits = decode(state[0], right)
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
