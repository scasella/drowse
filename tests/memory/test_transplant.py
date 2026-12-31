from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from drowse.backends.mlx_backend import MLXBackend, MLXLoRA
from drowse.errors import MemorySurgeryError, UnsupportedBlockError
from drowse.memory.transplant import Component, StateTransplantSpec, _prefill, _targets, run_state_transplant
from drowse.model.anatomy import model_anatomy
from drowse.model.chat import ChatTraits
from drowse.session.session import DrowseSession
from tests.generation.test_prefix_cache import _model, _PlainTokenizer
from tests.support.tiny_models import tiny_model, write_tiny_checkpoint


@pytest.mark.parametrize("family", ["gemma3_text", "qwen3"])
@pytest.mark.parametrize(("prefix_len", "tail_len"), [(2, 4), (3, 1)])
@torch.no_grad()
def test_normalized_key_and_query_layouts(tmp_path: Path, family: str, prefix_len: int, tail_len: int) -> None:
    """Exercise square K (T=2) and Q (T=4) as well as unequal axes."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    path = write_tiny_checkpoint(tmp_path / family, family)
    with DrowseSession.from_pretrained(str(path), device="cpu", probes=[]) as session:
        model: Any = session.model
        donor = [5, 6, 7][:prefix_len]
        recipient = [10, 11, 12][:prefix_len]
        tail = [13, 14, 15, 16][:tail_len]
        spec = StateTransplantSpec("pre_rope_K", layers=(0,), kv_heads=(1,), span=(0, prefix_len))
        arms = run_state_transplant(session, donor + tail, recipient + tail, spec, max_new_tokens=2)["arms"]
        assert arms["pre_rope_K"]["projected_recovery"] == 1

        # Compare the actual rotated cache to clean forwards, including the untouched head.
        targets, _ = _targets(model_anatomy(model), spec)
        span = slice(0, prefix_len)
        _, patches = _prefill(model, torch.tensor([donor]), targets, span)
        edited, _ = _prefill(model, torch.tensor([recipient]), targets, span, {(0, "K"): patches[0, "K"]})
        ids = torch.tensor([donor + tail, recipient + tail])
        clean = model(input_ids=ids, use_cache=True).past_key_values.layers[0].keys[:, :, span]
        torch.testing.assert_close(edited.layers[0].keys[0, 0], clean[1, 0])
        torch.testing.assert_close(edited.layers[0].keys[0, 1], clean[0, 1])

        # Calculate the deciding query from the whole recipient, without the surgery hooks.
        decoder = model.model
        layer = decoder.layers[0]
        attn = layer.self_attn
        x = layer.input_layernorm(decoder.embed_tokens(ids[1:]))
        q = attn.q_norm(attn.q_proj(x).view(1, ids.shape[1], 4, 8)).transpose(1, 2)
        positions = torch.arange(ids.shape[1]).unsqueeze(0)
        extra = (attn.layer_type,) if family == "gemma3_text" else ()
        q, _ = apply_rotary_pos_emb(q, q, *decoder.rotary_emb(x, positions, *extra))
        scores = (q[0, 2:, -1] @ (clean[1, 1] - clean[0, 1]).T) * attn.scaling
        expected = (scores - scores.mean(-1, keepdim=True)).square().mean()
        assert arms["S_00"]["projected_mse"] == pytest.approx(float(expected), rel=1e-5)


@torch.no_grad()
def test_refuse_ambiguous_square_norm_layout() -> None:
    model = tiny_model("qwen3")
    targets, _ = _targets(model_anatomy(model), StateTransplantSpec(layers=(0,)))

    def keyword_only(_module: Any, args: Any, _kwargs: Any) -> Any:
        return (), {"hidden_states": args[0]}

    norm = model.model.layers[0].self_attn.k_norm
    with norm.register_forward_pre_hook(keyword_only, with_kwargs=True), pytest.raises(MemorySurgeryError, match="Ambiguous"):
        _prefill(model, torch.tensor([[5, 6]]), targets, slice(0, 2))


def test_boolean_decision_cue_is_not_a_token(tiny_session: Any) -> None:
    with pytest.raises(MemorySurgeryError, match="Decision cue"):
        run_state_transplant(tiny_session, [1, 2], [3, 4], StateTransplantSpec(), decision_cue_token=True)


@pytest.mark.parametrize("cache", [(), SimpleNamespace(layers=[])])
def test_refuse_legacy_or_missing_cache_layers(tiny_session: Any, cache: Any) -> None:
    def replace_cache(_module: Any, _args: Any, output: Any) -> None:
        output.past_key_values = cache

    with tiny_session.model.register_forward_hook(replace_cache), pytest.raises(MemorySurgeryError) as exc:
        run_state_transplant(tiny_session, [1, 2], [3, 4], StateTransplantSpec())
    assert exc.value.user_message()[0] == 422


@pytest.mark.parametrize("positions", [(torch.ones(2),), (None, None), (torch.ones(1), torch.ones(1)), torch.ones(2)])
def test_refuse_invalid_rotary_arguments(tiny_session: Any, positions: Any) -> None:
    def replace_positions(_module: Any, _args: Any, kwargs: Any) -> None:
        if kwargs["position_embeddings"][0].shape[1] == 1:
            kwargs["position_embeddings"] = positions

    attn = tiny_session.model.model.layers[0].self_attn
    with attn.register_forward_pre_hook(replace_positions, with_kwargs=True), pytest.raises(MemorySurgeryError) as exc:
        run_state_transplant(tiny_session, [1, 2, 3], [4, 5, 6], StateTransplantSpec())
    assert exc.value.user_message()[0] == 422


@pytest.mark.parametrize("before", [True, False])
def test_full_kv_and_literal_query(tiny_session: Any, before: bool) -> None:
    result = run_state_transplant(tiny_session, [10, 11, 12], [20, 21, 22],
        StateTransplantSpec(span=(0, 1), followers=2, write_mask_before=before),
        decision_cue_token=17, max_new_tokens=4)
    assert (result["query_position"], result["query_token_id"]) == (3, 17)
    assert result["arms"]["S_00"]["max_abs_logit_diff"] > 1e-4
    edited = result["arms"]["full_KV"]
    assert edited["max_abs_logit_diff"] <= 1e-4
    assert edited["projected_recovery"] == 1 and edited["k_mse"] == 0


@pytest.mark.parametrize(("component", "kind"), [("pre_rope_K", "K"), ("V", "V")])
@torch.inference_mode()
def test_only_selected_projection_changes(tiny_session: Any, component: Component, kind: str) -> None:
    model = tiny_session.model
    before = [p.clone() for p in model.parameters()]
    spec = StateTransplantSpec(component=component, layers=(1,), kv_heads=(1,), span=(1, 3))
    result = run_state_transplant(tiny_session, [1, 2, 3, 4], [1, 6, 7, 4], spec, max_new_tokens=2)
    assert result["query_position"] == 3 and result["query_token_id"] == 4
    assert result["arms"][component]["projected_recovery"] == (1 if kind == "K" else 0)
    targets, _ = _targets(model_anatomy(model), spec)
    span = slice(1, 3)
    ids = torch.tensor([[1, 6, 7]])
    _, donor = _prefill(model, torch.tensor([[1, 2, 3]]), targets, span)
    base, _ = _prefill(model, ids, targets, span)
    edit, _ = _prefill(model, ids, targets, span, {(1, kind): donor[1, kind]})
    for layer in (0, 1):
        for attr, label in (("keys", "K"), ("values", "V")):
            changed = (getattr(edit.layers[layer], attr) != getattr(base.layers[layer], attr)).any(-1)
            expected = torch.zeros_like(changed)
            if layer == 1 and label == kind:
                expected[:, 1, span] = True
            assert torch.equal(changed, expected)
    assert all(torch.equal(p, b) for p, b in zip(model.parameters(), before, strict=True))


@pytest.mark.parametrize("spec", [StateTransplantSpec("deltanet_recurrent"), StateTransplantSpec("factorial"),
                                  StateTransplantSpec(layers=(9,)), StateTransplantSpec(kv_heads=(2,))])
def test_refuse_invalid(tiny_session: Any, spec: StateTransplantSpec) -> None:
    with pytest.raises(MemorySurgeryError) as exc:
        run_state_transplant(tiny_session, "hello", "world", spec)
    assert exc.value.user_message()[0] == 422


def test_real_hybrid_factorial() -> None:
    model = _model("qwen3_next")
    tokenizer: Any = _PlainTokenizer()
    tokenizer.decode = lambda ids: str(ids)
    host = SimpleNamespace(model=model, tokenizer=tokenizer, device="cpu", chat_traits=ChatTraits(tokenizer, model),
                           memory_scope=lambda: nullcontext((model, None)))
    arms = run_state_transplant(host, [7, 8, 9], [2, 4, 9], StateTransplantSpec("factorial"),
                                max_new_tokens=2)["arms"]
    assert set(arms) == {"S_00", "S_10", "S_01", "S_11"}
    assert arms["S_11"]["max_abs_logit_diff"] < 1e-4
    assert all(arms[k]["max_abs_logit_diff"] > 1e-5 for k in ("S_00", "S_10", "S_01"))


@torch.inference_mode()
def test_projected_error_matches_literal_query_oracle(tiny_session: Any) -> None:
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    model = tiny_session.model
    spec = StateTransplantSpec("pre_rope_K", layers=(0,), kv_heads=(1,), span=(0, 3))
    result = run_state_transplant(tiny_session, [5, 6, 7, 8], [9, 10, 11, 8], spec,
                                  decision_cue_token=17, max_new_tokens=1)
    # Independently compute the first layer's Q/K on whole prompts, without hooks.
    ids = torch.tensor([[5, 6, 7, 8, 17], [9, 10, 11, 8, 17]])
    layer = model.model.layers[0]
    x = layer.input_layernorm(model.model.embed_tokens(ids))
    q = layer.self_attn.q_proj(x).reshape(2, 5, 4, 8).transpose(1, 2)
    k = layer.self_attn.k_proj(x).reshape(2, 5, 2, 8).transpose(1, 2)
    pos = model.model.rotary_emb(x, torch.arange(5).unsqueeze(0))
    q, k = apply_rotary_pos_emb(q, k, *pos)
    logits = q[1, 2:] @ (k[1, 1, :3] - k[0, 1, :3]).T / 8 ** 0.5
    errors = (logits - logits.mean(-1, keepdim=True)).square().mean((0, 2))
    observed = result["arms"]["S_00"]["projected_mse"]
    assert observed == pytest.approx(float(errors[-1]), rel=1e-5)
    assert observed != pytest.approx(float(errors[-2]), rel=1e-5)


@pytest.mark.parametrize("component", ["deltanet_conv", "deltanet_recurrent"])
def test_recurrent_components(component: Component) -> None:
    model = _model("qwen3_next")
    tokenizer: Any = _PlainTokenizer()
    tokenizer.decode = lambda ids: str(ids)
    host = SimpleNamespace(model=model, tokenizer=tokenizer, device="cpu", chat_traits=ChatTraits(tokenizer, model),
                           memory_scope=lambda: nullcontext((model, None)))
    spec = StateTransplantSpec(component, layers=(0,), kv_heads=(1,), span=(1, 3))
    arms = run_state_transplant(host, [7, 8, 9, 6], [7, 4, 3, 6], spec, max_new_tokens=1)["arms"]
    assert arms[component]["margin_delta"] != 0
    assert arms[component]["projected_mse"] is None


@pytest.mark.parametrize("model", [object(), torch.nn.Module()])
def test_missing_embedding_is_typed(model: Any) -> None:
    from drowse.model.blocks import model_spec

    for discover in (model_anatomy, model_spec):
        with pytest.raises(UnsupportedBlockError) as exc:
            discover(model)
        assert exc.value.user_message()[0] == 422


class _Norm:
    weight = np.array([1.5, 0.75], dtype=np.float32)

    def __call__(self, x: Any) -> Any:
        return self.weight * x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5)


class _Projection:
    def __init__(self, heads: int, shift: int) -> None:
        self.weight = np.arange(1, 2 * heads + 1, dtype=np.float32)[:, None]
        self.shift = shift

    def __call__(self, x: Any) -> Any:
        return (x + self.shift) @ self.weight.T + self.weight[::-1, 0]


def _rotate(x: Any, *, offset: int) -> Any:
    angles = np.arange(offset, offset + x.shape[2], dtype=np.float32)[:, None] * 0.13
    return x * np.cos(angles) + x[..., ::-1] * np.array([-1, 1], dtype=np.float32) * np.sin(angles)


class _NativeDecoder:
    """NumPy stand-in with mlx-lm layouts, GQA, spare KV capacity and real rotary offsets."""

    backend_name = "mlx"
    kv_policy: Any = None
    mx = SimpleNamespace(array=np.array, take=np.take, concatenate=np.concatenate, float32=np.float32,
                         allclose=np.allclose, eval=lambda *a: None)
    apply_adapter_overlay = MLXBackend.apply_adapter_overlay
    _overlay = MLXBackend._overlay

    def __init__(self, normalized: bool, boundary: int, *, post_transpose: bool = False) -> None:
        self.post_transpose = post_transpose
        attn = SimpleNamespace(n_heads=4, n_kv_heads=2, scale=0.37, rope=_rotate,
                               k_proj=_Projection(2, 1), v_proj=_Projection(2, 2), q_proj=_Projection(4, 3))
        if normalized:
            attn.k_norm, attn.q_norm = _Norm(), _Norm()
        self.layers = [SimpleNamespace(self_attn=attn)]
        self.boundary = boundary
        self.clears = 0
        self.calls: list[tuple[int, int, int]] = []
        self.snapshots: list[tuple[Any, Any]] = []
        self.writes: list[tuple[Any, Any]] = []
        self.logits: list[Any] = []

    def clear_cache(self) -> None:
        self.clears += 1

    def forward_step(self, ids: Any, *, kv_cache: Any, logits_to_keep: int, eval_cache: bool) -> Any:
        length = ids.shape[1]
        assert eval_cache and 1 <= length <= 512
        if kv_cache is None:
            blank = np.zeros((1, 2, 2048, 2), dtype=np.float32)
            kv_cache = SimpleNamespace(layers=[SimpleNamespace(keys=blank, values=blank.copy(), offset=0)])
        state = kv_cache.layers[0]
        start = state.offset
        self.calls.append((start, length, logits_to_keep))
        if start == self.boundary:
            self.snapshots.append((state.keys[:, :, :start].copy(), state.values[:, :, :start].copy()))
        attn = self.layers[0].self_attn
        x = ids[..., None].astype(np.float32)
        q = attn.q_proj(x).reshape(1, length, 4, 2)
        k = attn.k_proj(x).reshape(1, length, 2, 2)
        v = attn.v_proj(x).reshape(1, length, 2, 2)
        if self.post_transpose:
            q, k = attn.q_norm(q.transpose(0, 2, 1, 3)), attn.k_norm(k.transpose(0, 2, 1, 3))
        elif hasattr(attn, "q_norm"):
            q, k = attn.q_norm(q), attn.k_norm(k)
        if not self.post_transpose:
            q, k = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3)
        q = attn.rope(q, offset=start)
        k = attn.rope(k, offset=start)
        state.offset += length
        state.keys[:, :, start:state.offset] = k
        state.values[:, :, start:state.offset] = v.transpose(0, 2, 1, 3)
        if state.offset == self.boundary:
            self.writes.append((state.keys[:, :, :state.offset].copy(), state.values[:, :, :state.offset].copy()))
        logits = None
        if logits_to_keep:
            assert logits_to_keep == 1
            scores = (q[0, :, -1, None] * state.keys[0, :, :state.offset].repeat(2, axis=0)).sum(-1) * float(attn.scale)
            output = (scores[..., None] * state.values[0, :, :state.offset].repeat(2, axis=0)).mean(1)
            logits = output.reshape(1, 1, -1)
            self.logits.append(logits[0, 0])
        return SimpleNamespace(kv_cache=kv_cache, logits=logits)


def _native_host(backend: _NativeDecoder) -> Any:
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=256), backend=backend)
    tokenizer = SimpleNamespace(decode=str, encode=lambda text, **kwargs: list(text.encode()))
    return SimpleNamespace(model=model, tokenizer=tokenizer, device="cpu", memory_scope=lambda: nullcontext((model, None)))


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma3"])
@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("component", ["pre_rope_K", "V", "full_KV"])
@pytest.mark.parametrize("start,end,tail", [(1, 5, 0), (510, 514, 513), (0, 2, 3)])
def test_native_transplant(family: str, before: bool, component: Component, start: int, end: int, tail: int) -> None:
    # The final case has square K (two prefix tokens) and Q (four tokens including the cue).
    normalized = family != "llama"
    backend = _NativeDecoder(normalized, end, post_transpose=family == "gemma3")
    attn = backend.layers[0].self_attn
    original = vars(attn).copy()
    left = [5] * start + [1, 5, 2, 6][:end - start] + [4] * tail
    right = [9] * start + [8, 3, 7, 4][:end - start] + [4] * tail
    spec = StateTransplantSpec(component, (0,), (1,), (start, end - 1), 1, before)
    result = run_state_transplant(_native_host(backend), left, right, spec, decision_cue_token="!", max_new_tokens=2)
    assert backend.clears == 1 and vars(attn) == original
    assert result["span"] == [start, end] and result["query_token_id"] == 33
    assert result["query_position"] == end + tail
    assert all(keep == int(offset + length >= end + tail + 1) for offset, length, keep in backend.calls)
    assert len(backend.writes) == (3 if before else 2)
    base, donor, edited = backend.snapshots
    for index, unchanged in enumerate(("V", "pre_rope_K")):
        expected = base[index].copy()
        if component != unchanged:
            expected[:, 1, start:end] = donor[index][:, 1, start:end]
        np.testing.assert_array_equal(edited[index], expected)
        if before:
            np.testing.assert_array_equal(backend.writes[-1][index], expected)

    def keys(ids: list[int]) -> Any:
        raw = attn.k_proj(np.array(ids[start:end], dtype=np.float32)[:, None])[:, 2:]
        return attn.k_norm(raw) if normalized else raw

    q = attn.q_proj(np.array([[[33]]], dtype=np.float32)).reshape(1, 4, 1, 2)
    q = _rotate(attn.q_norm(q) if normalized else q, offset=end + tail)[0, 2:, 0]
    diff = ((base[0][0, 1, start:] - donor[0][0, 1, start:]) * q[:, None]).sum(-1) * attn.scale
    expected_error = ((diff - diff.mean(-1, keepdims=True)) ** 2).mean()
    arms = result["arms"]
    assert expected_error > 0
    assert arms["S_00"]["projected_mse"] == pytest.approx(expected_error, rel=1e-5)
    assert arms["S_00"]["k_mse"] == pytest.approx(((keys(left) - keys(right)) ** 2).mean())
    assert arms[component]["projected_recovery"] == (0 if component == "V" else 1)
    assert arms[component]["k_mse"] == (arms["S_00"]["k_mse"] if component == "V" else 0)
    baseline, reference, actual = np.array(backend.logits).reshape(3, 2, -1)
    pos, neg = result["margin_tokens"]
    assert pos == reference[0].argmax()
    assert neg == next(i for i in np.argsort(-baseline[0]) if i != pos)
    margin = float(actual[0, pos] - actual[0, neg])
    assert arms[component]["logit_margin"] == margin
    assert arms[component]["margin_delta"] == margin - float(baseline[0, pos] - baseline[0, neg])
    assert arms[component]["max_abs_logit_diff"] == np.abs(actual - reference).max()
    assert arms[component]["token_ids"] == actual.argmax(-1).tolist()


@pytest.mark.parametrize("kind,heads", [("K", 2), ("Q", 4)])
def test_native_symmetric_norm_refused(kind: str, heads: int) -> None:
    backend = _NativeDecoder(True, 2, post_transpose=True)
    attn = backend.layers[0].self_attn
    setattr(attn, kind.lower() + "_proj", lambda x: np.ones((*x.shape[:2], heads * 2), dtype=np.float32))
    original = vars(attn).copy()
    with pytest.raises(MemorySurgeryError, match=f"Ambiguous {kind} projection layout"):
        run_state_transplant(_native_host(backend), [1, 2, 3, 4, 5, 6], [7, 8, 3, 4, 5, 6],
                             StateTransplantSpec(span=(0, 2)), max_new_tokens=1)
    assert vars(attn) == original and backend.clears == 1


def test_native_hybrid_layer_selection() -> None:
    backend = _NativeDecoder(True, 2)
    backend.layers.append(SimpleNamespace())
    host = _native_host(backend)

    def run(layers: tuple[int, ...] | None) -> Any:
        return run_state_transplant(host, [1, 2, 3], [4, 5, 3], StateTransplantSpec(layers=layers), max_new_tokens=1)

    assert run(None)["arms"]["full_KV"]["max_abs_logit_diff"] == 0
    with pytest.raises(MemorySurgeryError, match="Layer 1"):
        run((1,))
    backend.layers.pop(0)
    with pytest.raises(MemorySurgeryError, match="at least one attention"):
        run(None)


def test_native_scale_is_converted_before_torch_metrics() -> None:
    class Scale:
        def __float__(self) -> float:
            return 0.37

    backend = _NativeDecoder(True, 2)
    backend.layers[0].self_attn.scale = Scale()
    arms = run_state_transplant(_native_host(backend), [1, 2, 3], [4, 5, 3],
                                StateTransplantSpec(), max_new_tokens=1)["arms"]
    assert arms["full_KV"]["projected_recovery"] == 1


def test_native_cache_requires_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _NativeDecoder(True, 2)
    forward = backend.forward_step

    def missing_offset(*args: Any, **kwargs: Any) -> Any:
        step = forward(*args, **kwargs)
        del step.kv_cache.layers[0].offset
        return step

    monkeypatch.setattr(backend, "forward_step", missing_offset)
    with pytest.raises(MemorySurgeryError, match="uncompressed attention cache"):
        run_state_transplant(_native_host(backend), [1, 2, 3], [4, 5, 6], StateTransplantSpec())


def test_native_positioned_overlays() -> None:
    backend = _NativeDecoder(True, 2, post_transpose=True)
    host = _native_host(backend)
    attn = backend.layers[0].self_attn
    original = vars(attn).copy()
    host.model.overlays = [
        MLXLoRA(0, f"self_attn.{name}_proj", np.ones((1, 1), np.float32), np.ones((1, width), np.float32),
                0.5, positions=(1, 5))
        for name, width in (("k", 4), ("v", 4), ("q", 8))
    ]
    arms = run_state_transplant(host, [1, 2, 3, 4, 5, 6], [7, 8, 3, 4, 5, 6],
                                StateTransplantSpec(span=(0, 2)), max_new_tokens=1)["arms"]
    assert vars(attn) == original
    base, donor, edited = backend.snapshots
    x = np.array([[[1], [2]]], dtype=np.float32)
    delta = np.array([[[0], [1]]], dtype=np.float32)
    k = attn.k_norm((attn.k_proj(x) + delta).reshape(1, 2, 2, 2))
    v = (attn.v_proj(x) + delta).reshape(1, 2, 2, 2)
    for i, expected in enumerate((_rotate(k.transpose(0, 2, 1, 3), offset=0), v.transpose(0, 2, 1, 3))):
        np.testing.assert_array_equal(donor[i], expected)
        np.testing.assert_array_equal(edited[i], expected)
    q = attn.q_norm((attn.q_proj(np.array([[[6]]], np.float32)) + 3).reshape(1, 4, 1, 2))
    difference = (base[0] - donor[0]).repeat(2, axis=1)
    scores = (difference * _rotate(q, offset=5)).sum(-1) * attn.scale
    assert arms["S_00"]["projected_mse"] == pytest.approx(scores.var(axis=-1).mean(), rel=1e-5)
    assert arms["full_KV"]["max_abs_logit_diff"] == 0


@pytest.mark.parametrize("component", ["deltanet_conv", "deltanet_recurrent", "factorial", "full_KV"])
def test_native_refusals(component: Component) -> None:
    backend = _NativeDecoder(True, 2)
    compressed = component == "full_KV"
    if compressed:
        backend.kv_policy = object()
    with pytest.raises(MemorySurgeryError, match="uncompressed" if compressed else "attention K/V") as exc:
        run_state_transplant(_native_host(backend), [1, 2, 3], [4, 5, 6], StateTransplantSpec(component))
    assert exc.value.user_message()[0] == 422 and backend.clears == 1 and not backend.calls


def test_native_validation() -> None:
    invalid: list[dict[str, Any]] = [
        {"kv_heads": ()}, {"kv_heads": (True,)}, {"kv_heads": (1, 1)}, {"kv_heads": (2,)},
        {"layers": (0, 0)}, {"layers": (False,)}, {"layers": (1,)}, {"layers": ()},
        {"span": (0, True)}, {"span": (0,)}, {"span": (1, 1)}, {"span": (-1, 1)}, {"span": (0, 3)},
        {"followers": True}, {"followers": -1}, {"followers": 1},
    ]
    backend = _NativeDecoder(True, 2)
    host = _native_host(backend)
    for options in invalid:
        with pytest.raises(MemorySurgeryError):
            run_state_transplant(host, [1, 2, 3], [4, 5, 6], StateTransplantSpec(**options))
    extras: list[dict[str, Any]] = [
        {"max_new_tokens": 0}, {"max_new_tokens": True}, {"decision_cue_token": True},
        {"decision_cue_token": "ab"}, {"decision_cue_token": 256},
    ]
    for extra in extras:
        with pytest.raises(MemorySurgeryError):
            run_state_transplant(host, [1, 2, 3], [4, 5, 6], StateTransplantSpec(), **extra)
    assert not backend.calls


@pytest.mark.parametrize("attr,value", [("n_heads", 3), ("n_kv_heads", 0), ("head_dim", -1), ("scale", None),
                                         ("rope", None), ("v_proj", None), ("head_dim", 3)])
def test_native_layout_error_restores_modules(attr: str, value: Any) -> None:
    backend = _NativeDecoder(False, 2)
    attn = backend.layers[0].self_attn
    setattr(attn, attr, value)
    original = vars(attn).copy()
    with pytest.raises(MemorySurgeryError):
        run_state_transplant(_native_host(backend), [1, 2, 3], [4, 5, 6], StateTransplantSpec())
    assert vars(attn) == original and backend.clears == 1


@pytest.mark.parametrize("before", [True, False])
def test_native_transplant_route(app_client: Any, monkeypatch: pytest.MonkeyPatch, before: bool) -> None:
    from drowse.backends.mlx.session import MLXSessionModel
    from tests.support.server import mock_session

    backend: Any = _NativeDecoder(True, 3)
    backend.config = {"vocab_size": 256}
    backend.model_info = lambda: SimpleNamespace(model_id="mock-qwen3", weight_format="mlx-4bit", n_layers=1)
    backend.revision = None
    backend.executor = None
    monkeypatch.setattr("drowse.backends.mlx.session.model_source_fingerprint", lambda *args, **kwargs: "mock")
    model = MLXSessionModel(backend)
    with pytest.raises(UnsupportedBlockError):
        model_anatomy(model)
    session = mock_session(model=model, device=torch.device("cpu"), tokenizer=_native_host(backend).tokenizer,
                           memory_scope=lambda: nullcontext((model, None)), chat_traits=SimpleNamespace(eos_ids=[]))
    client = app_client(session)
    route = "/drowse/v1/memory/transplant"
    body = dict(donor_input=[1, 2, 3, 4], recipient_input=[5, 6, 7, 4], max_new_tokens=2, write_mask_before=before)
    response = client.post(route, json=body)
    assert response.status_code == 200, response.text
    edited = response.json()["arms"]["full_KV"]
    assert edited["projected_recovery"] == 1 and edited["max_abs_logit_diff"] == 0
    backend.kv_policy = object()
    refused = client.post(route, json=body)
    assert refused.status_code == 422 and "uncompressed attention cache" in refused.json()["detail"]
    assert backend.clears == 2
