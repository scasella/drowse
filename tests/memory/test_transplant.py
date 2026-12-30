from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from drowse.errors import MemorySurgeryError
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
