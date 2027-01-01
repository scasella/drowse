from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from drowse import SamplingConfig
from drowse.generation.prefix_cache import PrefixCache, PrefixCacheEntry
from drowse.memory.lineage import rope_batch_row_canary, verify_cold_replay_parity
from tests.adapters.conftest import write_adapter
from tests.memory.test_register_sidecar import trained_checkpoint
from tests.support.sessions import register_vectors


@pytest.mark.parametrize("trained", [False, True])
def test_sidecar_transitions_invalidate_previous_lineage(tiny_session: Any, tmp_path: Path, trained: bool) -> None:
    session = tiny_session
    ids = torch.tensor([[5, 6, 7]])
    path = tmp_path / "turn.safetensors"

    @contextmanager
    def changes_lineage() -> Iterator[None]:
        before = session.cache_lineage()
        entry = PrefixCacheEntry.from_prefill(ids[:, :2], object(), lineage_key=before)
        assert entry.suffix_for(ids, lineage_key=before, static_eligible=False, required_max_new_tokens=1) is not None
        yield
        after = session.cache_lineage()
        assert before.digest() != after.digest()
        assert entry.suffix_for(ids, lineage_key=after, static_eligible=False, required_max_new_tokens=1) is None

    original = session.cache_lineage()
    with changes_lineage():
        bank = session.attach_sidecar(checkpoint_bytes=trained_checkpoint() if trained else None)
    empty = session.cache_lineage()
    with changes_lineage():
        session.generate("hello", stateless=True, sampling=SamplingConfig(max_tokens=2))
    saved = session.cache_lineage()
    assert saved.sidecar_digest == bank.telemetry()["sha256"]
    bank.save_state(path)
    with changes_lineage():
        session.generate("world", stateless=True, sampling=SamplingConfig(max_tokens=2))
    with changes_lineage():
        bank.load_state(path)
    assert session.cache_lineage() == saved
    with changes_lineage():
        bank.reset()
    assert session.cache_lineage() == empty
    with changes_lineage():
        session.detach_sidecar()
    assert session.cache_lineage() == original


def test_distinct_checkpoints_bind_empty_memory(tiny_session: Any) -> None:
    s = tiny_session
    a = s.attach_sidecar(checkpoint_bytes=trained_checkpoint(1))
    first = s.cache_lineage()
    b = s.attach_sidecar(checkpoint_bytes=trained_checkpoint(2))
    second = s.cache_lineage()
    assert torch.equal(a.M, b.M) and torch.equal(a.h_alu, b.h_alu) and not b.n_chunks.any()
    assert first.sidecar_digest != second.sidecar_digest and first.digest() != second.digest()
    s.attach_sidecar(a)
    assert s.cache_lineage() == first


def test_opaque_static_cache_restores_linear_states() -> None:
    layer = SimpleNamespace(
        cumulative_length=torch.tensor(2),
        conv_states={0: torch.tensor([1.0])}, is_conv_states_initialized={0: True},
        recurrent_states={0: torch.tensor([2.0])}, is_recurrent_states_initialized={0: True},
    )
    past = SimpleNamespace(layers=[layer])
    cache = PrefixCache()
    ids = torch.tensor([[5, 6, 7]])
    cache.build(lambda **kwargs: SimpleNamespace(past_key_values=kwargs["past_key_values"]),
                ids[:, :2], static_max_cache_len=8, make_static=lambda size: past)
    hit = cache.hit(ids, static_eligible=True, required_max_new_tokens=1)
    assert hit is not None and hit.past_key_values is past
    layer.cumulative_length.add_(1)
    layer.conv_states[0].zero_()
    layer.recurrent_states[0].zero_()
    cache.release(hit)
    assert cache.entry is not None and layer.cumulative_length.item() == 2
    assert layer.conv_states[0].item() == 1 and layer.recurrent_states[0].item() == 2


def test_all_components_gate_reuse(tiny_session: Any, tmp_path: Path) -> None:
    s = tiny_session
    register_vectors(s, "memoryprobe")
    ids = torch.tensor([[5, 6, 7]])
    s.cache_prefix(ids[:, :2])
    entry = s.prefix_cache.entry
    key = s.cache_lineage()
    assert entry.lineage_key == key
    with s.steering("0.3 memoryprobe"):
        steered = s.cache_lineage()
    s.adapters.load(write_adapter(tmp_path / "a"), name="a")
    mounted = s.cache_lineage()
    s.adapters.update("a", scale=0.25)
    scaled = s.cache_lineage()
    keys = [key, steered, mounted, scaled, replace(key, kv_policy="quantized"),
            replace(key, dtype="bf16"), replace(key, static=True), replace(key, grammar_digest="changed"),
            replace(key, quantization="int8"), replace(key, loaded_model_fingerprint="different")]
    assert len({k.digest() for k in keys}) == len(keys)
    for k in keys[1:] + [None]:
        assert entry.suffix_for(ids, lineage_key=k, static_eligible=True, required_max_new_tokens=1) is None


@pytest.mark.parametrize("cancel", [False, True])
def test_abort_during_generation(tiny_session: Any, cancel: bool) -> None:
    s = tiny_session
    ids = s.tokenizer("an example prefix", return_tensors="pt").input_ids
    prefix = ids[:, :3]
    s.cache_prefix(prefix)
    cache = s.prefix_cache
    original = cache.entry.past_key_values

    def abort(*args: Any) -> None:
        if cancel:
            s.stop()
        else:
            raise RuntimeError("interrupt")

    # Raise in the middle of a forward, before all layers have appended.
    handle = s.layers[0].register_forward_hook(abort)
    try:
        def run() -> None:
            s.generate("an example prefix", raw=True, stateless=True,
                       sampling=SamplingConfig(max_tokens=3, temperature=0))
        if cancel:
            run()
        else:
            with pytest.raises(RuntimeError, match="interrupt"):
                run()
    finally:
        handle.remove()
    assert cache.aborts == 1 and cache.entry.past_key_values is original
    hit = cache.hit(ids, static_eligible=False, required_max_new_tokens=1)
    with torch.inference_mode():
        cold = s.model(input_ids=ids, use_cache=False).logits
        warm = s.model(input_ids=hit.suffix_ids, past_key_values=hit.past_key_values).logits
    cache.release(commit=False)
    torch.testing.assert_close(cold[:, 3:], warm, atol=1e-5, rtol=0)


def test_replay_and_rope(tiny_session: Any) -> None:
    register_vectors(tiny_session, "testmemory")
    for steering in (None, "0.2 testmemory", "0.2 testmemory@response"):
        report = verify_cold_replay_parity(tiny_session, "hello", " world", steering=steering)
        assert report["top1_match"] and report["max_abs_logit_diff"] <= 1e-4
        assert report["rope"]["passed"] and report["rope"]["max_abs_diff"] == 0


def test_rope_canary_detects_batch_zero_bleed(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    rotary = tiny_session.model.model.rotary_emb
    forward = rotary.forward

    def bleed(x: torch.Tensor, positions: torch.Tensor) -> Any:
        return forward(x, positions[:1].expand_as(positions))

    monkeypatch.setattr(rotary, "forward", bleed)
    result = rope_batch_row_canary(tiny_session.model)
    assert result["supported"] and result["passed"] is False
    assert result["max_abs_diff"] is not None and result["max_abs_diff"] > 0


def test_wrapped_model_lineage_uses_underlying_config(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tiny_session.model
    model.generation_config.cache_implementation = "quantized"
    monkeypatch.setattr(model, "quantization_method", "int8", raising=False)
    expected = tiny_session.cache_lineage()
    wrapper = torch.nn.Module()
    wrapper._orig_mod = model
    monkeypatch.setattr(tiny_session, "_model", wrapper)
    assert tiny_session.cache_lineage() == expected


def test_policy_change_reaches_engine_lookup(tiny_session: Any) -> None:
    ids = torch.tensor([[11, 12, 13]])
    tiny_session.cache_prefix(ids[:, :2])
    tiny_session.model.generation_config.cache_implementation = "quantized"
    cache = tiny_session.prefix_cache
    assert cache.hit(ids, static_eligible=False, required_max_new_tokens=1) is None
    assert cache.lineage_mismatches == 1


@pytest.mark.parametrize(("family", "static"), [("llama", True), ("llama", False), ("qwen3_next", False)])
@torch.inference_mode()
def test_partial_write_does_not_reach_committed_prefix(family: str, static: bool) -> None:
    from drowse.model.static_cache import make_static_cache
    from tests.generation.test_prefix_cache import _model

    model = _model(family)
    cache = PrefixCache()
    ids = torch.tensor([[4, 7, 9, 8]])
    cache.build(model, ids[:, :3], static_max_cache_len=8 if static else None,
                make_static=lambda size: make_static_cache(model, max_cache_len=size, device="cpu", dtype=torch.float32))
    entry = cache.entry
    assert entry is not None and entry.static == static
    hit = cache.hit(ids, static_eligible=True, required_max_new_tokens=1)
    assert hit is not None
    if family == "llama":
        hit.past_key_values.layers[0].keys.zero_()
    else:
        hit.past_key_values.get_recurrent_state(0).zero_()
        hit.past_key_values.get_conv_state(0).zero_()
    cache.release(commit=False)
    reuse = cache.hit(ids, static_eligible=True, required_max_new_tokens=1)
    assert reuse is not None
    output = model(input_ids=reuse.suffix_ids, past_key_values=reuse.past_key_values, use_cache=True)
    torch.testing.assert_close(output.logits[:, -1], model(input_ids=ids).logits[:, -1], atol=1e-5, rtol=0)
    cache.release(reuse)
