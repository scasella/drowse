import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from drowse.adapters import AdapterIncompatibleError, load_adapter
from drowse.generation.sampling import SamplingConfig
from drowse.loom.recipe import Recipe
from drowse.session.session import DrowseSession
from tests.adapters.conftest import write_adapter
from tests.support.sessions import TinyCheckpoint, forward_logits


def checksum(host: Any) -> str:
    digest = hashlib.sha256()
    for param in host.model.parameters():
        digest.update(param.detach().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


@pytest.mark.parametrize(("mlx", "rs", "scale"), [(True, False, 1.5), (False, False, 1.5), (False, True, 3.0)])
@torch.inference_mode()
def test_merge_parity(tiny_session: Any, tmp_path: Path, mlx: bool, rs: bool, scale: float) -> None:
    host = tiny_session
    path = write_adapter(tmp_path / "test", mlx=mlx, rslora=rs)
    ids = host.tokenizer("hello world", return_tensors="pt").input_ids
    original = checksum(host)
    base = host.model(input_ids=ids).logits
    # Merge only into a separate oracle. Reconstruct the fixture independently of the loader.
    oracle = copy.deepcopy(host.model)
    gen = torch.Generator().manual_seed(42)
    a = torch.randn(4, 32, generator=gen) * 0.1
    b = torch.randn(32, 4, generator=gen) * 0.1
    oracle.model.layers[3].self_attn.o_proj.weight.add_(-0.75 * scale * (b @ a))
    expected = oracle(input_ids=ids).logits
    assert not torch.allclose(expected, base)
    host.cache_prefix(ids[:, :4])
    assert host._engine.prefix_cache
    info = host.adapters.load(path, scale=-0.75, name="test")
    assert not host._engine.prefix_cache
    torch.testing.assert_close(host.model(input_ids=ids).logits, expected, atol=1e-5, rtol=0)
    assert checksum(host) == original
    host.cache_prefix(ids[:, :4])
    host.adapters.update("test", enabled=False)
    assert not host._engine.prefix_cache
    assert torch.equal(host.model(input_ids=ids).logits, base)
    host.adapters.update("test", enabled=True)
    host.generate("Hi", sampling=SamplingConfig(max_tokens=2))
    recipe = host.tree.nodes[host.tree.active_node_id].recipe
    assert Recipe.from_dict(recipe.to_dict()).adapters == [info]
    assert "adapters" not in Recipe().to_dict()
    host.cache_prefix(ids[:, :4])
    host.adapters.unload("test")
    assert not host._engine.prefix_cache
    assert checksum(host) == original
    assert torch.equal(host.model(input_ids=ids).logits, base)


def test_null_peft_patterns(cartridge: Path) -> None:
    cfg = cartridge / "adapter_config.json"
    cfg.write_text(json.dumps(dict(json.loads(cfg.read_text()), rank_pattern=None, alpha_pattern=None)))
    assert load_adapter(cartridge).factors[3, "o_proj"].scale == 1.5


def test_hash_and_atomic_failure(tiny_session: Any, cartridge: Path, tmp_path: Path) -> None:
    mounted = tiny_session.adapters.load(cartridge)
    cfg = cartridge / "adapter_config.json"
    cfg.write_text(json.dumps(json.loads(cfg.read_text()), indent=4, sort_keys=True))
    assert load_adapter(cartridge).sha256 == mounted["sha256"]
    cfg.write_text('{"r":4,"lora_alpha":2}')
    assert load_adapter(cartridge).sha256 != mounted["sha256"]
    with pytest.raises(AdapterIncompatibleError):
        tiny_session.adapters.load(write_adapter(tmp_path / "bad", width=33))
    assert tiny_session.adapters.list() == [mounted]


@torch.inference_mode()
def test_gpt2_conv1d(tmp_path: Path) -> None:
    checkpoint = TinyCheckpoint.write(tmp_path, "gpt2")
    with DrowseSession.from_pretrained(checkpoint.model_id, probes=[], device="cpu") as host:
        ids = host.tokenizer("probe text", return_tensors="pt").input_ids
        base = host.model(input_ids=ids).logits
        oracle: Any = copy.deepcopy(host.model)
        gen = torch.Generator().manual_seed(71)
        a = torch.randn(32, 2, generator=gen) * 0.1
        b = torch.randn(2, 96, generator=gen) * 0.1
        # Conv1D stores [input, output], matching the MLX product directly.
        oracle.transformer.h[0].attn.c_attn.weight.add_(1.5 * (a @ b))
        expected = oracle(input_ids=ids).logits
        assert not torch.allclose(expected, base)
        path = tmp_path / "gpt.safetensors"
        save_file(
            {
                "transformer.h.0.attn.c_attn.lora_a": a,
                "transformer.h.0.attn.c_attn.lora_b": b,
            },
            str(path),
            metadata={"scale": "1.5"},
        )
        host.adapters.load(path)
        torch.testing.assert_close(host.model(input_ids=ids).logits, expected, atol=1e-5, rtol=0)


@torch.inference_mode()
def test_absolute_gate_survives_incremental_decode(tiny_session: Any, cartridge: Path) -> None:
    host = tiny_session
    ids = host.tokenizer("abcdef", return_tensors="pt").input_ids
    base = host.model(input_ids=ids).logits
    host.adapters.load(cartridge, scale=10.0, positions=(4,))
    full = host.model(input_ids=ids).logits
    assert not torch.equal(base[:, 4], full[:, 4])
    assert torch.equal(base[:, :4], full[:, :4])
    prefix = host.model(input_ids=ids[:, :4], use_cache=True).past_key_values
    suffix = host.model(input_ids=ids[:, 4:], past_key_values=prefix).logits
    torch.testing.assert_close(suffix, full[:, 4:], atol=1e-5, rtol=0)


@torch.inference_mode()
def test_legacy_tuple_position_offset(tiny_session: Any, cartridge: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tiny_session.model
    ids = tiny_session.tokenizer("a", return_tensors="pt").input_ids
    base = model(input_ids=ids).logits
    tiny_session.adapters.load(cartridge, scale=10.0, positions=(4,))
    forward = model.forward

    # Simulate a legacy model consuming a four-token prefix. The installed
    # transformers version accepts only modern caches inside its own forward.
    def legacy_forward(input_ids: torch.Tensor, past_key_values: Any) -> Any:
        return forward(input_ids=input_ids)

    monkeypatch.setattr(model, "forward", legacy_forward)
    kv = torch.zeros(1, 1, 4, 8)
    actual = model(input_ids=ids, past_key_values=((kv, kv),)).logits
    assert not torch.equal(base, actual)
    assert torch.equal(base, model(input_ids=ids, past_key_values=()).logits)
    tiny_session.adapters.update("alpha", positions=None)
    assert torch.equal(actual, forward(input_ids=ids).logits)


def test_busy_and_exception_restoration(tiny_session: Any, cartridge: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from drowse.errors import ConcurrentExtractionError

    host = tiny_session
    host.adapters.load(cartridge)
    active = forward_logits(host)
    with ThreadPoolExecutor(max_workers=1) as pool, host.gen_lock:
        with pytest.raises(ConcurrentExtractionError):
            pool.submit(host.adapters.unload, "alpha").result(timeout=5)
    with pytest.raises(RuntimeError, match="probe error"), host.adapters.use([]):
        assert not torch.equal(active, forward_logits(host))
        raise RuntimeError("probe error")
    assert torch.equal(active, forward_logits(host))


def test_close_during_temporary_selection(tiny_session: Any, cartridge: Path) -> None:
    base = forward_logits(tiny_session)
    manager = tiny_session.adapters
    manager.load(cartridge)
    manager.load(cartridge, name="other", scale=2.0, positions=(9,))
    with manager.use(["other"]):
        assert not torch.equal(base, forward_logits(tiny_session))
        manager.close()
    assert not manager.active and not manager.list()
    assert torch.equal(base, forward_logits(tiny_session))


def test_scoring_and_replay_follow_temporary_mounts(tiny_session: Any, cartridge: Path) -> None:
    class CompiledWrapper:
        _orig_mod = tiny_session.model
        calls = 0

        def __getattr__(self, name: str) -> Any:
            return getattr(self._orig_mod, name)

        def __call__(self, **kwargs: Any) -> Any:
            self.calls += 1
            return self._orig_mod(**kwargs)

    wrapper: Any = CompiledWrapper()
    messages = [{"role": "user", "content": "Hello"}]
    with DrowseSession(wrapper, tiny_session.tokenizer, probes=[]) as host:
        parent = host.tree.add_user_turn("Hello")
        a = host.tree.add_assistant_turn(parent, "a", raw_token_ids=host.tokenizer.encode("a", add_special_tokens=False))
        b = host.tree.add_assistant_turn(parent, "b", raw_token_ids=host.tokenizer.encode("b", add_special_tokens=False))
        host.adapters.load(cartridge, enabled=False, scale=25.0)
        base = host.score_choices(messages, ["a", "b"])
        assert wrapper.calls == 1
        with host.adapters.use(["alpha"]):
            adapted = host.score_choices(messages, ["a", "b"])
            assert adapted.choices[0].sum_logprob != base.choices[0].sum_logprob
            assert host.joint_logprobs(a, b).rows
            assert wrapper.calls == 1
        host.score_choices(messages, ["a", "b"])
        assert wrapper.calls == 2
