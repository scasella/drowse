import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load, save

from drowse import SamplingConfig
from drowse.errors import MemorySurgeryError
from drowse.memory import RegisterSidecar, RegisterV41Config, SymState
from drowse.memory.register_v41 import (
    RegisterV41Adapter,
    inspect_safetensors_kind,
    parse_v41_checkpoint,
    resolve_model_readback_scales,
    safetensors_header,
    unit_rms_l2_scale,
    validate_v41_model,
)


def test_memory_import_defers_transplant() -> None:
    subprocess.run(
        [sys.executable, "-c", """
import sys
import drowse.memory as memory
assert "drowse.memory.transplant" not in sys.modules
from drowse.memory import StateTransplantSpec, run_state_transplant
assert StateTransplantSpec is memory.transplant.StateTransplantSpec
assert run_state_transplant is memory.transplant.run_state_transplant
"""],
        check=True,
    )


@pytest.mark.parametrize("field", ["n_slots", "d_mem", "n_registers", "d_model"])
def test_bool_dimensions(field: str) -> None:
    dimensions: dict[str, Any] = {"d_model": 32, field: True}
    with pytest.raises(MemorySurgeryError):
        RegisterSidecar(model_fingerprint="test", **dimensions)


@pytest.mark.parametrize("slots", [16, 32])
@torch.inference_mode()
def test_exact_identity_persistence_and_handoff(tiny_session: Any, tmp_path: Path, slots: int) -> None:
    session = tiny_session
    ids = torch.tensor([[1, 3, 12, 4]])
    baseline = session.model(input_ids=ids).logits
    session.cache_prefix(ids)
    memory = session.attach_sidecar(n_slots=slots)
    assert memory.state.state_bytes == slots * 1024 + 40
    assert not session.prefix_cache
    with memory.attached(session.model):
        for _ in range(2):
            assert torch.equal(session.model(input_ids=ids).logits, baseline)
    assert memory.slots.any() and memory.registers.any()
    saved = memory.slots.clone()
    session.generate("hello", stateless=True, sampling=SamplingConfig(max_tokens=2))
    assert not torch.equal(saved, memory.slots)
    path = tmp_path / "state.safetensors"
    memory.save_state(path)
    other = RegisterSidecar(32, "wrong", n_slots=slots)
    with pytest.raises(MemorySurgeryError):
        other.load_state(path)
    with pytest.raises(MemorySurgeryError):
        RegisterSidecar(32, memory.model_fingerprint, n_slots=3).load_state(path)
    received = session.attach_sidecar(n_slots=slots)
    received.load_state(path)
    assert torch.equal(received.slots, memory.slots)
    assert torch.equal(received.registers, memory.registers)
    broken = bytearray(path.read_bytes())
    broken[-1] ^= 1
    with pytest.raises(MemorySurgeryError):
        received.import_state(bytes(broken))
    assert received.telemetry()["sha256"] == memory.telemetry()["sha256"]
    received.reset()
    assert not received.slots.any() and not received.registers.any()


def test_verification_scope_isolates_and_restores_sidecar(tiny_session: Any) -> None:
    bank = tiny_session.attach_sidecar()
    bank.slots.fill_(1)
    before = bank.telemetry()
    with pytest.raises(RuntimeError, match="verification interrupted"):
        with tiny_session.verification_scope():
            assert tiny_session.sidecar is None
            assert tiny_session.cache_lineage().sidecar_digest == ""
            tiny_session.generate("hi", stateless=True, sampling=SamplingConfig(max_tokens=1))
            raise RuntimeError("verification interrupted")
    assert tiny_session.sidecar is bank
    assert bank.telemetry() == before


def test_generation_abort_restores_sidecar(tiny_session: Any) -> None:
    bank = tiny_session.attach_sidecar()
    start = bank.telemetry()

    def fail(*args: Any) -> None:
        assert bank.slots.any()
        raise RuntimeError("after readback")

    handle = tiny_session.model.register_forward_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="after readback"):
            tiny_session.generate("hello", stateless=True, sampling=SamplingConfig(max_tokens=2))
    finally:
        handle.remove()
    assert bank.telemetry() == start
    tiny_session.detach_sidecar()
    assert tiny_session.sidecar is None


def _tiny_config(**overrides: Any) -> RegisterV41Config:
    options: dict[str, Any] = dict(d_model=32, tap_layer=2, readback_layers=(2, 3))
    options.update(overrides)
    return RegisterV41Config(**options)


def trained_checkpoint(seed: int = 42, /, **overrides: Any) -> bytes:
    """Tiny Llama adapter with deterministic writes and nonzero readbacks."""
    cfg = _tiny_config(**overrides)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(seed)
        adapter = RegisterV41Adapter(cfg)
        for readback in [*adapter.readbacks.values(), adapter.final_readback]:
            readback.w_down.weight.normal_(std=0.2)
        adapter.assoc_mem.beta_proj.bias.view(-1, 3)[:, 1] = 10
        adapter.assoc_mem.erase_proj.bias.fill_(2)
        adapter.scalar_alu.op_proj.bias.view(-1, 5)[:, 1] = 10
    return save(adapter.state_dict(), metadata={
        "sdk_version": "0.4.1", "ckpt_name": "tiny", "backbone": cfg.backbone or "llama",
        "tap_layer": str(cfg.tap_layer), "readback_layers": json.dumps(cfg.readback_layers),
        "register_lora_config": json.dumps(dict(orth_seed=cfg.orth_seed, enable_span_binding=cfg.enable_span_binding,
                                                 key_attn_cap=cfg.key_attn_cap)),
    })


def portable_state(data: bytes) -> bytes:
    meta = safetensors_header(data)["__metadata__"]
    return save(load(data), metadata={k: meta[k] for k in ("format", "sdk_version", "M_shape", "h_alu_shape")})


_IDS = torch.tensor([[1, 3, 12, 4]])
_GREEDY = SamplingConfig(max_tokens=4, temperature=0)


@torch.no_grad()
def test_trained_readback_and_one_write_per_generation(tiny_session: Any, tmp_path: Path) -> None:
    session = tiny_session
    model = session.model
    base = model(input_ids=_IDS).logits
    checkpoint = tmp_path / "trained.safetensors"
    checkpoint.write_bytes(trained_checkpoint())
    rng = torch.get_rng_state()
    bank = session.attach_sidecar(checkpoint_path=checkpoint)
    assert torch.equal(torch.get_rng_state(), rng)
    assert isinstance(bank.state, SymState)
    assert bank.state.state_bytes == bank.v41_config.state_bytes == 16428
    assert bank.mode == "v41" and bank.d_model == 32 and not bank.adapter.training
    with bank.attached(model):
        prefill = model(input_ids=_IDS, use_cache=True)
        assert (prefill.logits - base).abs().max() > 1e-5
        model(input_ids=_IDS[:, :1], past_key_values=prefill.past_key_values, use_cache=True)
        assert bank.n_chunks.item() == 1
        model(input_ids=_IDS, use_cache=False)
        assert bank.n_chunks.item() == 2
    bank.reset()
    assert torch.equal(model(input_ids=_IDS).logits, base)
    result = session.generate("hello", stateless=True, sampling=_GREEDY).first
    assert result.token_count == 4
    assert bank.M.any() and bank.h_alu.any() and bank.activity.any()
    t = bank.telemetry()
    assert t["mode"] == "v41" and t["checkpoint_name"] == "tiny" and t["state_bytes"] == 16428
    assert t["n_chunks"] == 1 and t["tap_layer"] == 2 and t["readback_layers"] == [2, 3]
    assert len(t["register_values"]) == 10 and len(t["slot_norms"]) == 16
    assert t["head_occupancies"] == bank.M.square().sum((-2, -1))[0].tolist()
    assert len(t["head_occupancies"]) == 4 and t["checkpoint_sha256"] == bank.checkpoint_sha256


@pytest.mark.parametrize("cancel", [True, False])
def test_trained_rollback_after_prefill(tiny_session: Any, cancel: bool) -> None:
    s = tiny_session
    bank = s.attach_sidecar(checkpoint_bytes=trained_checkpoint())
    bank.ingest_tokens(s.model, _IDS)
    bank.activity[0] = 0
    tensors = (bank.M, bank.h_alu, bank.n_chunks, bank.activity)
    before = [x.clone() for x in tensors]
    telemetry, lineage = bank.telemetry(), s.cache_lineage()
    calls = []

    def interrupt(*args: Any, **kwargs: Any) -> None:
        calls.append(bank.n_chunks.item())
        if cancel:
            s.stop()
        else:
            raise RuntimeError("interrupted after prefill")

    if cancel:
        result = s.generate("hello", stateless=True, sampling=_GREEDY, on_token=interrupt).first
        assert result.finish_reason == "cancelled"
    else:
        with s.model.lm_head.register_forward_pre_hook(interrupt), pytest.raises(RuntimeError, match="interrupted"):
            s.generate("hello", stateless=True, sampling=_GREEDY)
    assert calls == [2]
    assert all(torch.equal(a, b) for a, b in zip(tensors, before, strict=True))
    assert bank.telemetry() == telemetry and s.cache_lineage() == lineage
    s.generate("hello", stateless=True, sampling=_GREEDY)
    assert bank.n_chunks.item() == 2


@torch.no_grad()
def test_trained_verification_isolation(tiny_session: Any) -> None:
    s = tiny_session
    base = s.model(input_ids=_IDS).logits
    bank = s.attach_sidecar(checkpoint_bytes=trained_checkpoint())
    bank.ingest_tokens(s.model, _IDS)
    original = bank.telemetry(), s.cache_lineage()
    for fail in (False, True):
        try:
            with s.verification_scope():
                assert s.sidecar is None and s.cache_lineage().sidecar_digest == ""
                assert torch.equal(base, s.model(input_ids=_IDS).logits)
                s.generate("hello", stateless=True, sampling=_GREEDY)
                if fail:
                    raise RuntimeError("verification interrupted")
        except RuntimeError as exc:
            assert fail and str(exc) == "verification interrupted"
        assert s.sidecar is bank and (bank.telemetry(), s.cache_lineage()) == original


def test_trained_fast_ingest_and_state_bindings(tiny_session: Any) -> None:
    s = tiny_session
    bank = s.attach_sidecar(checkpoint_bytes=trained_checkpoint())

    def unexpected(*args: Any) -> None:
        pytest.fail("ingest ran the tap block")

    with s.layers[2].register_forward_hook(unexpected):
        bank.ingest_tokens(s.model, _IDS[0])
    assert bank.M.any() and bank.h_alu.any() and bank.n_chunks.item() == 1
    data = bank.export_state()
    assert inspect_safetensors_kind(data) == "v41_state"
    values = load(data)
    meta = safetensors_header(data)["__metadata__"]
    bank.reset()
    with bank.attached(s.model):
        s.model(input_ids=_IDS)
    assert bank.lineage_digest(bank.model_fingerprint) == meta["sha256"]
    for valid in (data, portable_state(data)):
        bank.reset()
        bank.import_state(valid)
        assert all(torch.equal(getattr(bank, k), v) for k, v in values.items())
        assert not bank.activity.any()
    corrupt = bytearray(data)
    corrupt[-1] ^= 1
    invalid = [bytes(corrupt), b"broken", save(values, metadata={"format": meta["format"], "sha256": meta["sha256"]})]
    for key in ("model_fingerprint", "checkpoint_sha256", "sha256", "format", "drowse_format_version"):
        invalid.append(save(values, metadata=meta | {key: "wrong"}))
    for patch in ({"M": values["M"].half()}, {"M": values["M"][..., :-1].contiguous()}, {"h_alu": values["h_alu"] * torch.nan},
                  {"n_chunks": torch.tensor([[-1.0]])}, {"extra": torch.zeros(1)}):
        invalid.append(save(values | patch, metadata={"format": meta["format"]}))
    for payload in invalid:
        with pytest.raises(MemorySurgeryError):
            bank.import_state(payload)
        assert bank.telemetry()["sha256"] == meta["sha256"]


def test_checkpoint_model_and_batch_refusals(tiny_session: Any) -> None:
    s = tiny_session
    for opts in (dict(d_model=64), dict(tap_layer=4, readback_layers=(4,)), dict(readback_layers=(2, 4)),
                 dict(backbone="granite")):
        with pytest.raises(MemorySurgeryError):
            s.attach_sidecar(checkpoint_bytes=trained_checkpoint(**opts))
    with pytest.raises(MemorySurgeryError):
        s.attach_sidecar(checkpoint_path="missing", checkpoint_bytes=b"")
    with pytest.raises(MemorySurgeryError):
        validate_v41_model(SimpleNamespace(backend="mlx"), RegisterV41Config(32, 2, (2, 3)))
    bank = s.attach_sidecar(checkpoint_bytes=trained_checkpoint())
    with pytest.raises(MemorySurgeryError), bank.attached(s.model):
        s.model(input_ids=_IDS.expand(2, -1))
    assert bank.n_chunks.item() == 0


def test_schema_validation_and_identity() -> None:
    data = trained_checkpoint(d_k=32, n_heads=3, d_v=5, n_salient=3, n_lin=6, n_phase=1, orth_seed=1,
                              enable_span_binding=False, readback_layers=(3,))
    assert inspect_safetensors_kind(data) == "v41_checkpoint"
    cfg, weights, identity = parse_v41_checkpoint(data)
    assert (cfg.n_heads, cfg.d_k, cfg.d_v, cfg.n_salient, cfg.n_lin, cfg.n_phase) == (3, 32, 5, 3, 6, 1)
    assert not cfg.enable_span_binding and cfg.orth_seed == 1
    meta = safetensors_header(data)["__metadata__"]
    assert parse_v41_checkpoint(save(weights, metadata=meta | {"ckpt_name": "alias"}))[2] == identity
    for key, val in (("tap_layer", "1"), ("orth_seed", "2"), ("key_attn_cap", "7.0"),
                     ("enable_span_binding", "true"), ("rb_final_out_scale", "4.0")):
        assert parse_v41_checkpoint(save(weights, metadata=meta | {key: val}))[2] != identity
    for bad in (dict(tap_layer=True), dict(readback_layers=(2, 2)), dict(readback_layers=(1,)),
                dict(readback_layers=()), dict(d_k=7), dict(n_heads=0), dict(d_v=False),
                dict(rb_final_out_scale=float("nan")), dict(key_attn_cap=0)):
        with pytest.raises(MemorySurgeryError):
            _tiny_config(**bad)
    missing = weights.copy()
    del missing["sem_pooler.ln_sal2.bias"]
    for payload in (b"bad", data[:-1], save(missing, metadata=meta), save(weights | {"extra": torch.zeros(1)}, metadata=meta),
                    save(weights | {"assoc_mem.log_gamma": torch.full((3,), torch.inf)}, metadata=meta),
                    save(weights | {"assoc_mem.log_gamma": torch.zeros(1)}, metadata=meta),
                    save(weights, metadata=meta | {"register_lora_config": "{"}),
                    save(weights, metadata=meta | {"d_k": "256"})):
        with pytest.raises(MemorySurgeryError):
            parse_v41_checkpoint(payload)
    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5_text", embedding_multiplier=2))
    assert resolve_model_readback_scales(model) == ("qwen3_5", 0.5, 3.0)
    model.config = SimpleNamespace(model_type="granite", text_config=SimpleNamespace(logits_scaling=8))
    assert resolve_model_readback_scales(model) == ("granite", 4.0, 24.0)


@torch.no_grad()
def test_sdk_reference_read_write_and_residual() -> None:
    """SDK 0.4.1 eval outputs with a nonempty prior and all three binding lags."""
    rng = np.random.default_rng(51)

    def values(*shape: int) -> torch.Tensor:
        return torch.from_numpy(rng.standard_normal(shape).astype(np.float32))

    with torch.random.fork_rng(devices=[]):
        adapter = RegisterV41Adapter(_tiny_config(d_k=32))
    for _, parameter in sorted(adapter.named_parameters()):
        parameter.copy_(values(*parameter.shape) * 0.18)
    adapter.assoc_mem.beta_proj.bias.view(4, 3)[:, 1] = 3.0
    x0, tap = [unit_rms_l2_scale(values(1, 7, 32)) for _ in range(2)]
    M, h = values(1, 4, 4, 32) * 0.1, values(1, 1, 10)
    z = adapter.build_query_readout(M, h, x0, tap)
    updated, registers, count, op = adapter.update_state(M, h, torch.zeros(1, 1), x0, tap)
    assert count.item() == 1 and op.tolist() == [[3, 2, 4, 4, 1, 4, 4, 0, 2, 4]]
    torch.testing.assert_close(registers.flatten(), torch.tensor([
        0.0, -0.92747492, 0.36830929, 0.72851664, 0.36548078, -0.15213919,
        -0.89245880, 0.19543891, 0.75326961, -1.99760747,
    ]), rtol=0, atol=1e-5)
    # Sample the linear, cosine and sine parts of each head's canonical row.
    torch.testing.assert_close(updated[0, range(4), range(4)][:, [2, 19, 30]], torch.tensor([
        [-0.32783890, 0.05696156, 0.04258925],
        [-0.12883790, 0.07630268, -0.14306195],
        [0.06174282, -0.04142202, 0.10274440],
        [0.11983050, 0.02492570, 0.02447373],
    ]), rtol=0, atol=1e-5)
    for key in ("L2", "L3"):
        z = adapter.compute_slots[key](z)
    residual = adapter.final_readback(z, tap, tap.dtype)
    torch.testing.assert_close(residual[0, -1, :5], torch.tensor([
        0.28368977, 1.28064001, -0.20691967, -0.12986000, -0.24873868,
    ]), rtol=0, atol=1e-5)
