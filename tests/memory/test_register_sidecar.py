import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from drowse import SamplingConfig
from drowse.errors import MemorySurgeryError
from drowse.memory.register_sidecar import RegisterSidecar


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
