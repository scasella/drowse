"""A compact external memory. Only the two banks cross a chunk boundary."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError
from safetensors.torch import load, save
from torch import nn
from typing_extensions import TypedDict

from drowse.base.atomic import write_bytes_atomic
from drowse.errors import MemorySurgeryError, UnsupportedBlockError
from drowse.model.readout import get_final_norm


def sidecar_final_norm(model: Any) -> nn.Module:
    try:
        return get_final_norm(model)
    except (ValueError, UnsupportedBlockError, AttributeError) as exc:
        raise MemorySurgeryError("Register sidecar requires a PyTorch decoder with a final normalization module") from exc


@dataclass(frozen=True)
class RegisterState:
    slots: torch.Tensor
    registers: torch.Tensor

    @property
    def state_bytes(self) -> int:
        return self.slots.nbytes + self.registers.nbytes

    def digest(self, fingerprint: str) -> str:
        digest = hashlib.sha256()
        for name, tensor in (("slots", self.slots), ("registers", self.registers)):
            header = [1, fingerprint, name, list(tensor.shape), str(tensor.dtype)]
            digest.update(json.dumps(header, separators=(",", ":")).encode())
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()


class RegisterTelemetry(TypedDict):
    register_values: list[float]
    slot_norms: list[float]
    write_gate_activity: list[float]
    state_bytes: int
    sha256: str


class RegisterSidecar(nn.Module):
    """Untrained PyTorch memory prototype attached at ``sidecar_final_norm``.

    Zero-initialized ``readback`` makes the residual update an exact identity
    at initial attachment. Each forward reads the previous chunk only. Its
    pooled features update the banks for the next forward. The hook is scoped
    to eager generation so unrelated fitting and replay cannot write to state.
    """

    slots: torch.Tensor
    registers: torch.Tensor
    activity: torch.Tensor

    def __init__(self, d_model: int, model_fingerprint: str, *, n_slots: int = 16,
                 d_mem: int = 256, n_registers: int = 10, dtype: torch.dtype = torch.float32):
        super().__init__()
        dimensions = (n_slots, d_mem, n_registers, d_model)
        if any(type(n) is not int or n < 1 for n in dimensions) or dtype not in (torch.float32, torch.bfloat16):
            raise MemorySurgeryError("Invalid register dimensions or slot dtype")
        self.model_fingerprint = model_fingerprint
        # Re-create the same untrained writer on a receiving session without
        # consuming the caller's sampling RNG.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            self.address = nn.Linear(d_model, n_slots)
            self.value = nn.Linear(d_model, d_mem, bias=False)
            self.write = nn.Linear(d_model, n_registers * 2)
            self.readback = nn.Linear(d_mem + n_registers, d_model, bias=False)
            nn.init.zeros_(self.readback.weight)
        self.register_buffer("slots", torch.zeros(n_slots, d_mem, dtype=dtype), persistent=False)
        self.register_buffer("registers", torch.zeros(n_registers), persistent=False)
        self.register_buffer("activity", torch.zeros(n_registers), persistent=False)

    @property
    def state(self) -> RegisterState:
        return RegisterState(self.slots, self.registers)

    def reset(self) -> None:
        self.slots.zero_()
        self.registers.zero_()
        self.activity.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Read content by key and apply the low-rank residual to every position."""
        attention = self.address(x.to(device=self.slots.device, dtype=torch.float32)).softmax(-1)
        memory = attention @ self.slots.float()
        regs = self.registers.expand(*x.shape[:-1], -1)
        return x + self.readback(torch.cat((memory, regs), dim=-1)).to(x)

    @torch.no_grad()
    def ingest(self, x: torch.Tensor) -> None:
        pooled = x.float().reshape(-1, x.shape[-1]).mean(0).to(self.slots.device)
        weights = self.address(pooled).softmax(-1).unsqueeze(1)
        self.slots.copy_(torch.lerp(self.slots.float(), self.value(pooled).expand_as(self.slots), weights))
        gate, value = self.write(pooled).chunk(2)
        self.activity.copy_(gate >= 0)
        self.registers.copy_(torch.where(gate >= 0, value.tanh(), self.registers))

    @contextmanager
    def transaction(self, cancelled: Callable[[], bool]) -> Iterator[None]:
        saved = self.slots.clone(), self.registers.clone(), self.activity.clone()
        commit = False
        try:
            yield
            commit = not cancelled()
        finally:
            if not commit:
                self.slots.copy_(saved[0])
                self.registers.copy_(saved[1])
                self.activity.copy_(saved[2])

    @contextmanager
    def attached(self, model: Any) -> Iterator[None]:
        """Temporarily read and update this bank at the model's final normalization."""
        def hook(_module: Any, _args: Any, out: torch.Tensor) -> torch.Tensor:
            result = self(out)
            self.ingest(out)
            return result

        handle = sidecar_final_norm(model).register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    def telemetry(self) -> RegisterTelemetry:
        return RegisterTelemetry(register_values=self.registers.tolist(),
                                 slot_norms=self.slots.float().norm(dim=-1).tolist(),
                                 write_gate_activity=self.activity.tolist(),
                                 state_bytes=self.state.state_bytes,
                                 sha256=self.state.digest(self.model_fingerprint))

    def export_state(self) -> bytes:
        """Serialize slots and registers only, leaving the readback weights untouched.

        Safetensors ``__metadata__`` stores ``format_version: "1"``, the
        ``model_fingerprint`` and the state digest ``sha256``.
        """
        meta = {"format_version": "1", "model_fingerprint": self.model_fingerprint,
                "sha256": self.state.digest(self.model_fingerprint)}
        return save({"slots": self.slots.cpu(), "registers": self.registers.cpu()}, metadata=meta)

    def save_state(self, path: str | Path) -> None:
        write_bytes_atomic(Path(path), self.export_state())

    def load_state(self, path: str | Path) -> None:
        self.import_state(Path(path).read_bytes())

    def import_state(self, data: bytes) -> None:
        """Restore both banks after checking shape, dtype, finiteness and safetensors
        ``__metadata__`` (format_version "1", model_fingerprint and sha256).
        Import resets activity and leaves the prototype's readback unchanged.
        """
        try:
            tensors = load(data)
            size = int.from_bytes(data[:8], "little")
            meta = json.loads(data[8:8 + size])["__metadata__"]
            state = RegisterState(tensors["slots"], tensors["registers"])
            if (meta["format_version"] != "1" or meta["model_fingerprint"] != self.model_fingerprint
                    or state.slots.shape != self.slots.shape or state.slots.dtype != self.slots.dtype
                    or state.registers.shape != self.registers.shape or state.registers.dtype != torch.float32
                    or meta["sha256"] != state.digest(self.model_fingerprint)
                    or not torch.isfinite(state.slots).all() or not torch.isfinite(state.registers).all()):
                raise MemorySurgeryError("Register fingerprint, shape, dtype or digest mismatch")
        except (SafetensorError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise MemorySurgeryError("Invalid register safetensors payload") from exc
        self.slots.copy_(state.slots)
        self.registers.copy_(state.registers)
        self.activity.zero_()
