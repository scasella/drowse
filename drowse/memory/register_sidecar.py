"""Session-local register memory with transactional eager generation hooks."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import save
from torch import Tensor, nn
from typing_extensions import TypedDict

from drowse.base.atomic import write_bytes_atomic
from drowse.errors import MemorySurgeryError
from drowse.memory.register_v41 import (
    RegisterV41Adapter,
    RegisterV41Config,
    SymState,
    block_input_norm,
    load_register_tensors,
    parse_v41_checkpoint,
    sidecar_final_norm as sidecar_final_norm,
    unit_rms_l2_scale,
    validate_v41_model,
)


class _StopAfterPrefix(Exception):
    """Ingest stops at the input to the tap block."""


def _hidden(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Tensor:
    h = args[0] if args else kwargs.get("hidden_states")
    if not isinstance(h, Tensor) or h.ndim != 3 or h.shape[0] != 1 or not h.shape[1]:
        raise MemorySurgeryError("RegisterLoRA requires a nonempty batch of size 1")
    return h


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
    mode: Literal["prototype", "v41"]
    checkpoint_name: str | None
    checkpoint_sha256: str | None
    tap_layer: int | None
    readback_layers: list[int]
    n_chunks: int
    head_occupancies: list[float]
    register_values: list[float]
    slot_norms: list[float]
    write_gate_activity: list[float]
    state_bytes: int
    sha256: str


class RegisterSidecar(nn.Module):
    """Session-local prototype or checkpoint-backed memory with scoped eager hooks."""

    mode: Literal["prototype", "v41"]
    checkpoint_sha256: str | None
    v41_config: RegisterV41Config | None
    _strict_backbone: bool
    adapter: RegisterV41Adapter
    M: Tensor
    h_alu: Tensor
    n_chunks: Tensor
    slots: torch.Tensor
    registers: torch.Tensor
    activity: torch.Tensor

    def __init__(self, d_model: int, model_fingerprint: str, *, n_slots: int = 16,
                 d_mem: int = 256, n_registers: int = 10, dtype: torch.dtype = torch.float32):
        super().__init__()
        dimensions = (n_slots, d_mem, n_registers, d_model)
        if any(type(n) is not int or n < 1 for n in dimensions) or dtype not in (torch.float32, torch.bfloat16):
            raise MemorySurgeryError("Invalid register dimensions or slot dtype")
        self.mode = "prototype"
        self.v41_config = None
        self.checkpoint_sha256 = None
        self.d_model = d_model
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

    @classmethod
    def from_checkpoint(cls, source: str | Path | bytes, *, model: Any, model_fingerprint: str,
                        strict_backbone: bool = True) -> RegisterSidecar:
        try:
            data = source if isinstance(source, bytes) else Path(source).read_bytes()
        except (OSError, ValueError) as exc:
            raise MemorySurgeryError("Cannot read RegisterLoRA checkpoint") from exc
        cfg, weights, digest = parse_v41_checkpoint(data, model=model, strict_backbone=strict_backbone)
        # This constructor has no prototype layers or parameters.
        bank = cls.__new__(cls)
        nn.Module.__init__(bank)
        bank.mode = "v41"
        bank.model_fingerprint = model_fingerprint
        bank.d_model = cfg.d_model
        bank.v41_config = cfg
        bank._strict_backbone = strict_backbone
        bank.checkpoint_sha256 = digest
        with torch.random.fork_rng(devices=[]):
            bank.adapter = RegisterV41Adapter(cfg)
        bank.adapter.load_state_dict(weights, strict=True)
        bank.requires_grad_(False).eval()
        for name, shape in (("M", (1, cfg.n_heads, cfg.d_v, cfg.d_k)), ("h_alu", (1, 1, cfg.n_ch)),
                            ("n_chunks", (1, 1)), ("activity", (cfg.n_ch,))):
            bank.register_buffer(name, torch.zeros(shape, dtype=torch.float32), persistent=False)
        return bank

    @property
    def state(self) -> RegisterState | SymState:
        if self.checkpoint_sha256 is not None:
            return SymState(self.M, self.h_alu, self.n_chunks, self.checkpoint_sha256)
        return RegisterState(self.slots, self.registers)

    def lineage_digest(self, fingerprint: str) -> str:
        return self.state.digest(fingerprint)

    def validate_model(self, model: Any) -> None:
        if self.v41_config is None:
            sidecar_final_norm(model)
        else:
            validate_v41_model(model, self.v41_config, strict_backbone=self._strict_backbone)

    def _banks(self) -> dict[str, Tensor]:
        if self.v41_config is None:
            return {"slots": self.slots, "registers": self.registers}
        return {"M": self.M, "h_alu": self.h_alu, "n_chunks": self.n_chunks}

    def reset(self) -> None:
        for tensor in self._banks().values():
            tensor.zero_()
        self.activity.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Read content by key and apply the low-rank residual to every position."""
        if self.v41_config is not None:
            raise MemorySurgeryError("Trained readback requires attached decoder hooks")
        attention = self.address(x.to(device=self.slots.device, dtype=torch.float32)).softmax(-1)
        memory = attention @ self.slots.float()
        regs = self.registers.expand(*x.shape[:-1], -1)
        return x + self.readback(torch.cat((memory, regs), dim=-1)).to(x)

    @torch.no_grad()
    def ingest(self, x: torch.Tensor) -> None:
        if self.v41_config is not None:
            raise MemorySurgeryError("Use ingest_tokens for trained RegisterLoRA memory")
        pooled = x.float().reshape(-1, x.shape[-1]).mean(0).to(self.slots.device)
        weights = self.address(pooled).softmax(-1).unsqueeze(1)
        self.slots.copy_(torch.lerp(self.slots.float(), self.value(pooled).expand_as(self.slots), weights))
        gate, value = self.write(pooled).chunk(2)
        self.activity.copy_(gate >= 0)
        self.registers.copy_(torch.where(gate >= 0, value.tanh(), self.registers))

    @contextmanager
    def transaction(self, cancelled: Callable[[], bool]) -> Iterator[None]:
        tensors = (*self._banks().values(), self.activity)
        saved = [t.clone() for t in tensors]
        commit = False
        try:
            yield
            commit = not cancelled()
        finally:
            if not commit:
                for tensor, snapshot in zip(tensors, saved, strict=True):
                    tensor.copy_(snapshot)

    @contextmanager
    def attached(self, model: Any, *, single_turn: bool = False) -> Iterator[None]:
        """Install hooks only for this generation or series of eager forwards."""
        if self.v41_config is not None:
            with self._trained_hooks(model, single_turn=single_turn):
                yield
            return

        def hook(_module: Any, _args: Any, out: Tensor) -> Tensor:
            result = self(out)
            self.ingest(out)
            return result

        with sidecar_final_norm(model).register_forward_hook(hook):
            yield

    @torch.no_grad()
    def _update(self, x_l0: Tensor, x_tap: Tensor) -> None:
        M, h, n, op = self.adapter.update_state(self.M, self.h_alu, self.n_chunks, x_l0, x_tap)
        self.M.copy_(M)
        self.h_alu.copy_(h)
        self.n_chunks.copy_(n)
        self.activity.copy_((op[0] != 0).float())

    @contextmanager
    def _trained_hooks(self, model: Any, *, single_turn: bool, ingest_only: bool = False) -> Iterator[None]:
        cfg = self.v41_config
        if cfg is None:
            raise MemorySurgeryError("Token ingestion requires a trained RegisterLoRA checkpoint")
        layers, final_norm = validate_v41_model(model, cfg, strict_backbone=False)
        adapter, dev = self.adapter, self.M.device
        ctx: dict[str, Any] = {"prefill": True}

        def begin(_mod: nn.Module, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            past = kwargs.get("past_key_values", kwargs.get("cache"))
            if past is not None and callable(getattr(past, "get_seq_length", None)):
                cached = past.get_seq_length() > 0
            else:
                cached = isinstance(past, tuple) and bool(past)
            ctx["prefill"] = not cached or ctx.get("z_mem") is None

        @torch.no_grad()
        def capture_input(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if ctx["prefill"]:
                x0 = block_input_norm(mod)(_hidden(args, kwargs))
                ctx["x_l0_scaled"] = unit_rms_l2_scale(x0).to(dev)

        def readback(layer: int) -> Callable[..., Any]:
            key = f"L{layer}"

            @torch.no_grad()
            def pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                h = _hidden(args, kwargs)
                if layer == cfg.tap_layer:
                    if ctx["prefill"]:
                        x0 = ctx["x_l0_scaled"]
                        tap = unit_rms_l2_scale(block_input_norm(mod)(h)).to(dev)
                        if ingest_only:
                            self._update(x0, tap)
                            raise _StopAfterPrefix
                        # Query the prior state. Decode starts from this same
                        # vector on every step, even after the prompt commits.
                        ctx["z_mem"] = adapter.build_query_readout(self.M, self.h_alu, x0, tap)
                        ctx["pending_ingest"] = (x0, tap)
                    ctx["z_cur"] = ctx["z_mem"]
                if key not in adapter.compute_slots:
                    return None
                z = adapter.compute_slots[key](ctx["z_cur"])
                ctx["z_cur"] = z
                updated = h + adapter.readbacks[key](z, h.to(dev), h.dtype).to(h)
                if args:
                    return (updated, *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": updated}

            return pre

        @torch.no_grad()
        def finish(_mod: nn.Module, _args: tuple[Any, ...], out: Tensor) -> Tensor:
            result = out + adapter.final_readback(ctx["z_cur"], out.to(dev), out.dtype).to(out)
            pending = ctx.pop("pending_ingest", None)
            if pending is not None:
                self._update(*pending)
                ctx["x_l0_scaled"] = None
                ctx["prefill"] = False
            return result

        with ExitStack() as stack:
            stack.callback(ctx.clear)
            if not single_turn:
                stack.enter_context(model.register_forward_pre_hook(begin, with_kwargs=True))
            stack.enter_context(layers[0].register_forward_pre_hook(capture_input, with_kwargs=True))
            targets = {cfg.tap_layer}
            if not ingest_only:
                targets.update(cfg.readback_layers)
            for layer in sorted(targets):
                stack.enter_context(layers[layer].register_forward_pre_hook(readback(layer), with_kwargs=True))
            if not ingest_only:
                stack.enter_context(final_norm.register_forward_hook(finish))
            yield

    @torch.no_grad()
    def ingest_tokens(self, model: Any, input_ids: Tensor) -> None:
        """Ingest one chunk without running the tap block, suffix or LM head."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.numel():
            raise MemorySurgeryError("Expected one nonempty row of token IDs")
        with self._trained_hooks(model, single_turn=True, ingest_only=True):
            try:
                model(input_ids=input_ids.to(device=next(model.parameters()).device, dtype=torch.long), use_cache=False)
            except _StopAfterPrefix:
                return
        raise MemorySurgeryError("Decoder did not reach the RegisterLoRA tap")

    def telemetry(self) -> RegisterTelemetry:
        cfg = self.v41_config
        if cfg is None:
            registers = self.registers
            norms = self.slots.float().norm(dim=-1)
            occupancy = []
        else:
            registers = self.h_alu[0, 0]
            norms = self.M[0].norm(dim=-1).flatten()
            occupancy = (self.M[0] * self.M[0]).sum(dim=(-2, -1)).tolist()
        return RegisterTelemetry(
            mode=self.mode, checkpoint_name=cfg.ckpt_name if cfg else None, checkpoint_sha256=self.checkpoint_sha256,
            tap_layer=cfg.tap_layer if cfg else None, readback_layers=list(cfg.readback_layers) if cfg else [],
            n_chunks=int(self.n_chunks.item()) if cfg else 0, head_occupancies=occupancy,
            register_values=registers.tolist(), slot_norms=norms.tolist(), write_gate_activity=self.activity.tolist(),
            state_bytes=self.state.state_bytes, sha256=self.lineage_digest(self.model_fingerprint),
        )

    def export_state(self) -> bytes:
        """Save only mutable state. SDK readers can ignore the Drowse binding."""
        meta = {"model_fingerprint": self.model_fingerprint, "sha256": self.lineage_digest(self.model_fingerprint)}
        if self.checkpoint_sha256 is None:
            meta["format_version"] = "1"
        else:
            meta.update(format="register_lora_v4_sym_cache", sdk_version="0.4.1",
                        M_shape=json.dumps(list(self.M.shape)), h_alu_shape=json.dumps(list(self.h_alu.shape)),
                        drowse_format_version="2", checkpoint_sha256=self.checkpoint_sha256)
        return save({name: tensor.cpu() for name, tensor in self._banks().items()}, metadata=meta)

    def save_state(self, path: str | Path) -> None:
        write_bytes_atomic(Path(path), self.export_state())

    def load_state(self, path: str | Path) -> None:
        self.import_state(Path(path).read_bytes())

    def import_state(self, data: bytes) -> None:
        """Validate all banks and any binding before changing resident memory."""
        tensors, meta = load_register_tensors(data)
        banks = self._banks()
        if tensors.keys() != banks.keys() or any(
            tensors[k].shape != target.shape or tensors[k].dtype != target.dtype or not torch.isfinite(tensors[k]).all()
            for k, target in banks.items()
        ):
            raise MemorySurgeryError("Invalid register state keys, shape, dtype or values")
        if self.checkpoint_sha256 is None:
            prototype = RegisterState(tensors["slots"], tensors["registers"])
            binding = {"format_version": "1", "model_fingerprint": self.model_fingerprint,
                       "sha256": prototype.digest(self.model_fingerprint)}
        else:
            if meta.get("format") != "register_lora_v4_sym_cache" or tensors["n_chunks"].item() < 0:
                raise MemorySurgeryError("Invalid RegisterLoRA state format or chunk count")
            state = SymState(tensors["M"], tensors["h_alu"], tensors["n_chunks"], self.checkpoint_sha256)
            binding = {"drowse_format_version": "2", "model_fingerprint": self.model_fingerprint,
                       "checkpoint_sha256": self.checkpoint_sha256, "sha256": state.digest(self.model_fingerprint)}
            if binding.keys().isdisjoint(meta):
                binding = {}  # Portable SDK state has no Drowse binding.
        if any(meta.get(key) != value for key, value in binding.items()):
            raise MemorySurgeryError("Register version, model fingerprint, checkpoint or state digest mismatch")
        for key, target in banks.items():
            target.copy_(tensors[key])
        self.activity.zero_()
