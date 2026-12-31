"""The transformers implementation uses the session's existing steering hooks."""

from __future__ import annotations

import copy
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from typing import Any

import torch

from drowse import _core
from drowse.adapters.runtime import LoRAHook, Mount
from drowse.model.arch import get_layers, text_config
from drowse.steering.hooks import SteeringManager, SteeringPlan
from .errors import BackendError
from .protocol import BackendModelInfo, StepOutput, swap_delta_mb, swap_used


class TorchBackend:
    backend_name = "torch"

    def __init__(self, model: Any, manager: SteeringManager | None = None, *, rope_ok: bool | None = None):
        self.model = model
        self.manager = manager or SteeringManager()
        self.layers = get_layers(model)
        self.rope_ok = rope_ok
        self.swap_start = swap_used()
        self.device = next(model.parameters()).device

    def model_info(self) -> BackendModelInfo:
        cfg = text_config(self.model)
        return BackendModelInfo(
            getattr(self.model.config, "_name_or_path", "unknown"),
            len(self.layers),
            cfg.hidden_size,
            cfg.vocab_size,
            bool(getattr(self.model, "is_quantized", False)),
            str(getattr(self.model, "quantization_method", None) or next(self.model.parameters()).dtype),
            sum(p.nbytes for p in self.model.parameters()),
        )

    def install_program(self, program: _core.Program) -> None:
        if any(program.units(i) for i in program.layers()):
            raise BackendError("Unit writes require the session's bound unit sites")
        if program.n_layers != len(self.layers) or program.d_model not in (0, text_config(self.model).hidden_size):
            raise BackendError("Program dimensions do not match the loaded decoder")
        self.manager.install(SteeringPlan(program), self.layers, self.device, next(self.model.parameters()).dtype)

    def clear_program(self) -> None:
        self.manager.clear_all()

    @torch.inference_mode()
    def forward_step(
        self,
        input_ids: Any,
        *,
        kv_cache: Any = None,
        frame: Sequence[int] | None = None,
        capture_layers: Sequence[int] = (),
        adapters: Sequence[Mount] = (),
    ) -> StepOutput:
        if any(type(i) is not int or not 0 <= i < len(self.layers) for i in capture_layers):
            raise BackendError("Capture layer outside decoder")
        captured: dict[int, Any] = {}
        if kv_cache is None:
            self.manager.reset()
        self.manager.set_frame(frame)
        with ExitStack() as stack:
            for mount in adapters:
                if mount.enabled:
                    for key, factors in mount.selected().items():
                        hook = LoRAHook(factors, mount)
                        if kv_cache is not None and (mount.positions is not None or mount.excluded):
                            hook.offset = (
                                kv_cache.get_seq_length() if hasattr(kv_cache, "get_seq_length")
                                else kv_cache[0][0].shape[-2]
                            )
                        stack.callback(mount.targets[key].register_forward_hook(hook).remove)
            for i in capture_layers:

                def capture(module: Any, inputs: Any, out: Any, layer: int = i) -> None:
                    captured[layer] = (out[0] if isinstance(out, tuple) else out).clone()

                stack.callback(self.layers[i].register_forward_hook(capture).remove)
            result = self.model(
                input_ids=torch.as_tensor(input_ids, device=self.device, dtype=torch.long),
                past_key_values=kv_cache,
                use_cache=True,
            )
        return StepOutput(result.logits, result.past_key_values, captured)

    @torch.inference_mode()
    def prefix_cache_snapshot(self, kv_cache: Any) -> Any:
        return copy.deepcopy(kv_cache)

    def prefix_cache_restore(self, kv_cache: Any, snapshot: Any) -> Any:
        return self.prefix_cache_snapshot(snapshot)

    def health(self) -> dict[str, Any]:
        import psutil

        mem = psutil.Process().memory_info()
        peak = getattr(mem, "peak_wset", None)
        if sys.platform != "win32":
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        return dict(
            backend=self.backend_name,
            device=str(self.device),
            active_ram_bytes=mem.rss,
            peak_ram_bytes=peak,
            swap_delta_mb=swap_delta_mb(self.swap_start),
            kv_policy="default",
            rope_canary_ok=self.rope_ok,
        )
