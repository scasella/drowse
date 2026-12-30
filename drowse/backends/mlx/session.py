"""Bridge MLX forwards to the existing session, sampler and CPU read plane.

Only requested residuals and logits cross the array boundary. The modules in
the capture list are hook sites, with no shadow copy of decoder weights.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from torch import nn

from drowse.adapters.errors import AdapterIncompatibleError
from drowse.adapters.loader import Adapter, Site
from drowse.adapters.runtime import AdapterManager, Mount
from drowse.model.fingerprint import model_source_fingerprint
from drowse.steering.hooks import LAST_ROW, OFF, SteeringManager, SteeringPlan
from ..errors import BackendError
from ..mlx_backend import MLXBackend, MLXCache, MLXLoRA


class MLXSteering(SteeringManager):
    def __init__(self, backend: MLXBackend):
        super().__init__()
        self.backend = backend

    def install(
        self, plan: SteeringPlan, model_layers: nn.ModuleList, device: torch.device, dtype: torch.dtype
    ) -> None:
        self.backend.install_program(plan.program)
        self.plan = plan
        self.reset()

    def clear_all(self) -> None:
        self.backend.clear_program()
        super().clear_all()

    def reset(self) -> None:
        super().reset()
        if self.backend.executor:
            self.backend.executor.reset()

    def all_fast_path(self) -> bool:
        return self.plan is None


class MLXAdapters(AdapterManager):
    def bind(self, adapter: Adapter) -> dict[Site, nn.Module]:
        backend: MLXBackend = getattr(self.model, "backend")
        targets = {}
        for key, pair in adapter.factors.items():
            index, _ = key
            try:
                projection = backend.layers[index]
                for part in adapter.paths[key].split("."):
                    projection = getattr(projection, part)
                out_width, in_width = projection.weight.shape
                if hasattr(projection, "bits"):
                    in_width = in_width * 32 // projection.bits
            except (AttributeError, IndexError, ValueError):
                raise AdapterIncompatibleError("Unknown MLX projection") from None
            if (in_width, out_width) != (pair.a.shape[1], pair.b.shape[0]):
                raise AdapterIncompatibleError("MLX projection dimensions do not match adapter")
            targets[key] = getattr(self.model, "model").layers[index]
        return targets

    def _install(self, live: tuple[Mount, ...]) -> None:
        if live == self._live:
            return
        mx = getattr(self.model, "backend").mx
        overlays = tuple(
            MLXLoRA(
                key[0],
                m.adapter.paths[key],
                mx.array(pair.a.T.float().contiguous().numpy()),
                mx.array(pair.b.T.float().contiguous().numpy()),
                pair.scale * m.scale,
                m.positions,
                m.excluded,
            )
            for m in live
            for key, pair in m.selected().items()
        )
        setattr(self.model, "overlays", overlays)
        self._live = live
        self._invalidate()

    def close(self) -> None:
        setattr(self.model, "overlays", ())
        super().close()


class MLXSessionModel(nn.Module):
    def __init__(self, backend: MLXBackend):
        super().__init__()
        self.backend = backend
        info = backend.model_info()
        cfg = dict(backend.config, _name_or_path=info.model_id)
        self.config = SimpleNamespace(**cfg)
        self.generation_config = SimpleNamespace(eos_token_id=cfg.get("eos_token_id"))
        self.quantization_method = info.weight_format
        self.steering = MLXSteering(backend)
        self.overlays: Sequence[MLXLoRA] = ()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(nn.Identity() for _ in range(info.n_layers))
        # Session bookkeeping uses the first parameter for host dtype/device.
        self.host = nn.Parameter(torch.empty(0), requires_grad=False)
        self._drowse_source_fingerprint = (
            model_source_fingerprint(
                info.model_id,
                config=self.config,
                revision=backend.revision,
                device="cpu",
                parameter_dtype=info.weight_format,
            )
            or uuid4().hex
        )
        self.eval()

    def num_parameters(self) -> int:
        return self.backend.parameter_count

    # Pooled fitting stops via a hook. Avoid a full batch of vocabulary rows.
    capture_batch_max = 1
    capture_kwargs = {"logits_to_keep": 1}

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: MLXCache | None = None,
        use_cache: bool = True,
        logits_to_keep: int = 0,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if attention_mask is not None and torch.any(attention_mask[:, 1:] > attention_mask[:, :-1]):
            raise BackendError("MLX capture supports unpadded or right-padded inputs only")
        layers: Any = self.model.layers
        wanted = [i for i, layer in enumerate(layers) if layer._forward_hooks]

        def host(array: Any) -> torch.Tensor:
            return torch.from_numpy(np.array(array.astype(self.backend.mx.float32), copy=True))

        # Split time, never the batch: a hook still receives its complete
        # [batch, time, width] tensor. Only the last chunk ends the prompt.
        batch, length = input_ids.shape
        if not batch or not length:
            raise BackendError("Expected a nonempty prompt")
        chunk = max(1, 512 // batch)
        start_logits = max(length - logits_to_keep, 0) if logits_to_keep else 0
        parts: dict[int, list[torch.Tensor]] = {i: [] for i in wanted}
        logits: list[torch.Tensor] = []
        cache = past_key_values
        for start in range(0, length, chunk):
            stop = min(start + chunk, length)
            frame = self.steering.frame
            if stop < length:
                frame = [OFF if f == LAST_ROW else f for f in frame]
            # A multi-row forward is cold even if the final chunk has one row.
            if length > 1 and self.backend.executor:
                self.backend.executor.reset()
            result = self.backend.forward_step(
                input_ids[:, start:stop].contiguous().numpy(),
                kv_cache=cache,
                frame=frame,
                capture_layers=wanted,
                adapters=self.overlays,
            )
            cache = result.kv_cache
            for i in wanted:
                parts[i].append(host(result.residuals[i]))
            if stop > start_logits:
                logits.append(host(result.logits[:, max(start_logits - start, 0) :, :]))
            del result

        def join(tensors: list[torch.Tensor]) -> torch.Tensor:
            return tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=1)

        for index in wanted:
            layers[index](join(parts[index]))
        return SimpleNamespace(logits=join(logits), past_key_values=cache if use_cache else None)
