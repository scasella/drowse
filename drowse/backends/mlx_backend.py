"""Native mlx-lm decoder, with transient block and projection wrappers."""

from __future__ import annotations

import copy
import os
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from typing import Any

from packaging.version import Version

from drowse import _core
from . import mlx
from .errors import BackendError, BackendUnavailableError
from .gtkv import GTKVPolicy, PackedKV, kv_policy_digest, pack_kv_gt4, unpack_kv_gt4
from .program_exec import ArrayOps, ProgramExecutor
from .protocol import BackendModelInfo, StepOutput, swap_delta_mb, swap_used


MAX_FORWARD_TOKENS = 512
_MIN_UNGUARDED_MLX_VERSION = "0.32.0"


@dataclass(frozen=True)
class MLXLoRA:
    layer: int
    path: str
    a: Any
    b: Any
    scale: float
    positions: tuple[int, ...] | None = None
    excluded: tuple[int, ...] = ()


class ModuleWrapper:
    def __init__(self, base: Any, apply: Any):
        self.base, self.apply = base, apply

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        return self.apply(x, self.base(x, *args, **kwargs))


_Wrapper = ModuleWrapper


def _rope_check(mx: Any, guarded: bool) -> bool:
    x = mx.ones((2, 2, 1, 64), dtype=mx.float32)

    def rotate(t: Any, offset: Any) -> Any:
        return mx.fast.rope(t, 64, traditional=False, base=10000.0, scale=1.0, offset=offset)

    singles = mx.concatenate([rotate(x[i : i + 1], pos) for i, pos in enumerate((1, 17))], axis=0)
    pair = _row_rope(mx, rotate, x, mx.array([1, 17])) if guarded else rotate(x, mx.array([1, 17]))
    return bool(mx.allclose(pair, singles, atol=1e-5).item())


def _row_rope(mx: Any, rope: Any, x: Any, offset: Any = 0) -> Any:
    if x.shape[0] == 1 or x.shape[-2] != 1:
        return rope(x, offset=offset)
    return mx.concatenate(
        [
            rope(x[i : i + 1], offset=offset[i : i + 1] if getattr(offset, "ndim", 0) else offset)
            for i in range(x.shape[0])
        ],
        axis=0,
    )


def _compressed_cache(mx: Any, cache_type: Any, policy: GTKVPolicy) -> Any:
    """Keep only packed K/V between calls. Quantize just the appended positions."""

    class Cache(cache_type):
        def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
            def append(old: PackedKV | None, x: Any) -> PackedKV:
                part = pack_kv_gt4(x, policy, xp=mx)
                if old is None:
                    return part
                return PackedKV(
                    mx.concatenate([old.codes, part.codes], axis=2),
                    mx.concatenate([old.scales, part.scales], axis=2),
                    x.dtype,
                    policy,
                )

            self.keys = append(self.keys, keys)
            self.values = append(self.values, values)
            self.offset += keys.shape[2]
            return self.keys_and_values()

        def keys_and_values(self) -> tuple[Any, Any]:
            return unpack_kv_gt4(self.keys, xp=mx), unpack_kv_gt4(self.values, xp=mx)

        def is_trimmable(self) -> bool:
            return False

    return Cache()


@dataclass
class MLXCache:
    layers: list[Any]
    policy_digest: str
    length: int = 0

    def get_seq_length(self) -> int:
        return self.length

    def arrays(self) -> Iterator[Any]:
        """Live buffers to materialize between chunks when logits are skipped."""
        def buffers(value: Any) -> Iterator[Any]:
            if isinstance(value, PackedKV):
                yield from buffers((value.codes, value.scales))
            elif isinstance(value, (list, tuple)):
                for part in value:
                    yield from buffers(part)
            elif value is not None and hasattr(value, "shape"):
                yield value

        def cache_buffers(cache: Any) -> Iterator[Any]:
            if (subcaches := getattr(cache, "caches", None)) is not None:
                for child in subcaches:
                    yield from cache_buffers(child)
            elif hasattr(cache, "keys") or hasattr(cache, "values"):
                # KV state accessors can fail on empty or packed buffers.
                yield from buffers((getattr(cache, "keys", None), getattr(cache, "values", None)))
            else:
                yield from buffers(getattr(cache, "state", None))

        for layer in self.layers:
            yield from cache_buffers(layer)


class MLXBackend:
    """Run an mlx-lm decoder with optional GT-KV storage for full attention.

    GT-KV quantizes only new positions on write. The packed cache between
    steps and in snapshots is roughly 3.5–4× smaller than 16-bit KV. Without
    a fused quantized attention kernel, each decode step unpacks the full
    history [0..T] to the original dtype (typically fp16 or bf16), costing
    O(T) dequantization per layer.
    """

    backend_name = "mlx"

    def __init__(self, model_id: str, *, kv_policy: GTKVPolicy | None = None, trust_remote_code: bool | None = None):
        self.swap_start = swap_used()
        self.mx, lm, self.cache_module, flatten = mlx.dependencies()
        self.guarded = Version(self.mx.__version__) < Version(_MIN_UNGUARDED_MLX_VERSION)
        try:
            self.rope_ok = _rope_check(self.mx, self.guarded)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise BackendUnavailableError(
                f"MLX RoPE unavailable. Upgrade mlx to >={_MIN_UNGUARDED_MLX_VERSION}"
            ) from exc
        if not self.rope_ok:
            raise BackendUnavailableError(
                f"MLX RoPE batch row check failed. Upgrade mlx to >={_MIN_UNGUARDED_MLX_VERSION}"
            )
        from drowse.model.fingerprint import pinned_revision

        self.revision = pinned_revision(model_id)
        if trust_remote_code is None:
            trust_remote_code = os.getenv("DROWSE_TRUST_REMOTE_CODE", "").lower() in {"true", "1", "yes", "on"}
        if type(trust_remote_code) is not bool:
            raise BackendError("trust_remote_code must be a boolean")
        try:
            self.model, self.tokenizer, cfg = lm.load(
                model_id,
                return_config=True,
                revision=self.revision,
                trust_remote_code=trust_remote_code,
                tokenizer_config={"trust_remote_code": trust_remote_code},
            )
        except (ValueError, TypeError, ImportError, OSError) as exc:
            raise BackendError("Cannot load checkpoint. Check the path and mlx-lm architecture support") from exc
        # mlx-lm wraps HF tokenizers for streaming. The session needs the
        # callable original to batch encode and render via its own grammar.
        if not callable(self.tokenizer):
            self.tokenizer = self.tokenizer._tokenizer
        self.config = cfg
        if "Y2kSwaForCausalLM" in cfg.get("architectures", []) and "y2k_swa" not in type(self.model).__module__:
            raise BackendError("Relic requires an mlx-lm build with the native y2k_swa decoder")
        layers = getattr(self.model, "layers", None)
        if not isinstance(layers, list) or not layers:
            raise BackendError("Expected an mlx-lm decoder with a mutable list of blocks")
        self.layers: list[Any] = layers
        quant = cfg.get("quantization") or cfg.get("quantization_config")
        fmt = cfg.get("weight_format") or (f"mlx-{quant.get('bits', 'mixed')}bit" if quant else "mlx")
        weights = list(flatten(self.model.parameters()))
        self.info = BackendModelInfo(
            model_id,
            len(self.layers),
            cfg["hidden_size"],
            cfg["vocab_size"],
            bool(quant),
            fmt,
            sum(v.nbytes for _, v in weights),
        )
        self.parameter_count = sum(v.size for _, v in weights)
        self.cache_dtype = "bf16" if any("bfloat16" in str(v.dtype) for _, v in weights) else "fp16"
        self.kv_policy = kv_policy
        self.executor: ProgramExecutor | None = None

    def model_info(self) -> BackendModelInfo:
        return self.info

    def health(self) -> dict[str, Any]:
        return dict(
            backend="mlx",
            device="metal",
            active_ram_bytes=self.mx.get_active_memory(),
            peak_ram_bytes=self.mx.get_peak_memory(),
            swap_delta_mb=swap_delta_mb(self.swap_start),
            kv_policy="gt-kv-4bit" if self.kv_policy else self.cache_dtype,
            rope_canary_ok=self.rope_ok,
            rope_guard=self.guarded,
        )

    def install_program(self, program: _core.Program) -> None:
        if program.n_layers != self.info.n_layers or program.d_model not in (0, self.info.d_model):
            raise BackendError("Program dimensions do not match the MLX decoder")
        self.executor = ProgramExecutor(program, ArrayOps(self.mx))

    def clear_program(self) -> None:
        self.executor = None

    def clear_cache(self) -> None:
        clear = getattr(self.mx, "clear_cache", None)
        if not callable(clear):
            clear = getattr(getattr(self.mx, "metal", None), "clear_cache", None)
        if callable(clear):
            clear()

    def new_cache(self) -> MLXCache:
        caches = self.cache_module.make_prompt_cache(self.model)
        if self.kv_policy:
            if any(type(c) is not self.cache_module.KVCache for c in caches):
                raise BackendError("GT-KV requires full attention KV caches on every block")
            caches = [_compressed_cache(self.mx, type(c), self.kv_policy) for c in caches]
        return MLXCache(caches, kv_policy_digest(self.kv_policy))

    def prefix_cache_snapshot(self, kv_cache: MLXCache) -> MLXCache:
        if kv_cache.policy_digest != kv_policy_digest(self.kv_policy):
            raise BackendError("MLX cache policy mismatch")
        return copy.deepcopy(kv_cache)

    def prefix_cache_restore(self, kv_cache: MLXCache | None, snapshot: MLXCache) -> MLXCache:
        return self.prefix_cache_snapshot(snapshot)

    def _overlay(self, stack: ExitStack, adapter: MLXLoRA, offset: int) -> None:
        self.apply_adapter_overlay(stack, adapter, offset)

    def apply_adapter_overlay(self, stack: ExitStack, adapter: MLXLoRA, offset: int) -> None:
        mx = self.mx
        if type(adapter.layer) is not int or not 0 <= adapter.layer < len(self.layers):
            raise BackendError("MLX LoRA layer outside decoder")
        parts = adapter.path.split(".") if type(adapter.path) is str else []
        if not parts or any(not part.isidentifier() or part.startswith("_") for part in parts):
            raise BackendError("Expected a dotted MLX LoRA projection path")
        parent = self.layers[adapter.layer]
        *path, name = parts
        try:
            for part in path:
                parent = getattr(parent, part)
            base = getattr(parent, name)
        except (AttributeError, IndexError) as exc:
            raise BackendError(f"Missing MLX LoRA projection L{adapter.layer}.{adapter.path}") from exc
        if not callable(base):
            raise BackendError("MLX LoRA target must be a callable projection")

        def add(x: Any, y: Any) -> Any:
            delta = (x @ adapter.a @ adapter.b) * adapter.scale
            if adapter.positions is not None or adapter.excluded:
                mask = mx.array(
                    [
                        (adapter.positions is None or p in adapter.positions) and p not in adapter.excluded
                        for p in range(offset, offset + x.shape[-2])
                    ]
                )
                delta = delta * mask[:, None]
            return (y + delta).astype(y.dtype)

        try:
            setattr(parent, name, ModuleWrapper(base, add))
        except AttributeError as exc:
            raise BackendError("MLX LoRA projection is read-only") from exc
        stack.callback(setattr, parent, name, base)

    def forward_step(
        self,
        input_ids: Any,
        *,
        kv_cache: MLXCache | None = None,
        frame: Sequence[int] | None = None,
        capture_layers: Sequence[int] = (),
        adapters: Sequence[MLXLoRA] = (),
        logits_to_keep: int | None = None,
        eval_cache: bool = True,
    ) -> StepOutput:
        """Run one chunk, optionally retaining only the last N logit rows.

        ``logits_to_keep=0`` skips evaluation of the lazy LM head entirely and
        returns no logits. Use ``None`` for all rows, which the HF-style
        ``MLXSessionModel.forward`` requests with zero.
        """
        if logits_to_keep is not None and (type(logits_to_keep) is not int or logits_to_keep < 0):
            raise BackendError("logits_to_keep must be a nonnegative integer or None")
        mx = self.mx
        ids = mx.array(input_ids, dtype=mx.int32)
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= MAX_FORWARD_TOKENS:
            raise BackendError(f"Expected [batch, tokens] with 1–{MAX_FORWARD_TOKENS} tokens per MLX forward")
        if any(type(i) is not int or not 0 <= i < len(self.layers) for i in capture_layers):
            raise BackendError("Capture layer outside decoder")
        capture_set = set(capture_layers)
        cache = self.new_cache() if kv_cache is None else kv_cache
        if cache.policy_digest != kv_policy_digest(self.kv_policy):
            raise BackendError("MLX cache policy mismatch")
        executor = self.executor
        if executor and kv_cache is None:
            executor.reset()
        captured: dict[int, Any] = {}
        with ExitStack() as stack:
            for adapter in adapters:
                self.apply_adapter_overlay(stack, adapter, cache.length)
            if self.guarded and ids.shape[0] > 1 and ids.shape[1] == 1:
                for layer in self.layers:
                    attn = getattr(layer, "self_attn", None)
                    if attn is None or not hasattr(attn, "rope"):
                        raise BackendError("Upgrade mlx for batched single-token forwards on this decoder")

                    stack.callback(setattr, attn, "rope", attn.rope)
                    attn.rope = partial(_row_rope, mx, attn.rope)
            for i in capture_set.union(executor.layers if executor else ()):
                if not 0 <= i < len(self.layers):
                    raise BackendError("Capture layer outside decoder")

                def post(x: Any, h: Any, index: int = i) -> Any:
                    if executor:
                        h = executor.apply(index, h, frame)
                    if index in capture_set:
                        captured[index] = h
                    return h

                stack.callback(self.layers.__setitem__, i, self.layers[i])
                self.layers[i] = ModuleWrapper(self.layers[i], post)
            logits = self.model(ids, cache=cache.layers)
            if logits_to_keep == 0:
                logits = None
                to_eval = list(captured.values())
                if eval_cache:
                    to_eval.extend(cache.arrays())
                if to_eval:
                    mx.eval(*to_eval)
            else:
                if logits_to_keep is not None:
                    logits = logits[:, -logits_to_keep:, :]
                mx.eval(logits, *captured.values())
        cache.length += ids.shape[1]
        return StepOutput(logits, cache, captured)
