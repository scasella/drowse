"""Grouped int4 KV storage. Pass mlx.core as xp for device arrays."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from drowse.base.integrity import canonical_json
from .errors import BackendError


@dataclass(frozen=True)
class GTKVPolicy:
    group_size: int = 32

    def __post_init__(self) -> None:
        if self.group_size not in (32, 64) or type(self.group_size) is not int:
            raise BackendError("GT-KV group_size must be 32 or 64")

    @property
    def kv_policy_digest(self) -> str:
        return kv_policy_digest(self)


def kv_policy_digest(policy: GTKVPolicy | None = None) -> str:
    """Hash the canonical policy for cache identity.

    ``kv_policy_digest(None)`` hashes ``{"format": "fp16"}`` as the sentinel
    for uncompressed KV, even when the model uses bf16.
    """
    spec = (
        {"format": "fp16"}
        if policy is None
        else {
            "format": "gt-kv-4bit",
            "version": 1,
            "group_size": policy.group_size,
            "rotation": "so4-half-sum",
            "scale": "fp16",
            "codes": "symmetric-cubic-0.3",
        }
    )
    return hashlib.sha256(canonical_json(spec)).hexdigest()


@dataclass(frozen=True)
class PackedKV:
    codes: Any
    scales: Any
    dtype: Any
    policy: GTKVPolicy

    def __deepcopy__(self, memo: dict[int, Any]) -> PackedKV:
        # Both backend snapshots and PrefixCache borrows fork the layer
        # buffers. The immutable MLX dtype cannot be pickled.
        return PackedKV(copy.deepcopy(self.codes, memo), copy.deepcopy(self.scales, memo), self.dtype, self.policy)

    @property
    def nbytes(self) -> int:
        return self.codes.nbytes + self.scales.nbytes


def _namespace(x: Any, xp: Any) -> Any:
    if xp is None and type(x).__module__.startswith("torch"):
        import torch

        return torch
    if xp is None and type(x).__module__.startswith("mlx."):
        from .mlx import core

        return core()
    if xp is None and not isinstance(x, np.ndarray):
        raise BackendError("Supply the array namespace via xp for device KV")
    return np if xp is None else xp


def _sum_pairs(x: Any) -> Any:
    # Fixed association avoids different fp16 scale rounding across devices.
    while x.shape[-1] > 1:
        x = x[..., ::2] + x[..., 1::2]
    return x


def _level(index: Any) -> Any:
    # Symmetric companding gives finer spacing near zero. The outer
    # reconstruction values are still ±7.5 times the fitted scale.
    t = index - 7.5
    return t * (0.7 + (0.3 / 7.5**2) * t * t)


def _indices(x: Any, scale: Any, xp: Any) -> Any:
    v = x / xp.clip(scale, 2**-24, 65504.0)
    mag = xp.abs(v)
    level = xp.zeros_like(mag)
    for i in range(8, 15):
        threshold = (_level(i) + _level(i + 1)) * 0.5
        level = level + _cast(mag >= threshold, xp.float32)
    return xp.where(v < 0, 7 - level, 8 + level)


def _rotate(x: Any, xp: Any) -> Any:
    # Reflect each quartet in its mean (normalized Hadamard), and swap
    # two components to obtain determinant +1. These operations commute, so the inverse is identical.
    y = x.reshape((*x.shape[:-1], x.shape[-1] // 4, 4))
    y = _sum_pairs(y) * 0.5 - y
    return xp.stack([y[..., 1], y[..., 0], y[..., 2], y[..., 3]], axis=-1).reshape(x.shape)


def _cast(x: Any, dtype: Any) -> Any:
    return x.astype(dtype) if hasattr(x, "astype") else x.to(dtype)


def pack_kv_gt4(x: Any, policy: GTKVPolicy = GTKVPolicy(), *, xp: Any = None) -> PackedKV:
    """Pack floating KV into two 4-bit codes per byte and one fp16 scale per group.

    The nonempty last dimension must be divisible by the power-of-two
    ``group_size`` (32 or 64). MLX passes only newly appended positions so
    historical entries never accumulate requantization error.
    """
    xp = _namespace(x, xp)
    g = policy.group_size
    if not x.shape or not x.shape[-1] or x.shape[-1] % g or "float" not in str(x.dtype):
        raise BackendError(f"Expected floating-point KV with head width divisible by {g}")
    grouped = _rotate(_cast(x, xp.float32), xp).reshape((*x.shape[:-1], x.shape[-1] // g, g))
    # Fit a symmetric 16-level grid to each group. One least-squares
    # refinement reduces distortion from rounding the non-extreme samples.
    peak = (
        xp.amax(xp.abs(grouped), axis=-1, keepdims=True)
        if hasattr(xp, "amax")
        else xp.max(xp.abs(grouped), axis=-1, keepdims=True)
    )

    values = _level(_indices(grouped, peak / 7.5, xp))
    scale = _sum_pairs(grouped * values) / _sum_pairs(values * values)
    scale = _cast(xp.clip(scale, 0.0, 65504.0), xp.float16)
    levels = _cast(_indices(grouped, _cast(scale, xp.float32), xp), xp.uint8).reshape(x.shape)
    codes = _cast(levels[..., ::2] | (levels[..., 1::2] << 4), xp.uint8)
    return PackedKV(codes, scale[..., 0], x.dtype, policy)


def unpack_kv_gt4(packed: PackedKV, *, xp: Any = None) -> Any:
    """Reconstruct every packed position in the original shape and floating dtype.

    MLX attention fetches the full history at each step, so unpacking costs
    O(T) per layer even when the write added just one token.
    """
    codes, scales = packed.codes, packed.scales
    xp = _namespace(codes, xp)
    pairs = xp.stack([codes & 15, codes >> 4], axis=-1)
    q = _level(_cast(pairs, xp.float32).reshape((*scales.shape, packed.policy.group_size)))
    data = (q * scales[..., None]).reshape((*codes.shape[:-1], codes.shape[-1] * 2))
    return _cast(_rotate(data, xp), packed.dtype)
