"""Residual programs on NumPy and MLX. All arrays are lowered once at install."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from drowse import _core
from .errors import BackendError
from .charts import Chart

OFF, EVERY_ROW, LAST_ROW = range(3)


@dataclass(frozen=True)
class ArrayOps:
    xp: Any = np

    def lower(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: self.lower(v) for k, v in value.items()}
        if isinstance(value, np.ndarray):
            return self.xp.array(value, dtype=np.float64 if self.xp is np else self.xp.float32)
        return value

    def norm(self, x: Any) -> Any:
        return self.xp.sqrt(self.xp.sum(x * x, axis=-1, keepdims=True))


def _affine(h: Any, w: dict[str, Any]) -> Any:
    out = h if w["push"] is None else h + w["push"]
    a = w["ablate"]
    if a is not None:
        q = h @ a["read"].T - a["mean_proj"]
        out = out - (q * a["scale"]) @ a["write"]
    return out


class _Surface:
    """Damped foot solve and principal-angle transport in local chart coordinates."""

    def __init__(self, ops: ArrayOps, w: dict[str, Any]):
        self.ops, self.w = ops, w
        self.xp = ops.xp
        self.n = w["origin"].shape[-1]
        self.chart = Chart(ops.xp, w["domain"], self.n)

    def jet(self, p: Any) -> tuple[Any, Any, Any]:
        xp, w = self.xp, self.w
        coords, tangent = self.chart.embed(p)
        z = (coords - w["coord_offset"]) / w["coord_scale"]
        diff = z[..., None, :] - w["node_params"]
        r = self.ops.norm(diff)
        radial = (r * r * r)[..., 0]
        poly, weights = w["poly_coeffs"], w["rbf_weights"]
        value = radial @ weights + poly[0] + z @ poly[1:]
        grad = (weights.T @ (3 * r * diff) + poly[1:].T) / w["coord_scale"]
        sigma = 0.0
        if w["sigma_rbf_weights"] is not None:
            sp = w["sigma_poly_coeffs"].reshape((-1, 1))
            sigma = xp.exp(radial @ w["sigma_rbf_weights"].reshape((-1, 1)) + sp[0] + z @ sp[1:])
        return value, grad @ tangent, sigma

    def step(self, jac: Any, diff: Any) -> Any:
        xp = self.xp
        jt = xp.swapaxes(jac, -2, -1)
        gram = jt @ jac
        rhs = jt @ diff[..., None]
        diag = xp.stack([gram[..., i, i] for i in range(self.n)], axis=-1)
        reg = self.w["damping"] * xp.maximum(diag, 1e-9) + 1e-9
        if self.n == 1:
            return rhs[..., 0] / (diag + reg)
        if self.n == 2:
            a, b, d = gram[..., 0, 0] + reg[..., 0], gram[..., 0, 1], gram[..., 1, 1] + reg[..., 1]
            x, y = rhs[..., 0, 0], rhs[..., 1, 0]
            return xp.stack([d * x - b * y, a * y - b * x], axis=-1) / (a * d - b * b)[..., None]
        a = gram + xp.eye(self.n) * reg[..., None]
        options = {} if xp is np else {"stream": xp.cpu}
        return xp.linalg.solve(a, rhs, **options)[..., 0]

    def transport(self, v: Any, old: Any, new: Any) -> Any:
        xp = self.xp

        def frame(j: Any) -> Any:
            cols = []
            for i in range(self.n):
                u = j[..., i]
                for prev in cols:
                    u = u - prev * xp.sum(prev * u, axis=-1, keepdims=True)
                norm = self.ops.norm(u)
                cols.append(xp.where(norm > 1e-6, u / xp.maximum(norm, 1e-6), 0.0))
            return xp.stack(cols, axis=-1)

        a, b = frame(old), frame(new)
        overlap = xp.swapaxes(a, -2, -1) @ b
        if self.n == 1:
            b = xp.where(overlap < 0, -b, b)
            c = xp.abs(overlap)
        elif self.n == 2:
            # Closed-form SVD of the overlap, avoiding a CPU stream switch.
            gram = xp.swapaxes(overlap, -2, -1) @ overlap
            angle = 0.5 * xp.arctan2(2 * gram[..., 0, 1], gram[..., 0, 0] - gram[..., 1, 1])
            cs, sn = xp.cos(angle), xp.sin(angle)
            pair = self.chart.stack
            right = pair(pair(cs, sn), pair(-sn, cs))
            mv = overlap @ right
            norm = self.ops.norm(mv[..., 0])
            first = xp.where(norm > 1e-6, mv[..., 0] / xp.maximum(norm, 1e-6), xp.eye(2)[0])
            perp = pair(-first[..., 1], first[..., 0])
            signed = self.chart.dot(perp, mv[..., 1])
            left = pair(first, xp.where(signed < 0, -perp, perp))
            a, b = a @ left, b @ right
            c = pair(norm, xp.abs(signed))
        else:
            options = {} if xp is np else {"stream": xp.cpu}
            u, singular, vt = xp.linalg.svd(overlap, **options)
            a, b = a @ u, b @ xp.swapaxes(vt, -2, -1)
            c = singular[..., None, :]
        # Stable planar rotation expressed without dividing by sin(theta).
        # K = b aᵀ - a bᵀ, R = I + K + K²/(1+c) on each principal plane.
        va = xp.sum(a * v[..., None], axis=-2, keepdims=True)
        vb = xp.sum(b * v[..., None], axis=-2, keepdims=True)
        change = b * va - a * vb + (b * (c * va - vb) - a * (va - c * vb)) / (1 + c)
        return v + xp.sum(change, axis=-1)

    def apply(self, h: Any, seed: Any) -> tuple[Any, Any]:
        xp, w = self.xp, self.w
        q = (h - w["mean"]) @ w["read"].T
        p = xp.broadcast_to(w["origin"], (*h.shape[:-1], self.n)) if seed is None else seed
        for _ in range(w["cold_steps"] if seed is None else w["warm_steps"]):
            value, jac, _ = self.jet(p)
            p = self.chart.retract(p, self.step(jac, q - value))
        foot, old, sigma = self.jet(p)
        residual = q - foot
        if w["along"]:
            foot, new, sigma = self.jet(self.chart.translate(p, w["origin"], w["target"], w["along"]))
            residual = self.transport(residual, old, new)
        if w["onto"]:
            shrink = xp.maximum(0.0, 1 - sigma / xp.maximum(self.ops.norm(residual), 1e-6))
            residual = residual * (1 - w["onto"] * shrink)
        out = h + (foot + residual - q) @ w["basis"]
        cap = w["norm_cap"] * self.ops.norm(h) / xp.maximum(self.ops.norm(out), 1e-6)
        return out * xp.minimum(cap, 1.0), p[..., -1:, :]


class ProgramExecutor:
    def __init__(self, program: _core.Program, ops: ArrayOps = ArrayOps()):
        self.ops, self.program = ops, program
        self.rest = program.frame()
        self.feet: dict[int, Any] = {}
        self.layers: dict[int, list[tuple[dict[str, Any], _Surface | None]]] = {}
        for layer in program.layers():
            if program.units(layer):
                raise BackendError("The array backend accepts residual writes only")
            self.layers[layer] = []
            for raw in sorted(program.residual(layer), key=lambda w: w["kind"] == "affine"):
                w = ops.lower(raw)
                self.layers[layer].append((w, _Surface(ops, w) if w["kind"] == "curved" else None))

    def reset(self) -> None:
        self.feet.clear()

    def apply(self, layer: int, hidden: Any, frame: Sequence[int] | None = None) -> Any:
        if hidden.ndim < 2:
            raise BackendError("hidden state must have at least 2 dimensions")
        if hidden.shape[-2] == 0 or hidden.size == 0:
            return hidden
        frame = self.rest if frame is None else frame
        if len(frame) != len(self.rest) or any(f not in (OFF, EVERY_ROW, LAST_ROW) for f in frame):
            raise BackendError("Invalid program control frame")
        xp = self.ops.xp
        for w, surface in self.layers.get(layer, ()):
            fire = frame[w["control"]]
            if fire == OFF:
                continue
            h = hidden[..., -1:, :] if fire == LAST_ROW else hidden
            h = h.astype(np.float64 if xp is np else xp.float32)
            if surface is None:
                out = _affine(h, w)
            else:
                slot = w["foot"]
                seed = self.feet.get(slot)
                if seed is not None and seed.shape[:-1] != hidden.shape[:-1]:
                    seed = None
                out, self.feet[slot] = surface.apply(h, seed)
            out = out.astype(hidden.dtype)
            hidden = xp.concatenate([hidden[..., :-1, :], out], axis=-2) if fire == LAST_ROW else out
        return hidden
