"""Array versions of fit/domain.rs charts, including local tangent steps."""

from __future__ import annotations

import math
from typing import Any


class Chart:
    def __init__(self, xp: Any, spec: dict[str, Any], n: int):
        self.xp, self.kind, self.n = xp, spec["type"], n
        self.axes = spec.get("axes", [])

    def stack(self, *values: Any) -> Any:
        return self.xp.stack(values, axis=-1)

    def dot(self, a: Any, b: Any) -> Any:
        return self.xp.sum(a * b, axis=-1, keepdims=True)

    def normalize(self, a: Any) -> Any:
        return a / self.xp.maximum(self.xp.sqrt(self.dot(a, a)), 1e-9)

    def canonical(self, e: Any) -> Any:
        xp = self.xp
        pivot = xp.argmax(xp.abs(e), axis=-1, keepdims=True)
        return xp.where(xp.take_along_axis(e, pivot, axis=-1) < 0, -e, e)

    def sphere(self, p: Any) -> Any:
        xp = self.xp
        coords = []
        r = xp.ones_like(p[..., 0])
        for i in range(self.n):
            coords.append(r * xp.cos(p[..., i]))
            r = r * xp.sin(p[..., i])
        e = self.stack(*coords, r)
        return self.canonical(e) if self.kind == "projective" else e

    def exp(self, e: Any, v: Any) -> Any:
        xp = self.xp
        theta = xp.sqrt(self.dot(v, v))
        x = xp.cos(theta) * e + xp.sin(theta) * self.normalize(v)
        if self.kind == "projective":
            x = self.canonical(x)
        angles = [xp.arctan2(xp.sqrt(xp.sum(x[..., i + 1 :] ** 2, axis=-1)), x[..., i]) for i in range(self.n - 1)]
        return self.stack(*angles, xp.arctan2(x[..., -1], x[..., -2]) % math.tau)

    def frame(self, e: Any) -> Any:
        xp = self.xp
        if self.kind == "projective":

            def cross(a: Any, b: Any) -> Any:
                return self.stack(
                    *(
                        a[..., (i + 1) % 3] * b[..., (i + 2) % 3] - a[..., (i + 2) % 3] * b[..., (i + 1) % 3]
                        for i in range(3)
                    )
                )

            axis = xp.eye(3)[xp.argmin(xp.abs(e), axis=-1)]
            first = self.normalize(cross(e, axis))
            return self.stack(first, cross(e, first))
        # Drop the pivot column of the Householder reflector.
        pivot = xp.argmax(xp.abs(e), axis=-1)
        unit = xp.eye(self.n + 1)[pivot]
        u = e + xp.where(self.dot(e, unit) < 0, -unit, unit)
        cols = xp.arange(self.n)
        indices = cols + (cols >= pivot[..., None])
        selected = xp.swapaxes(xp.eye(self.n + 1)[indices], -2, -1)
        return (
            selected
            - 2 * u[..., None] * xp.take_along_axis(u, indices, axis=-1)[..., None, :] / self.dot(u, u)[..., None]
        )

    def embed(self, p: Any) -> tuple[Any, Any]:
        """Embedded coordinates and derivative in the local frame."""
        xp = self.xp
        if self.kind == "sphere":
            e = self.sphere(p)
            return e, self.frame(e)
        if self.kind == "projective":
            e = self.sphere(p)
            x, y, z = (e[..., i] for i in range(3))
            r, t = math.sqrt(2), math.sqrt(6)
            # Veronese map is quadratic, so its value is J(e)e/2.
            zero = xp.zeros_like(x)
            jac = self.stack(
                self.stack(r * x, 2 * x / t, r * y, r * z, zero),
                self.stack(-r * y, 2 * y / t, r * x, zero, r * z),
                self.stack(zero, -4 * z / t, zero, r * x, r * y),
            )
            return (jac @ e[..., None])[..., 0] * 0.5, jac @ self.frame(e)
        if self.kind == "klein":
            u, v = p[..., 0], p[..., 1]
            c, s = xp.cos(u), xp.sin(u)
            a, b = xp.cos(v), xp.sin(v)
            i, j = xp.cos(u / 2), xp.sin(u / 2)
            e = self.stack((2 + a) * c, (2 + a) * s, b * i, b * j)
            return e, self.stack(
                self.stack(-(2 + a) * s, (2 + a) * c, -0.5 * b * j, 0.5 * b * i),
                self.stack(-b * c, -b * s, a * i, a * j),
            )
        if not self.axes:
            return p, xp.eye(self.n)
        coords, rows = [], []
        for i, axis in enumerate(self.axes):
            unit = xp.eye(self.n)[i]
            a = p[..., i]
            if axis["periodic"]:
                w = math.tau / axis["period"]
                c, s = xp.cos(w * a), xp.sin(w * a)
                coords.extend([c, s])
                rows.extend([-w * s[..., None] * unit, w * c[..., None] * unit])
            else:
                coords.append(a)
                rows.append(xp.ones_like(a)[..., None] * unit)
        return self.stack(*coords), xp.stack(rows, axis=-2)

    def retract(self, p: Any, step: Any) -> Any:
        xp = self.xp
        if self.kind in ("sphere", "projective"):
            e = self.sphere(p)
            return self.exp(e, (self.frame(e) @ step[..., None])[..., 0])
        x = p + step
        if self.kind == "klein":
            u, v = x[..., 0], x[..., 1]
            sign = 1 - 2 * (xp.floor(u / math.tau) % 2)
            return self.stack(u % math.tau, (v * sign) % math.tau)
        if not self.axes:
            return x
        return self.stack(
            *(
                x[..., i] % a["period"] if a["periodic"] else xp.clip(x[..., i], a["lo"], a["hi"])
                for i, a in enumerate(self.axes)
            )
        )

    def lift(self, a: Any, b: Any) -> tuple[Any, Any]:
        xp = self.xp
        du = b[..., 0] - a[..., 0]
        dv = (b[..., 1] - a[..., 1] + math.pi) % math.tau - math.pi
        other_u = xp.where(du >= 0, du - math.tau, du + math.tau)
        other_v = (-b[..., 1] - a[..., 1] + math.pi) % math.tau - math.pi
        flip = other_u**2 + other_v**2 < du**2 + dv**2
        return self.stack(xp.where(flip, other_u, du), xp.where(flip, other_v, dv)), xp.where(flip, -1.0, 1.0)

    def translate(self, p: Any, origin: Any, target: Any, along: float) -> Any:
        xp = self.xp
        if self.kind in ("sphere", "projective"):
            a, b, e = self.sphere(origin), self.sphere(target), self.sphere(p)
            if self.kind == "projective":
                b = xp.where(self.dot(a, b) < 0, -b, b)
                e = xp.where(self.dot(a, e) < 0, -e, e)
            cosine = xp.clip(self.dot(a, b), -1.0, 1.0)
            v = xp.arccos(cosine) * self.normalize(b - cosine * a)
            return self.exp(e, along * (v - self.dot(v, e) / xp.maximum(1 + self.dot(a, e), 1e-9) * (a + e)))
        delta = target - origin
        if self.kind == "klein":
            a = self.retract(origin, 0)
            offset, _ = self.lift(a, self.retract(target, 0))
            _, sign = self.lift(a, p)
            delta = offset * self.stack(xp.ones_like(sign), sign)
        elif self.axes:
            delta = self.stack(
                *(
                    (delta[i] + a["period"] / 2) % a["period"] - a["period"] / 2 if a["periodic"] else delta[i]
                    for i, a in enumerate(self.axes)
                )
            )
        return self.retract(p, along * delta)
