"""Pass-major depth, with zero-based physical layer and recurrent pass."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import SubstrateError


@dataclass(frozen=True)
class DepthCoordinate:
    layer: int
    loop_pass: int = 0

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 0 for v in (self.layer, self.loop_pass)):
            raise SubstrateError("Depth coordinates must be nonnegative integers")

    def __str__(self) -> str:
        return f"P{self.loop_pass}/L{self.layer}"

    def active_on_pass(self, p: int) -> bool:
        if type(p) is not int or p < 0:
            raise SubstrateError("Expected a nonnegative integer pass")
        return self.loop_pass == p


@dataclass(frozen=True)
class PassRank:
    loop_pass: int
    effective_rank: float
    causal_rank: int
    new_directions: int


@dataclass(frozen=True)
class LoopedDepthGrid:
    n_layers: int
    passes: int = 1

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 1 for v in (self.n_layers, self.passes)):
            raise SubstrateError("Expected positive layer and pass counts")

    def flatten(self, coord: DepthCoordinate) -> int:
        if coord.layer >= self.n_layers or coord.loop_pass >= self.passes:
            raise SubstrateError("Depth coordinate outside grid")
        return coord.loop_pass * self.n_layers + coord.layer

    def unflatten(self, index: int) -> DepthCoordinate:
        if type(index) is not int or not 0 <= index < self.passes * self.n_layers:
            raise SubstrateError("Display index outside grid")
        p, layer = divmod(index, self.n_layers)
        return DepthCoordinate(layer, p)

    def parse(self, selector: object) -> DepthCoordinate:
        if not isinstance(selector, str):
            raise SubstrateError("Expected P<pass>/L<layer>")
        match = re.fullmatch(r"P(0|[1-9][0-9]{0,17})/L(0|[1-9][0-9]{0,17})", selector)
        if not match:
            raise SubstrateError("Expected P<pass>/L<layer>")
        coord = DepthCoordinate(int(match[2]), int(match[1]))
        self.flatten(coord)
        return coord

    def active_on_pass(self, p: int) -> Callable[[DepthCoordinate], bool]:
        self.flatten(DepthCoordinate(0, p))
        return lambda coord: coord.active_on_pass(p) and coord.layer < self.n_layers

    def rank_growth(self, states: Any) -> list[PassRank]:
        """Whitened [pass, samples, features] states. Causal rank counts
        independent directions seen up to this pass (no future samples).
        Effective rank is exp(entropy) of this pass's normalized spectral
        energy (squared singular values above the numerical rank tolerance).
        """
        try:
            x = np.asarray(states, dtype=float)
        except (TypeError, ValueError) as exc:
            raise SubstrateError("Expected rectangular pass states") from exc
        if x.ndim != 3 or x.shape[0] != self.passes or not x.size or not np.isfinite(x).all():
            raise SubstrateError("Expected finite [pass, samples, features] states")
        result = []
        previous = 0
        for i, rows in enumerate(x):
            s = np.linalg.svd(rows, compute_uv=False)
            tol = s.max() * (max(rows.shape) * np.finfo(float).eps)
            s = s[s > tol]
            effective = 0.0
            if s.size:
                energy = (s / s.max()) ** 2
                prob = energy / energy.sum()
                effective = float(np.exp(-prob @ np.log(prob)))
            rank = int(np.linalg.matrix_rank(x[: i + 1].reshape(-1, x.shape[-1])))
            result.append(PassRank(i, effective, rank, max(0, rank - previous)))
            previous = rank
        return result
