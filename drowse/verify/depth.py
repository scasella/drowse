"""Partition only active layers, respecting holes and the requested depth."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

Band = Literal["selected", "early", "middle", "late"]
Trace = Literal["off", "bands", "layers"]


def depth_bands(layers: Iterable[int], depth: int) -> dict[Band, list[int]]:
    """Thirds of the *model*, intersected with the actually selected layers."""
    names: tuple[Band, ...] = ("early", "middle", "late")
    result: dict[Band, list[int]] = {}
    for layer in sorted(set(layers)):
        result.setdefault(names[3 * layer // depth], []).append(layer)
    return result
