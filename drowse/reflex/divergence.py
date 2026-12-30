"""Sampler confidence minus calibrated probe confidence, in token order."""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import fmean
from typing_extensions import TypedDict

from .errors import ReflexError


class DoubtSpan(TypedDict):
    start: int
    end: int
    peak_divergence: float


class DivergenceReport(TypedDict):
    divergence: list[float | None]
    spans: list[DoubtSpan]
    mean_divergence: float | None
    peak_divergence: float | None
    scored_tokens: int
    flagged_tokens: int


def gap(p: float, z: float, mu: float, sigma: float) -> float:
    return p - (0.5 + 0.5 * math.tanh((z - mu) / sigma / 2))


def divergence(
    p_token: Sequence[float | None],
    z_probe: Sequence[float | None],
    *,
    mu: float = 0,
    sigma: float = 1,
    conf_floor: float = 0.8,
    doubt_ceiling: float = 0,
) -> DivergenceReport:
    """Half-open spans. Missing observations break a span without shifting indices."""
    if (
        len(p_token) != len(z_probe)
        or not all(map(math.isfinite, (mu, sigma, conf_floor, doubt_ceiling)))
        or sigma <= 0
        or not 0 <= conf_floor <= 1
    ):
        raise ReflexError("Expected equal trace lengths, finite calibration, positive sigma and confidence in [0,1]")
    spans: list[DoubtSpan] = []
    values: list[float | None] = []
    for i, (p, z) in enumerate(zip(p_token, z_probe, strict=True)):
        if (p is not None and not 0 <= p <= 1) or (z is not None and not math.isfinite(z)):
            raise ReflexError("Expected finite probe scores and probabilities in [0,1]")
        if p is None or z is None:
            values.append(None)
            continue
        value = gap(p, z, mu, sigma)
        values.append(value)
        if p >= conf_floor and z <= doubt_ceiling:
            if spans and spans[-1]["end"] == i:
                spans[-1]["end"] += 1
                spans[-1]["peak_divergence"] = max(value, spans[-1]["peak_divergence"])
            else:
                spans.append({"start": i, "end": i + 1, "peak_divergence": value})
    valid = [v for v in values if v is not None]
    return DivergenceReport(
        divergence=values,
        spans=spans,
        scored_tokens=len(valid),
        mean_divergence=fmean(valid) if valid else None,
        peak_divergence=max(valid, default=None),
        flagged_tokens=sum(s["end"] - s["start"] for s in spans),
    )
