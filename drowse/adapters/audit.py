"""Exact CPU weight anatomy. All products between factors have rank-sized axes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import torch
from typing_extensions import TypedDict

from drowse.adapters.errors import AdapterError, AdapterIncompatibleError
from drowse.adapters.loader import Adapter, Factors, Site, load_adapter


class Spectrum(TypedDict):
    layer: int
    site: str
    scale: float
    frobenius: float
    singular_values: list[float]
    effective_rank: float
    top1_energy: float


class AdapterAudit(TypedDict):
    name: str
    sha256: str
    frobenius: float
    layers: dict[str, float]
    bands: dict[str, float]
    spectra: list[Spectrum]


class SiteCosine(TypedDict):
    layer: int
    site: str
    cosine: float | None


class PairCosine(TypedDict):
    left: str
    right: str
    cosine: float | None
    sites: list[SiteCosine]


class WeightAudit(TypedDict):
    adapters: list[AdapterAudit]
    pairwise: list[PairCosine]


def _cpu(pair: Factors) -> Factors:
    return Factors(pair.a.detach().cpu().double(), pair.b.detach().cpu().double(), pair.scale)


def _inner(x: Factors, y: Factors) -> float:
    if x.a.shape[1] != y.a.shape[1] or x.b.shape[0] != y.b.shape[0]:
        raise AdapterIncompatibleError("Compared sites have different input/output widths")
    return x.scale * y.scale * float(((x.b.T @ y.b) * (x.a @ y.a.T)).sum())


def _cos(dot: float, left: float, right: float) -> float | None:
    return max(-1.0, min(1.0, dot / (left * right))) if left and right else None


def spectrum(key: Site, pair: Factors) -> Spectrum:
    x = _cpu(pair)
    rb = torch.linalg.qr(x.b, mode="r").R
    ra = torch.linalg.qr(x.a.T, mode="r").R
    sigma = torch.linalg.svdvals(rb @ ra.T) * abs(x.scale)
    norm = float(torch.linalg.vector_norm(sigma))
    energy = sigma.square()
    energy_sum = float(energy.sum())
    if energy_sum > 0:
        p = energy / energy_sum
        rank = math.exp(-float(torch.special.xlogy(p, p).sum()))
        top1 = float(p[0])
    else:
        rank = top1 = 0.0
    return Spectrum(
        layer=key[0],
        site=key[1],
        scale=x.scale,
        frobenius=norm,
        singular_values=sigma.tolist(),
        effective_rank=rank,
        top1_energy=top1,
    )


def audit_adapters(adapters: Sequence[Adapter | str | Path]) -> WeightAudit:
    """Compare concatenated weights over the union of sites, zero-filling absent updates.

    The early, mid and late bands partition layers 0 through max_adapted_layer
    across all supplied adapters. This offline comparison needs no model depth.
    """
    loaded = [a if isinstance(a, Adapter) else load_adapter(a) for a in adapters]
    if not loaded:
        raise AdapterError("Select at least one adapter")
    depth = max(key[0] for a in loaded for key in a.factors) + 1
    results: list[AdapterAudit] = []
    norms: list[dict[Site, float]] = []
    for a in loaded:
        rows = [spectrum(k, v) for k, v in sorted(a.factors.items())]
        by_site = {(r["layer"], r["site"]): r["frobenius"] for r in rows}
        norms.append(by_site)
        layers: dict[str, float] = {}
        bands: dict[str, float] = {"early": 0.0, "mid": 0.0, "late": 0.0}
        for (layer, _), value in by_site.items():
            band = ("early", "mid", "late")[3 * layer // depth]
            layers[str(layer)] = math.hypot(layers.get(str(layer), 0.0), value)
            bands[band] = math.hypot(bands[band], value)
        results.append(
            AdapterAudit(
                name=a.name,
                sha256=a.sha256,
                frobenius=math.hypot(*bands.values()),
                layers=layers,
                bands=bands,
                spectra=rows,
            )
        )
    pairwise: list[PairCosine] = []
    for i, j in combinations(range(len(loaded)), 2):
        left, right = loaded[i], loaded[j]
        sites: list[SiteCosine] = []
        total = 0.0
        for key in sorted(left.factors.keys() & right.factors.keys()):
            dot = _inner(_cpu(left.factors[key]), _cpu(right.factors[key]))
            total += dot
            sites.append(SiteCosine(layer=key[0], site=key[1], cosine=_cos(dot, norms[i][key], norms[j][key])))
        pairwise.append(
            PairCosine(
                left=left.name,
                right=right.name,
                sites=sites,
                cosine=_cos(total, results[i]["frobenius"], results[j]["frobenius"]),
            )
        )
    return WeightAudit(adapters=results, pairwise=pairwise)
