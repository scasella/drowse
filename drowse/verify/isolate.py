"""Keep the part of a direction that a set of other directions cannot explain.

The grammar's ``a|b`` removes one direction, and chaining it is refused because
the answer would depend on the order. Here every other direction comes out in
one joint least-squares solve in the Mahalanobis metric, so order is irrelevant.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

import torch

from drowse.geometry.whitener import LayerWhitener
from drowse.verify.errors import IsolationError

#: Smallest share of a write's squared norm that still counts as a direction.
#: Below it the remainder is mostly fp32 rounding, which rescaling would amplify.
MIN_UNIQUE = 1e-4
_RANK_CUTOFF = 1e-8


@dataclass(frozen=True)
class Isolation:
    """Isolated writes at the original dose, and the share of each that was unique."""

    writes: dict[int, torch.Tensor]
    unique: dict[int, float]

    @property
    def mean_unique(self) -> float:
        return fmean(self.unique.values())


def isolate_writes(
    metric: LayerWhitener,
    writes: Mapping[int, torch.Tensor],
    others: Sequence[Mapping[int, torch.Tensor]],
) -> Isolation:
    """Remove the joint span of ``others`` from ``writes`` at every layer.

    Each result is Mahalanobis-orthogonal to every other direction present at
    that layer and rescaled to the original norm, so a comparison against the
    original is at equal dose. ``unique`` is the squared-norm share that
    survived before rescaling. Another direction missing a layer does not
    constrain it there.
    """
    isolated: dict[int, torch.Tensor] = {}
    unique: dict[int, float] = {}
    for layer, write in writes.items():
        norm = metric.mahalanobis_norm(layer, write)
        rows = [other[layer] for other in others if layer in other]
        rows = [r / n for r in rows if (n := metric.mahalanobis_norm(layer, r)) > 0]
        if not norm > 0:
            raise IsolationError(f"the direction has no write at layer {layer}")
        if not rows:
            isolated[layer], unique[layer] = write.clone(), 1.0
            continue
        target = write / norm
        stack = torch.stack([*rows, target])
        gram = metric.subspace_gram(layer, stack).double()
        eig, axes = torch.linalg.eigh(gram[:-1, :-1])
        keep = eig > eig.max() * _RANK_CUTOFF
        axes = axes[:, keep]
        weights = axes @ ((axes.T @ gram[:-1, -1]) / eig[keep])
        rest = (target.double() - weights @ stack[:-1].double()).float()
        rest_norm = metric.mahalanobis_norm(layer, rest)
        share = rest_norm**2
        if not share >= MIN_UNIQUE:
            raise IsolationError(f"nothing is left at layer {layer}: the other directions explain it fully")
        isolated[layer], unique[layer] = rest * (norm / rest_norm), min(share, 1.0)
    return Isolation(isolated, unique)
