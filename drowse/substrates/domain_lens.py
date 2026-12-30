"""Read a transported vector in an explicitly supplied domain dictionary."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .errors import SubstrateError


@dataclass(frozen=True)
class DomainEntry:
    label: str
    score: float
    unit: str
    index: int
    ontology_id: str | None = None


class DomainReadoutDictionary(Protocol):
    def readout(self, h_transported: Any, top_k: int = 10) -> list[DomainEntry]: ...


def _array(value: Any, ndim: int) -> np.ndarray[Any, Any]:
    try:
        a = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise SubstrateError("Expected rectangular numeric data") from exc
    if a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise SubstrateError("Empty, nonfinite or incorrectly shaped data")
    return a


class _Dictionary:
    def __init__(self, matrix: Any, labels: Sequence[str]):
        self.matrix = _array(matrix, 2)
        self.labels = tuple(labels)
        if len(self.labels) != self.matrix.shape[0] or not all(self.labels):
            raise SubstrateError("Expected a label for each dictionary row")

    def project(self, h: Any) -> Any:
        x = _array(h, 1)
        if x.size != self.matrix.shape[1]:
            raise SubstrateError("Vector width does not match dictionary")
        return self.matrix @ x

    def rank(self, scores: Any, k: int, unit: str, ids: Sequence[str] | None = None) -> list[DomainEntry]:
        if type(k) is not int or k <= 0 or not np.isfinite(scores).all():
            raise SubstrateError("Expected positive top_k and finite scores")
        return [
            DomainEntry(self.labels[i], float(scores[i]), unit, int(i), ids[int(i)] if ids else None)
            for i in np.argsort(-scores, kind="stable")[:k]
        ]


class VocabDictionary(_Dictionary):
    def readout(self, h_transported: Any, top_k: int = 10) -> list[DomainEntry]:
        logits = self.project(h_transported)
        weights = np.exp(logits - logits.max())
        return self.rank(weights / weights.sum(), top_k, "probability")

    @staticmethod
    def from_model(model: Any, decode: Callable[[int], str]) -> DomainReadoutDictionary:
        """Keep the real model's final norm, softcap, scaling and device top-k."""
        import torch
        from drowse.lens.read import read_r
        from drowse.model.readout import LogitReadout
        from drowse.model.arch import text_config

        class ModelVocab:
            @torch.inference_mode()
            def readout(self, h_transported: Any, top_k: int = 10) -> list[DomainEntry]:
                x = torch.as_tensor(
                    _array(h_transported, 1), device=next(model.parameters()).device, dtype=torch.float32
                )
                if x.numel() != text_config(model).hidden_size or type(top_k) is not int or top_k <= 0:
                    raise SubstrateError("Invalid hidden width or top_k")
                try:
                    readout = LogitReadout(model)
                except ValueError as exc:
                    raise SubstrateError(str(exc)) from exc
                values, ids = read_r(x[None], None, readout, k=top_k)
                if not torch.isfinite(values).all():
                    raise SubstrateError("Nonfinite vocabulary probabilities")
                return [
                    DomainEntry(decode(i), p, "probability", i)
                    for p, i in zip(values[0].tolist(), ids[0].tolist(), strict=True)
                ]

        return ModelVocab()


class PathwayDictionary(_Dictionary):
    """Cosine z-scores across pathway centroids in pre-whitened coordinates."""

    def __init__(self, matrix: Any, labels: Sequence[str], ontology_ids: Sequence[str]):
        super().__init__(matrix, labels)
        self.ids = tuple(ontology_ids)
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        if len(self.ids) != len(self.labels) or not all(self.ids) or np.any(norms == 0):
            raise SubstrateError("Each nonzero pathway centroid requires an ontology ID")
        self.matrix = self.matrix / norms

    def readout(self, h_transported: Any, top_k: int = 10) -> list[DomainEntry]:
        x = _array(h_transported, 1)
        norm = np.linalg.norm(x)
        if norm == 0:
            raise SubstrateError("Cosine requires a nonzero vector")
        scores = self.project(x / norm)
        return self.rank((scores - scores.mean()) / (scores.std() or 1.0), top_k, "cosine_z", self.ids)


class SpectralModeDictionary(_Dictionary):
    """Energy relative to all represented modes, before top-k truncation."""

    def readout(self, h_transported: Any, top_k: int = 10) -> list[DomainEntry]:
        energies = self.project(h_transported) ** 2
        return self.rank(energies / (energies.sum() or 1.0), top_k, "energy_fraction")
