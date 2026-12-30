"""Portable, neutral-relative probe coordinates and conditional holdout tests."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import Tensor

from drowse.errors import RequestError, WhitenerError
from drowse.geometry.manifold import Manifold
from drowse.geometry.procrustes import AlignmentError
from drowse.geometry.whitener import LayerWhitener


class AnchorHost(Protocol):
    @property
    def model_id(self) -> str: ...
    @property
    def layers(self) -> Any: ...
    @property
    def whitener(self) -> LayerWhitener | None: ...
    def verification_scope(self) -> AbstractContextManager[None]: ...
    def anchor_rows(self, prompts: Sequence[str], layers: Sequence[int]) -> dict[int, Tensor]: ...


class SourceHost(AnchorHost, Protocol):
    def portable_manifold(self, key: str) -> Manifold: ...
    def anchor_prompts(self) -> list[str]: ...


def relative_depth(layer: int, count: int) -> float:
    return layer / max(count - 1, 1)


@dataclass(frozen=True)
class PortableAnchorBundle:
    source_model_id: str
    n_layers: int
    prompts: tuple[str, ...]
    projections: dict[int, Tensor]
    source_model_fingerprint: str = ""
    nodes_sha256: str = ""
    # Source-only diagnostics. Never consumed by the target fit or the split.
    cross_covariance_spectra: dict[int, list[float]] = field(default_factory=dict)

    @property
    def prompt_ids(self) -> list[str]:
        return [hashlib.sha256(p.encode()).hexdigest() for p in self.prompts]

    @property
    def depths(self) -> dict[int, float]:
        return {i: relative_depth(i, self.n_layers) for i in self.projections}

    def validate(self) -> None:
        _check_prompts(self.prompts)
        if not self.source_model_id or self.n_layers < 1 or not self.projections:
            raise AlignmentError("Missing source model or fitted layers")
        if self.cross_covariance_spectra and self.projections.keys() != self.cross_covariance_spectra.keys():
            raise AlignmentError("Cross-covariance metadata must cover all projected layers")
        for layer, rows in self.projections.items():
            if (
                not 0 <= layer < self.n_layers
                or rows.ndim != 2
                or rows.shape[0] != len(self.prompts)
                or not rows.shape[1]
                or rows.dtype != torch.float32
                or not torch.isfinite(rows).all()
            ):
                raise AlignmentError(f"Invalid portable projections at L{layer}")
            if self.cross_covariance_spectra:
                values = self.cross_covariance_spectra[layer]
                if len(values) != rows.shape[1] or any(
                    isinstance(v, bool) or v < 0 or not math.isfinite(v) for v in values
                ):
                    raise AlignmentError(f"Invalid cross-covariance spectrum at L{layer}")


@dataclass(frozen=True)
class TargetFrame:
    source_layer: int
    basis: Tensor
    read: Tensor
    singular_values: list[float]


@dataclass(frozen=True)
class PlatonicTransferReport:
    source_model_id: str
    target_model_id: str
    frames: dict[int, TargetFrame]
    train_indices: list[int]
    held_out_indices: list[int]
    pearson: float
    spearman: float
    sign_agreement: float
    p_value: float
    null_scores: list[float]
    verdict: str

    @property
    def reality_score(self) -> float:
        return self.pearson

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_model_id": self.source_model_id,
            "target_model_id": self.target_model_id,
            "reality_score": self.reality_score,
            "pearson": self.pearson,
            "spearman": self.spearman,
            "sign_agreement": self.sign_agreement,
            "p_value": self.p_value,
            "verdict": self.verdict,
            "null_scores": self.null_scores,
            "train_indices": self.train_indices,
            "held_out_indices": self.held_out_indices,
            "layers": [
                {
                    "source_layer": f.source_layer,
                    "target_layer": l,
                    "cross_covariance_singular_values": f.singular_values,
                }
                for l, f in self.frames.items()
            ],
        }


def _check_prompts(prompts: Sequence[str]) -> None:
    if (
        isinstance(prompts, str)
        or not 8 <= len(prompts) <= 1024
        or any(not p.strip() or len(p) > 4096 for p in prompts)
        or len(set(prompts)) != len(prompts)
    ):
        raise AlignmentError("Provide 8–1024 distinct nonblank anchor prompts of at most 4096 characters")


def _metric(host: AnchorHost, layers: Sequence[int]) -> LayerWhitener:
    metric = host.whitener
    if metric is None or not metric.covers_all(layers):
        raise WhitenerError("Portable transfer requires a Mahalanobis whitener on every selected layer")
    return metric


def extract_portable_anchors(
    host: SourceHost,
    manifold_key: str,
    *,
    anchor_prompts: Sequence[str] | None = None,
) -> PortableAnchorBundle:
    """Capture the dual-frame coordinates of a fitted probe, in prompt order."""
    with host.verification_scope():
        if host.whitener is None:
            raise WhitenerError("Portable extraction requires a Mahalanobis whitener")
        manifold = host.portable_manifold(manifold_key)
        layers = manifold.layer_indices
        if manifold.feature_space != "raw" or not layers:
            raise AlignmentError("Portable anchors require a raw manifold with fitted layers")
        metric = _metric(host, layers)
        rank = max(len(sub.basis) for sub in manifold.layers.values())
        prompts = host.anchor_prompts()[: max(48, 2 * rank)] if anchor_prompts is None else anchor_prompts
        _check_prompts(prompts)
        if rank >= len(prompts) - max(4, len(prompts) // 4):
            raise AlignmentError(f"Provide more anchor prompts to fit rank {rank} with a holdout")
        # Budget room for safetensors headers. Prefer layers carrying the most share.
        remaining = 249_000
        selected = []
        for layer in sorted(layers, key=manifold.mahalanobis_share.__getitem__, reverse=True):
            cost = 128 + 4 * len(prompts) * manifold.layers[layer].basis.shape[0]
            if cost <= remaining:
                selected.append(layer)
                remaining -= cost
        if not selected:
            raise AlignmentError("Anchor projections exceed 250 KB. Use fewer prompts.")
        rows = host.anchor_rows(prompts, sorted(selected))
        means = metric.layer_means
        projections = {}
        spectra = {}
        for layer in sorted(selected):
            sub = manifold.layers[layer]
            activations = rows[layer].cpu().float()
            if activations.ndim != 2 or activations.shape[1] != means[layer].numel():
                raise AlignmentError(f"Invalid source activation shape at L{layer}")
            centered = activations - means[layer]
            if sub.read.ndim != 2 or sub.read.shape[1] != centered.shape[1]:
                raise AlignmentError(f"Source read width does not match activations at L{layer}")
            if not torch.isfinite(centered).all():
                raise AlignmentError(f"Nonfinite source activations at L{layer}")
            projections[layer] = centered @ sub.read.cpu().float().T
            if not torch.isfinite(projections[layer]).all():
                raise AlignmentError(f"Nonfinite source projections at L{layer}")
            # Singular values of cov(probe, whitened residual), invariant
            # under a rotation of the source residual coordinates.
            y = projections[layer].double()
            cross = (y - y.mean(0)).T @ centered.double() / len(y)
            spectra[layer] = torch.linalg.svdvals(metric.whiten(layer, cross)).tolist()
        bundle = PortableAnchorBundle(
            host.model_id,
            len(host.layers),
            tuple(prompts),
            projections,
            str(manifold.metadata.get("model_fingerprint", "")),
            str(manifold.metadata.get("nodes_sha256", "")),
            spectra,
        )
        bundle.validate()
        return bundle


def _fit_frame(
    metric: LayerWhitener,
    layer: int,
    source_layer: int,
    x: Tensor,
    y: Tensor,
) -> TargetFrame:
    """Dual ridge in whitened target space, followed by orthogonal Procrustes.

    Only the training rows enter the kernel, centering, ridge or orientation.
    The coefficients combine *unwhitened* displacements to yield writes.
    """
    x = x.double() - x.double().mean(0)
    y = y.double() - y.double().mean(0)
    if y.shape[1] >= len(y) or y.shape[1] > x.shape[1]:
        raise AlignmentError(f"Insufficient training rows or target width for rank {y.shape[1]}")
    z = metric.whiten(layer, x)
    kernel = z @ z.T
    ridge = kernel.diagonal().mean().clamp_min(1e-12) * 1e-4
    try:
        weights = torch.linalg.solve(kernel + ridge * torch.eye(len(x), dtype=x.dtype), y)
        raw = weights.T @ x
        gram = metric.subspace_gram(layer, raw).double()
        lower = torch.linalg.cholesky((gram + gram.T) / 2)
        basis = torch.linalg.solve_triangular(lower, raw, upper=False)
        fitted = x @ metric.apply_inv(layer, basis).T
        u, values, vh = torch.linalg.svd(fitted.T @ y / len(x), full_matrices=False)
    except RuntimeError as exc:
        raise AlignmentError(f"Training anchors collapse at target L{layer}") from exc
    basis = ((u @ vh).T @ basis).float()
    read = metric.apply_inv(layer, basis)
    if not torch.allclose(read @ basis.T, torch.eye(len(basis)), atol=1e-4, rtol=0):
        raise AlignmentError(f"Unstable target frame at L{layer}")
    return TargetFrame(source_layer, basis, read, values.tolist())


def _ranks(rows: Tensor) -> Tensor:
    """Average ranks for ties, independently in each coordinate."""
    ranks = []
    for col in rows.T:
        _, inverse, counts = torch.unique(col, return_inverse=True, return_counts=True)
        ranks.append((counts.cumsum(0) - (counts.double() - 1) / 2)[inverse])
    return torch.stack(ranks, dim=1)


def _standardize(rows: Tensor) -> Tensor:
    centered = rows.double() - rows.double().mean(0)
    return torch.nn.functional.normalize(centered, dim=0)


def _correlation(a: Tensor, b: Tensor) -> float:
    return float((a * b).sum(0).mean().clamp(-1, 1))


def transport_portable_pack(
    target_host: AnchorHost,
    anchor_bundle: PortableAnchorBundle,
    *,
    n_nulls: int = 99,
    seed: int = 0,
) -> PlatonicTransferReport:
    """Mean per-coordinate Pearson on unseen anchors. Shuffle whole held-out
    prompts jointly across layers, conditional on the fixed training fit.
    """
    bundle = anchor_bundle
    bundle.validate()
    if n_nulls < 1:
        raise RequestError("n_nulls must be positive")
    if not 0 <= seed < 2**63:
        raise RequestError("Use a seed in [0, 2^63)")
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(bundle.prompts), generator=rng)
    split = max(4, len(order) // 4)
    test, train = order[:split], order[split:]
    count = len(target_host.layers)
    # Resolve depth collisions before seeing any target observations.
    source_for = {}
    for src, depth in sorted(
        bundle.depths.items(),
        key=lambda pair: (
            abs(round(pair[1] * (count - 1)) - pair[1] * (count - 1)),
            pair[0],
        ),
    ):
        source_for.setdefault(round(depth * (count - 1)), src)
    frames = {}
    expected, observed = [], []
    with target_host.verification_scope():
        metric = _metric(target_host, sorted(source_for))
        means = metric.layer_means
        rows = target_host.anchor_rows(bundle.prompts, sorted(source_for))
        for layer, src in sorted(source_for.items()):
            x = rows[layer].cpu().float() - means[layer]
            if not torch.isfinite(x).all():
                raise AlignmentError(f"Nonfinite target activations at L{layer}")
            y = bundle.projections[src]
            frame = _fit_frame(metric, layer, src, x[train], y[train])
            frames[layer] = frame
            expected.append(y[test])
            observed.append(x[test] @ frame.read.T)
    a, b = torch.cat(expected, 1), torch.cat(observed, 1)
    sign = float((a.sign() == b.sign()).double().mean())
    spearman = _correlation(_standardize(_ranks(a)), _standardize(_ranks(b)))
    a, b = _standardize(a), _standardize(b)
    score = _correlation(a, b)
    nulls = [_correlation(a[torch.randperm(len(test), generator=rng)], b) for _ in range(n_nulls)]
    p = (1 + sum(value >= score for value in nulls)) / (1 + n_nulls)
    verdict = "MODEL_SPECIFIC_QUIRK"
    if p <= 0.01 and score >= 0.5:
        verdict = "UNIVERSAL_CONCEPT"
    elif p <= 0.05 and score > 0:
        verdict = "PARTIAL_TRANSFER"
    return PlatonicTransferReport(
        bundle.source_model_id,
        target_host.model_id,
        frames,
        train.tolist(),
        test.tolist(),
        score,
        spearman,
        sign,
        p,
        nulls,
        verdict,
    )
