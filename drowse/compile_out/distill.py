"""Fit sparse guards to a frozen geometry probe, keeping the test set sealed."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from functools import partial
from statistics import median
from typing import Any, Literal, Protocol

import numpy as np
import torch

from drowse.loom.replay import capture_pooled, ReplaySegment
from drowse.model.tokens import last_content_index
from drowse.readout.monitor import Monitor
from .errors import CompileError
from .features import features, linear


class CompilerHost(Protocol):
    @property
    def model_id(self) -> str: ...
    @property
    def model(self) -> torch.nn.Module: ...
    @property
    def layers(self) -> torch.nn.ModuleList: ...
    @property
    def tokenizer(self) -> Any: ...
    @property
    def device(self) -> torch.device: ...
    def compiler_monitor(self, selector: str) -> AbstractContextManager[Monitor]: ...


@dataclass(frozen=True)
class Rule:
    """Sparse affine predictor of the teacher's axis-0 coordinate.

    The bias counts toward ``max_weights``, leaving at most ``max_weights - 1``
    features. Held-out metrics are ``None`` when undefined.
    """

    bias: float
    weights: dict[str, float]
    heldout_r2: float | None
    heldout_spearman: float | None
    heldout_teacher_auroc: float | None
    heldout_auroc: float | None
    microseconds_per_doc: float
    speedup_vs_teacher: float

    def score(self, row: dict[str, float]) -> float:
        return linear(row, self.bias, self.weights)


@dataclass(frozen=True)
class CompileReport:
    """Compare Tier 1 text features and Tier 2 precomputed probe coordinates.

    ``tier1_saturated=True`` means Tier 1 failed to meet ``fidelity_threshold``
    (default 0.88) or fidelity was undefined. The decision applies only to
    this holdout. Tier 2 timing excludes the encoder.
    """

    model: str
    selector: str
    domain: str
    seed: int
    train_count: int
    heldout_indices: list[int]
    label_source: str
    teacher_auroc: float | None
    teacher_microseconds_per_doc: float
    layers: list[int]
    tier1: Rule
    tier2: Rule
    fidelity_threshold: float
    fidelity_metric: str
    fidelity: float | None
    tier1_saturated: bool
    boundary: str
    tier2_input: str = "Precomputed Monitor.subspace_coords_per_layer as L{layer}.{axis}. Timing excludes encoder."
    format_version: int = 1

    def score(self, text: str) -> float:
        return self.tier1.score(features(text, self.domain))

    def to_dict(self) -> dict[str, Any]:
        receipt = asdict(self)
        data = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return {**receipt, "sha256": hashlib.sha256(data.encode()).hexdigest()}


def _domain(train: list[str]) -> str:
    code = trace = 0
    for text in train:
        signals = features(text, "trace")
        if signals["tools"] or signals["turns"] >= 2:
            trace += 1
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError):
            continue
        code += any(
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.If,
                    ast.For,
                    ast.While,
                    ast.Try,
                    ast.Assign,
                    ast.ClassDef,
                    ast.Raise,
                ),
            )
            for node in ast.walk(tree)
        )
    if code * 2 >= len(train):
        return "code"
    return "trace" if trace * 2 >= len(train) else "prose"


LayerBand = Literal["all", "middle", "late"]


def _layer_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _select_layers(
    fitted: list[int], n_layers: int, *, layer_band: str, layers: Sequence[int] | None
) -> list[int]:
    if layer_band not in ("all", "middle", "late"):
        raise CompileError("Expected layer_band all, middle or late")
    if not fitted:
        raise CompileError("Select a teacher with at least one fitted layer")
    if layers is not None:
        if (
            not _layer_sequence(layers) or not layers
            or any(type(i) is not int or i not in fitted for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise CompileError("Select a nonempty sequence of unique fitted layers")
        return sorted(layers)
    if layer_band == "middle":
        middle = [i for i in fitted if n_layers / 4 <= i + 0.5 <= 3 * n_layers / 4]
        return middle or [min(fitted, key=lambda i: abs(i + 0.5 - n_layers / 2))]
    if layer_band == "late":
        return [i for i in fitted if i + 0.5 >= 2 * n_layers / 3] or [max(fitted)]
    return list(fitted)


@torch.inference_mode()
def _teacher(
    host: CompilerHost, selector: str, texts: Sequence[str],
    layer_band: LayerBand = "all", layers: Sequence[int] | None = None,
) -> tuple[list[float], list[dict[str, float]], list[int], float]:
    scores: list[float] = []
    coords: list[dict[str, float]] = []
    with host.compiler_monitor(selector) as monitor, monitor.subspace_coords_emitted():
        n = len(host.layers)
        fitted = sorted(monitor.probe_layers())
        layers = _select_layers(fitted, n, layer_band=layer_band, layers=layers)
        clear_cache = getattr(getattr(host.model, "_orig_mod", host.model), "clear_cache", None)
        start = time.perf_counter_ns()
        for text in texts:
            try:
                tokens = host.tokenizer.encode(text)
                if not tokens:
                    raise CompileError("A document encoded to no tokens")
                ids = torch.tensor([tokens], device=host.device)
                hidden = capture_pooled(
                    host.model,
                    host.layers,
                    ids,
                    layer_indices=layers,
                    pool_index=last_content_index(tokens, host.tokenizer),
                    segments=[ReplaySegment(0, len(tokens), False, 0)],
                    steering=None,
                )
                reading = monitor.score_single_token(hidden)[selector]
                if not reading.coords or not reading.subspace_coords_per_layer:
                    raise CompileError("Teacher returned no geometry coordinates")
                scores.append(reading.coords[0])
                coords.append(
                    {
                        f"L{i}.{j}": v
                        for i, values in reading.subspace_coords_per_layer.items()
                        for j, v in enumerate(values)
                    }
                )
            finally:
                if callable(clear_cache):
                    clear_cache()
        micros = (time.perf_counter_ns() - start) / 1000 / len(texts)
    return scores, coords, layers, micros


def _fit(rows: list[dict[str, float]], y: np.ndarray, cap: int) -> tuple[float, dict[str, float]]:
    """Ridge-refit OMP. Select the support size and penalty by training GCV."""
    keys = list(rows[0])
    X = np.array([[row[k] for k in keys] for row in rows], dtype=float)
    n = len(rows)
    mu, sigma = X.mean(0), X.std(0)
    # Require two departures from the typical value on larger splits. This
    # excludes both one-off counts and indicators missing in just one row.
    tol = 1e-12 * np.maximum(1, np.abs(mu))
    eligible = sigma > tol
    if n >= 10:
        eligible &= np.count_nonzero(np.abs(X - np.median(X, axis=0)) > tol, axis=0) >= 2
    Z = np.zeros_like(X)
    Z[:, eligible] = (X[:, eligible] - mu[eligible]) / sigma[eligible]
    bias = float(y.mean())
    target = residual = y - bias
    chosen: list[int] = []
    weights: dict[str, float] = {}
    penalties = np.array([1e-4, 1e-2, 0.1, 1.0, 10.0])
    # The unpenalized intercept consumes one degree of freedom even at k=0.
    best = (target @ target) / (n - 1) ** 2
    for _ in range(min(cap - 1, int(eligible.sum()), n - 1)):
        correlation = np.abs(Z.T @ residual)
        correlation[chosen] = 0
        i = int(correlation.argmax())
        if correlation[i] <= 1e-10 * np.linalg.norm(target):
            break
        chosen.append(i)
        # One SVD gives all five ridge fits and their effective degrees of
        # freedom, even when the selected columns are collinear.
        u, singular, vt = np.linalg.svd(Z[:, chosen], full_matrices=False)
        scale = singular[:, None] / (singular[:, None] ** 2 + penalties)
        coef = scale * (u.T @ target)[:, None]
        errors = target[:, None] - u @ (singular[:, None] * coef)
        df = (singular[:, None] * scale).sum(axis=0)
        gcv = (errors ** 2).sum(axis=0) / (n - 1 - df) ** 2
        j = int(gcv.argmin())
        residual = errors[:, j]
        if gcv[j] < best:
            best = gcv[j]
            w = (vt.T @ coef[:, j]) / sigma[chosen]
            bias = float(y.mean() - w @ mu[chosen])
            weights = {keys[k]: float(v) for k, v in zip(chosen, w, strict=True)}
    return bias, weights


def _ranks(x: np.ndarray) -> np.ndarray:
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inv]


def _auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    n = int(labels.sum())
    if not 0 < n < len(scores) or not np.all(np.isfinite(scores)):
        return None
    return float((_ranks(scores)[labels].sum() - n * (n + 1) / 2) / (n * (len(scores) - n)))


def _valid_document(text: object) -> bool:
    return isinstance(text, str) and bool(text.strip())


def _evaluate_rule(
    row: Callable[[int], dict[str, float]],
    *,
    train: list[int],
    test: list[int],
    y: np.ndarray,
    binary: np.ndarray,
    teacher_split: np.ndarray,
    max_weights: int,
    teacher_us: float,
) -> Rule:
    actual = y[test]
    varying = bool(np.ptp(actual) > 0)
    bias, weights = _fit([row(i) for i in train], y[train], max_weights)
    if not math.isfinite(bias) or not all(map(math.isfinite, weights.values())):
        raise CompileError("Non-finite fitted rule")
    start = time.perf_counter_ns()
    predictions = [linear(row(i), bias, weights) for i in test]
    elapsed = max(1, time.perf_counter_ns() - start) / 1000 / len(test)
    pred = np.asarray(predictions)
    finite_pred = bool(np.all(np.isfinite(pred)))
    auc = _auc(pred, binary)
    agreement_auc = _auc(pred, teacher_split) if binary is not teacher_split else auc
    if agreement_auc is None and varying and finite_pred:
        # Evaluation only. A small holdout may lie entirely on one side
        # of the training median. Leave the label AUROC unchanged.
        med = float(np.median(actual))
        agreement_auc = _auc(pred, actual > med)
        if agreement_auc is None:  # Ties put the median at the maximum.
            agreement_auc = _auc(pred, actual >= med)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        denom = np.sum((actual - actual.mean()) ** 2) if varying and finite_pred else 0
        r2 = float(1 - np.sum((actual - pred) ** 2) / denom) if denom else None
        rho = (
            float(np.corrcoef(_ranks(actual), _ranks(pred))[0, 1])
            if varying and finite_pred and np.ptp(pred) else None
        )
    return Rule(
        bias=bias,
        weights=weights,
        heldout_r2=r2 if r2 is not None and math.isfinite(r2) else None,
        heldout_spearman=rho if rho is not None and math.isfinite(rho) else None,
        heldout_teacher_auroc=agreement_auc,
        heldout_auroc=auc,
        microseconds_per_doc=elapsed,
        speedup_vs_teacher=teacher_us / elapsed,
    )


def _decide_saturation(
    tier1: Rule, teacher_auc: float | None, fidelity_threshold: float,
) -> tuple[str, float | None, bool, str]:
    r2, rho, t_auc = tier1.heldout_r2, tier1.heldout_spearman, tier1.heldout_teacher_auroc
    teacher_agreement = min(r2, rho, t_auc) if r2 is not None and rho is not None and t_auc is not None else None
    metric, fidelity = "Teacher agreement", teacher_agreement
    boundary = f"heldout_r2={r2}, heldout_spearman={rho}, heldout_teacher_auroc={t_auc}. "
    if teacher_auc is not None:
        metric = "Min(excess AUROC retention, teacher agreement)"
        auc = tier1.heldout_auroc
        auroc_fidelity = (auc - 0.5) / (teacher_auc - 0.5) if teacher_auc > 0.5 and auc is not None else None
        fidelity = (
            min(auroc_fidelity, teacher_agreement)
            if auroc_fidelity is not None and teacher_agreement is not None else None
        )
        boundary = f"auroc_fidelity={auroc_fidelity}, " + boundary
        if teacher_auc <= 0.5:
            boundary += f"Teacher AUROC ({teacher_auc}) must exceed chance (0.5). "
    saturated = fidelity is None or fidelity < fidelity_threshold
    if saturated:
        boundary += f"Each required metric must reach {fidelity_threshold}. Keep the encoder and inspect Tier 2."
    else:
        boundary += "Threshold met on this holdout only. Validate on new sources before deployment."
    return metric, fidelity, saturated, boundary


def compile_probe_out(
    host: CompilerHost,
    selector: str,
    texts: Sequence[str],
    *,
    labels: Sequence[int] | None = None,
    domain: str = "auto",
    layer_band: LayerBand = "all",
    layers: Sequence[int] | None = None,
    holdout_frac: float = 0.3,
    seed: int = 0,
    max_weights: int = 12,
    fidelity_threshold: float = 0.88,
) -> CompileReport:
    """Fit both rules on a seeded training split and gate Tier 1 on held-out data.

    Both rules predict the frozen probe score. Labels affect evaluation only.
    Each rule's ``max_weights`` includes the bias, leaving at most
    ``max_weights - 1`` features.

    Unlabeled fidelity is min(R², Spearman, AUROC against the teacher split).
    With a defined label-based teacher AUROC, fidelity is the smaller of that
    agreement and ``(tier1_auc - 0.5) / (teacher_auc - 0.5)``. This requires
    ``teacher_auc > 0.5``. A single-class holdout has no label AUROC and uses
    agreement alone. Undefined or below-threshold fidelity sets
    ``tier1_saturated=True``.
    """
    if domain not in ("auto", "code", "trace", "prose") or not selector.strip():
        raise CompileError("Expected a geometry selector and domain auto, code, trace or prose")
    if isinstance(texts, str) or len(texts) < 4 or not all(map(_valid_document, texts)):
        raise CompileError("Supply at least four nonempty documents")
    if not 0 < holdout_frac < 1 or not 0 <= fidelity_threshold <= 1 or type(max_weights) is not int or max_weights < 1:
        raise CompileError("Invalid holdout fraction, fidelity threshold or weight budget")
    if type(seed) is not int:
        raise CompileError("Supply an integer seed")
    if labels is not None and (
        len(labels) != len(texts) or any(type(v) is not int or v not in (0, 1) for v in labels)
    ):
        raise CompileError("Supply one binary label per document")
    indices = list(range(len(texts)))
    random.Random(seed).shuffle(indices)
    cut = min(len(indices) - 2, max(2, round(len(indices) * holdout_frac)))
    test, train = indices[:cut], indices[cut:]
    if domain == "auto":
        domain = _domain([texts[i] for i in train])
    scores, coords, layers, teacher_us = _teacher(host, selector, texts, layer_band, layers)
    if not all(math.isfinite(s) for s in scores) or any(not all(map(math.isfinite, r.values())) for r in coords):
        raise CompileError("Non-finite teacher readings")
    y = np.asarray(scores, dtype=float)
    actual = y[test]
    teacher_split = actual > median(y[train])
    binary = np.asarray(labels, dtype=bool)[test] if labels is not None else teacher_split
    teacher_auc = _auc(actual, binary)
    evaluate = partial(
        _evaluate_rule, train=train, test=test, y=y, binary=binary, teacher_split=teacher_split,
        max_weights=max_weights, teacher_us=teacher_us,
    )
    tier1 = evaluate(lambda i: features(texts[i], domain))
    tier2 = evaluate(coords.__getitem__)
    metric, fidelity, saturated, boundary = _decide_saturation(
        tier1, teacher_auc if labels is not None else None, fidelity_threshold,
    )
    return CompileReport(
        host.model_id,
        selector,
        domain,
        seed,
        len(train),
        test,
        "binary" if labels is not None else "training median",
        teacher_auc,
        teacher_us,
        layers,
        tier1,
        tier2,
        fidelity_threshold,
        metric,
        fidelity,
        saturated,
        boundary,
    )
