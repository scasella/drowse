import json
import math
from typing import Any

import pytest
import torch

from drowse.errors import ConcurrentExtractionError, ManifoldArityError
from drowse.geometry.manifold import Manifold
from drowse.steering.terms import Steering
from drowse.verify import EnvelopeThresholds, InvalidEnvelopeError, evaluate_stability_envelope
from drowse.verify import envelope
from tests.support.sessions import register_vectors


def test_curved_envelope(tiny_session: Any, curve: Manifold) -> None:
    result = evaluate_stability_envelope(tiny_session, "curve%right", ["Hello"], [0.25], max_new_tokens=2)
    base, point = result.points
    assert base.mean_kl == base.target_shift == 0
    assert point.mean_kl is not None and point.mean_kl > 0
    assert point.target_shift is not None and point.target_shift != 0
    with pytest.raises(ManifoldArityError, match="2 coordinate"):
        evaluate_stability_envelope(tiny_session, "curve%0,1", ["Hello"], [0.25])


def test_caution_extends_through_safe_recovery(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    register_vectors(tiny_session, "signal")

    def trace(host: Any, prompt: str, steering: Steering, *args: Any) -> Any:
        alpha = steering.entries()["signal"][0] if steering.alphas else 0.0
        # Uniform over four, two or one token, straddling both entropy thresholds.
        logits = torch.zeros(1, 4)
        logits[:, {0.1: 2, 0.3: 1}.get(alpha, 4):] = -100
        return [0], logits, logits, torch.zeros(1)

    monkeypatch.setattr(envelope, "_trace", trace)
    result = evaluate_stability_envelope(tiny_session, "signal", ["hello"], [0.1, 0.2, 0.3])
    assert [p.zone for p in result.points] == ["safe", "caution", "safe", "collapse"]
    assert (result.safe_max_alpha, result.caution_max_alpha, result.collapse_alpha) == (0, 0.2, 0.3)


def test_immediate_collapse(tiny_session: Any) -> None:
    register_vectors(tiny_session, "signal")
    result = evaluate_stability_envelope(
        tiny_session, "signal", ["hello"], [0.1], max_new_tokens=1, thresholds=EnvelopeThresholds(entropy_floor=100)
    )
    assert result.points[0].zone == "collapse"
    assert result.collapse_alpha == 0
    assert result.safe_max_alpha is result.caution_max_alpha is None


def test_loop_boundary(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    register_vectors(tiny_session, "signal")

    def trace(host: Any, prompt: str, steering: Steering, *args: Any) -> Any:
        alpha = steering.entries()["signal"][0] if steering.alphas else 0.0
        base = torch.zeros(12, 16)
        logits = base.clone()
        ids = list(range(12))
        if alpha >= 0.4:
            logits[:, 3] = 30
            ids = [3] * 12
        if alpha == 0.8:
            logits[0, 0] = math.nan
        return ids, logits, base, torch.zeros(12)

    monkeypatch.setattr(envelope, "_trace", trace)
    result = evaluate_stability_envelope(tiny_session, "signal", ["hello"], [0.8, 0.4, 0.2, -0.3])
    assert result.safe_max_alpha == 0.2
    assert result.caution_max_alpha is None
    assert result.collapse_alpha == 0.4
    assert result.points[-2].mean_kl == pytest.approx(math.log(16))
    assert result.points[-2].repetition_rate == 1
    assert result.points[-1].zone == "collapse"
    assert result.points[-1].mean_kl is None
    json.dumps(result.to_dict(), allow_nan=False)


def test_tiny_envelope(tiny_session: Any) -> None:
    register_vectors(tiny_session, "signal")
    prior = tiny_session.tree.active_node_id
    result = evaluate_stability_envelope(tiny_session, "signal", ["Hello", "Hi"], [0.2], max_new_tokens=4)
    base, point = result.points
    assert base.mean_kl == base.target_shift == 0
    assert point.mean_kl is not None and point.mean_kl > 0
    assert point.target_shift is not None and point.target_shift > 0
    assert point.perplexity is not None and 1 <= point.perplexity < 10000
    assert tiny_session.tree.active_node_id == prior
    with tiny_session.steering("signal"), pytest.raises(ConcurrentExtractionError):
        evaluate_stability_envelope(tiny_session, "signal", ["Hello"], [0.1])


def test_thresholds() -> None:
    limits = EnvelopeThresholds()
    assert limits.zone(1, 0, 3) == "caution"
    assert limits.zone(0, 0.5, 3) == "collapse"
    assert limits.zone(0, 0, 0.1) == "collapse"
    with pytest.raises(InvalidEnvelopeError):
        EnvelopeThresholds(kl_ceiling=math.inf)


def test_behavior_surface_and_token_weighting(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from drowse.fit.naturalness import fit_behavior_manifold
    from drowse.geometry.domains import BoxAxis, BoxDomain

    register_vectors(tiny_session, "signal")
    domain = BoxDomain([BoxAxis("t", periodic=True, period=1.0)])
    coords = torch.arange(8).reshape(-1, 1) / 8
    # A smooth loop in logit space, with a known foot at each sampled node.
    logits = torch.zeros(8, 16)
    logits[:, :2] = 3 * domain.embed(coords)
    probs = logits.softmax(-1)
    surface = fit_behavior_manifold(probs, domain.embed(coords))

    def trace(host: Any, prompt: str, steering: Steering, *args: Any) -> Any:
        rows = logits[:1] if prompt == "short" else logits[1:]
        return list(range(len(rows))), rows, rows, torch.zeros(len(rows))

    monkeypatch.setattr(envelope, "_trace", trace)
    result = evaluate_stability_envelope(
        tiny_session, "signal", ["short", "long"], [0], behavior_manifold=(surface, domain, coords)
    )
    base = result.points[0]
    assert base.naturalness_dist is not None and base.naturalness_dist < 0.01
    assert base.mean_entropy == pytest.approx(float(-(probs * probs.log()).sum() / 8))
    assert base.perplexity == pytest.approx(math.exp(-float(probs.log()[range(8), [0, *range(7)]].mean())))
