import random
from typing import Any

import pytest
import torch

from drowse.errors import ManifoldArityError, WhitenerError
from drowse.geometry.manifold import Manifold
from drowse.geometry.whitener import LayerWhitener
from drowse.store.templates import TemplateContext, TemplateFolder
from drowse.verify import NullArenaError, TemplateChoiceScorer, VerifyError, run_null_arena
from drowse.verify.nulls import matched_nulls, resolve_target
from tests.support.server import mock_session
from tests.support.sessions import register_vectors
from tests.support.whitener import synthetic_whitener


def test_empty_template_inputs() -> None:
    context = TemplateContext(({"role": "user", "content": "Count"},), "Answer [X]")
    for template in (
        TemplateFolder("word", "[X]", ("one", "two"), ()),
        TemplateFolder("word", "[X]", (), (context,)),
    ):
        with pytest.raises(NullArenaError):
            TemplateChoiceScorer(template)(mock_session(), None)


def test_bool_alpha() -> None:
    with pytest.raises(VerifyError, match="alpha"):
        run_null_arena(mock_session(), "signal", scorer=lambda *_: 0.0, alpha=True)


def test_requires_metric() -> None:
    with pytest.raises(WhitenerError):
        run_null_arena(mock_session(whitener=None), "signal", scorer=lambda *_: 0.0)


def test_exhausted_neutral_span() -> None:
    axis = torch.tensor([1.0, 0.0])
    metric = LayerWhitener.from_factors({0: torch.stack([axis, -axis])}, {0: 1.0}, {0: torch.zeros(2)})
    with pytest.raises(NullArenaError, match="no orthogonal neutral direction"):
        matched_nulls(metric, 0, axis, None, 3, torch.Generator())


def test_curved_target_uses_neutral_chord(tiny_session: Any, curve: Manifold) -> None:
    target = resolve_target(tiny_session, "curve%right")
    chord = curve.manifold_point(1, 1.0) - curve.manifold_point(1, 0.0)
    torch.testing.assert_close(target.writes[1], chord)
    dual = target.metric.apply_inv(1, chord)

    def score(host: Any, steering: str | None) -> float:
        return float(host.profiles[steering.split()[1]][1] @ dual) if steering else 0.0

    result = run_null_arena(tiny_session, "curve%1", scorer=score, n_nulls=5)
    assert result.target_delta == pytest.approx(float(chord @ dual))
    assert len(result.null_deltas) == 5 and result.null_max < result.target_delta


def test_curved_target_wrong_arity(tiny_session: Any, curve: Manifold) -> None:
    with pytest.raises(ManifoldArityError, match="intrinsic dimension 1") as err:
        run_null_arena(tiny_session, "curve%0,1", scorer=lambda *_: 0.0)
    assert err.value.user_message()[0] == 422


@pytest.mark.parametrize("neutral", [True, False])
def test_subspace_and_norm(neutral: bool) -> None:
    metric = synthetic_whitener([0], 32, n=7)
    z, _, _ = metric.woodbury_factors(0, device=torch.device("cpu"), dtype=torch.float32)
    # Fitted orthonormal rows in a plane different from the neutral span.
    rows = torch.eye(32)[:2]
    basis = torch.linalg.solve_triangular(torch.linalg.cholesky(metric.subspace_gram(0, rows)), rows, upper=False)
    target = basis[0] * 2.7

    def sample() -> torch.Tensor:
        return matched_nulls(metric, 0, target, basis[:1] if neutral else basis, 99, torch.Generator().manual_seed(4))

    draws = sample()
    assert torch.equal(draws, sample())
    assert (metric.mahalanobis_norms(0, draws) / metric.mahalanobis_norm(0, target) - 1).abs().max() < 1e-4
    span = z if neutral else basis
    assert (draws @ span.pinverse() @ span - draws).abs().max() < 1e-4
    if neutral:
        assert (draws @ metric.apply_inv(0, target)).abs().max() < 1e-4


def test_positive_and_negative(tiny_session: Any) -> None:
    register_vectors(tiny_session, "signal")
    original = set(tiny_session.profiles)
    dual = tiny_session.whitener.apply_inv(0, tiny_session.profiles["signal"][0])

    def score(host: Any, steering: str | None) -> float:
        if steering is None:
            return 0.0
        write = host.profiles[steering.split()[1]]
        assert set(write) == {0}
        return float(write[0] @ dual)

    verified = run_null_arena(tiny_session, "signal", scorer=score, layers=[0])
    assert verified.verdict == "VERIFIED_CAUSAL" and verified.p_value == 0.01
    rng = random.Random(0)
    noise = run_null_arena(tiny_session, "signal", scorer=lambda *_: rng.gauss(0, 1))
    assert noise.verdict == "INDISTINGUISHABLE_FROM_NULL" and noise.p_value > 0.05
    # A finite noise experiment can also fall in the nominal 5% tail.
    rng = random.Random(8)
    borderline = run_null_arena(tiny_session, "signal", scorer=lambda *_: rng.gauss(0, 1))
    assert borderline.p_value == 0.02 and borderline.verdict == "BORDERLINE"
    assert set(tiny_session.profiles) == original


def test_tiny_choices_and_cleanup(tiny_session: Any) -> None:
    register_vectors(tiny_session, "signal")
    template = TemplateFolder(
        "word", "[X]", ("one", "two"), (TemplateContext(({"role": "user", "content": "Count"},), "Answer [X]"),)
    )
    result = run_null_arena(tiny_session, "signal", scorer=TemplateChoiceScorer(template), n_nulls=3)
    assert len(result.null_deltas) == 3
    assert result.p_value == (1 + sum(x >= result.target_delta for x in result.null_deltas)) / 4

    def fail(host: Any, steering: str | None) -> float:
        if steering:
            raise RuntimeError("failed scorer")
        return 0.0

    with pytest.raises(RuntimeError, match="failed scorer"):
        run_null_arena(tiny_session, "signal", scorer=fail, n_nulls=2)
    assert not any(name.startswith("verify_") for name in tiny_session.profiles)


def test_fitted_position_is_resolved_in_the_original_frame(tiny_session: Any) -> None:
    from drowse.geometry.domains import CustomDomain
    from drowse.geometry.manifold import Manifold
    from drowse.geometry.subspace import fit_affine_subspace
    from drowse.verify import evaluate_stability_envelope

    mean = tiny_session.layer_means[1]
    centers = torch.randn((3, len(mean)), generator=torch.Generator().manual_seed(1))
    frame = fit_affine_subspace(
        centers, neutral_mean=mean, n_components=2, whitener=tiny_session.whitener, layer=1
    ).subspace
    m = Manifold(
        "fan",
        CustomDomain(2),
        ["first", "second", "third"],
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]),
        {1: frame},
        mahalanobis_share={1: 1.0},
    )
    tiny_session.registry.put_manifold("fan", m)
    assert frame.node_coords is not None
    expected = frame.node_coords[1] @ frame.basis
    actual: list[torch.Tensor] = []

    def measure(host: Any, steering: str | None) -> float:
        if steering:
            actual.append(host.profiles[steering.split()[1]][1])
        return 0.0

    result = run_null_arena(tiny_session, "fan%second{1}", scorer=measure, n_nulls=7)
    assert result.p_value == 1
    torch.testing.assert_close(actual[0], expected)
    for row in actual:
        torch.testing.assert_close((row @ frame.read.T) @ frame.basis, row)
    scan = evaluate_stability_envelope(tiny_session, "fan%second{1}", ["Hello"], [0.25], max_new_tokens=2)
    assert scan.points[1].target_shift == pytest.approx(2.0, abs=1e-4)


def test_probe_scorer(tiny_session: Any) -> None:
    from drowse.verify import PromptMarginScorer

    register_vectors(tiny_session, "signal")
    tiny_session.add_probe("signal")
    result = run_null_arena(tiny_session, "signal", scorer=PromptMarginScorer(["Hello"], probe="signal"), n_nulls=2)
    assert result.target_delta > 0
