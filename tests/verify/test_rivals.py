import math
from pathlib import Path
from typing import Any

import pytest
import torch

from drowse.errors import MergeError
from drowse.generation.scoring import ChoiceScore
from drowse.geometry.profile import Profile
from drowse.verify import IsolationError, VerifyError, isolate_writes, run_rivals
from drowse.verify.rivals import Rival, RivalReport, judge, log_odds
from tests.support.sessions import register_vectors
from tests.support.whitener import synthetic_whitener


def _rows(count: int, width: int = 32) -> list[torch.Tensor]:
    return list(torch.randn((count, width), generator=torch.Generator().manual_seed(3)))


def test_isolated_write_is_orthogonal_to_every_other_at_the_same_dose() -> None:
    metric = synthetic_whitener([0], 32, n=40)
    target, *others = _rows(5)
    result = isolate_writes(metric, {0: target}, [{0: o} for o in others])
    for other in others:
        assert abs(metric.mahalanobis_cosine(0, result.writes[0], other)) < 1e-4
    assert metric.mahalanobis_norm(0, result.writes[0]) == pytest.approx(metric.mahalanobis_norm(0, target), rel=1e-4)
    assert 0 < result.unique[0] < 1
    # One joint solve, so neither order nor a repeated direction matters.
    again = isolate_writes(metric, {0: target}, [{0: o} for o in [*reversed(others), others[0] * 3]])
    torch.testing.assert_close(again.writes[0], result.writes[0], rtol=1e-3, atol=1e-4)


def test_isolation_limits() -> None:
    metric = synthetic_whitener([0, 1], 32, n=40)
    a, b, c = _rows(3)
    with pytest.raises(IsolationError) as err:
        isolate_writes(metric, {0: a + b}, [{0: a}, {0: b}])
    assert err.value.user_message()[0] == 422
    # A direction that is not fitted at a layer does not constrain it there.
    partial = isolate_writes(metric, {0: a, 1: c}, [{0: b}])
    assert torch.equal(partial.writes[1], c) and partial.unique[1] == 1.0


def test_a_target_without_lift_has_no_match() -> None:
    report = RivalReport("a", 0.25, "score", 0.0, -1.0, None, None, [Rival("r", 0.0, 1, 0.5, None)], {}, "NO_LIFT")
    assert report.matching == [] and report.to_dict()["matching"] == 0


def _choice(logprob: float) -> ChoiceScore:
    return ChoiceScore("x", "x", (1,), 1, logprob, logprob, 0.0, 0.0)


def test_log_odds() -> None:
    assert log_odds([_choice(-3.0), _choice(-5.0)], 0) == pytest.approx(2.0)
    probs = [0.5, 0.3, 0.2]
    assert log_odds([_choice(math.log(p)) for p in probs], 0) == pytest.approx(0.0)
    # Far past where a probability would round to 1.
    assert log_odds([_choice(0.0), _choice(-900.0)], 0) == pytest.approx(900.0)


@pytest.mark.parametrize(("lift", "isolated", "rival", "expected"), [
    (-1.0, 1.0, (0.0, 0.0), "NO_LIFT"),
    (4.0, 1.0, (1.9, 1.0), "SPECIFIC"),
    (4.0, 2.0, (4.0, 0.9), "ENTANGLED"),
    (4.0, 2.0, (4.0, None), "ENTANGLED"),
    (4.0, 2.0, (4.0, 1.0), "NONSPECIFIC"),
    (4.0, None, (4.0, None), "NONSPECIFIC"),
])
def test_judge(lift: float, isolated: float | None, rival: tuple[float, float | None], expected: str) -> None:
    assert judge(lift, isolated, [Rival("r", 0.0, 1, *rival)]) == expected


def _entangle(session: Any) -> Any:
    """Two concepts that differ only in a small own part on top of a shared one."""
    parts = register_vectors(session, "shared", "own_a", "own_b")
    for name, own in (("a", "own_a"), ("b", "own_b")):
        session.registry.put_profile(
            name, Profile({i: 2 * parts["shared"][i] + parts[own][i] for i in parts["shared"]})
        )
    return parts


def _reader(session: Any, direction: Any) -> Any:
    duals = {i: session.whitener.apply_inv(i, d) for i, d in direction.items()}

    def score(host: Any, steering: str | None) -> float:
        if steering is None:
            return 0.0
        alpha, name = steering.split()
        return float(alpha) * sum(float(w @ duals[i]) for i, w in host.profiles[name].items())

    return score


def test_rivals_tell_a_shared_effect_from_an_own_one(tiny_session: Any) -> None:
    parts = _entangle(tiny_session)
    before = set(tiny_session.profiles)
    shared = run_rivals(tiny_session, "a", scorer=_reader(tiny_session, parts["shared"]), against=["b"])
    assert shared.lift > 0 and len(shared.matching) == 1 and shared.verdict != "SPECIFIC"
    # Reading only what "a" has and "b" lacks: the isolated rival has nothing to say.
    own = isolate_writes(tiny_session.whitener, dict(tiny_session.profiles["a"]), [dict(tiny_session.profiles["b"])])
    report = run_rivals(tiny_session, "a", scorer=_reader(tiny_session, own.writes), against=["b"])
    assert report.isolated_lift is not None and report.isolated_lift > report.lift > 0
    assert report.unique == pytest.approx(own.mean_unique) and report.verdict == "SPECIFIC"
    assert set(tiny_session.profiles) == before


def test_rivals_are_scored_at_the_target_dose(tiny_session: Any) -> None:
    register_vectors(tiny_session, "a", "b")
    tiny_session.registry.put_profile("b", Profile({i: 50 * w for i, w in tiny_session.profiles["b"].items()}))
    doses: list[float] = []

    def score(host: Any, steering: str | None) -> float:
        if steering is not None:
            doses.append(host.whitener.mahalanobis_norm(0, host.profiles[steering.split()[1]][0]))
        return 0.0

    run_rivals(tiny_session, "a", scorer=score, against=["b"])
    assert len(doses) == 6 and doses == pytest.approx([doses[0]] * 6, rel=1e-4)


def test_rivals_refuse_an_empty_field(tiny_session: Any) -> None:
    register_vectors(tiny_session, "a")
    with pytest.raises(VerifyError, match="same direction"):
        run_rivals(tiny_session, "a", scorer=lambda *_: 0.0, against=["a"])
    with pytest.raises(VerifyError, match="alpha"):
        run_rivals(tiny_session, "a", scorer=lambda *_: 0.0, alpha=0)


def test_isolate_saves_a_steerable_direction(isolated_home: Path, make_tiny_session: Any) -> None:
    session = make_tiny_session()
    _entangle(session)
    result = session.isolate("only_a", "a", ["b"])
    saved = session.profiles["only_a"]
    for layer, write in result.writes.items():
        assert session.whitener.mahalanobis_cosine(layer, saved[layer], write) == pytest.approx(1.0, abs=1e-4)
        assert abs(session.whitener.mahalanobis_cosine(layer, saved[layer], session.profiles["b"][layer])) < 1e-3
    with pytest.raises(MergeError, match="exists"):
        session.isolate("only_a", "a", ["b"])
    session.isolate("only_a", "a", ["b"], force=True)
    # It survives a new session, which reads it back from disk.
    reopened = make_tiny_session()
    with reopened.steering("0.3 local/only_a"):
        pass
