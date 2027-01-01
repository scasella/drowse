from typing import Any

import numpy as np
import pytest

from drowse.backends import BackendError
from drowse.backends.program_exec import ArrayOps, ProgramExecutor
from drowse.geometry.domains import BoxAxis, BoxDomain
from tests.steering import test_program_conformance as fixtures


@pytest.mark.parametrize("domain", ["open", "loop", "box", "custom", "klein", "sphere", "projective"])
def test_residual_sequence(domain: str, monkeypatch: pytest.MonkeyPatch) -> None:
    domains = fixtures._domains()
    domains["open"] = (BoxDomain([BoxAxis("t", lo=0.0, hi=1.0, periodic=False)]), [[i / 5] for i in range(6)])
    monkeypatch.setattr(fixtures, "_domains", lambda: domains)
    program = fixtures._plan(domain).program
    run = ProgramExecutor(program, ArrayOps())
    rng = np.random.default_rng(583)
    feet: list[Any] = [None] * len(program.state_lens)
    seen = set()
    for step, rows in enumerate([7, 5, 1, 1, 1, 1, 3]):
        frame = program.frame(
            prefill=rows > 1, ends_prompt=step == 1, rows=rows, gen_step=max(step - 1, 0), scores={"p": (-1.0) ** step}
        )
        seen.update(frame)
        for layer in program.layers():
            h = rng.normal(size=(rows, program.d_model))
            expected, feet = program.reference_residual(layer, h, frame, feet)
            actual = run.apply(layer, h, frame)
            assert np.linalg.norm(actual - expected) <= 1e-4 * np.linalg.norm(expected)
    assert seen == {0, 1, 2}
    run.reset()
    assert not run.feet


def test_empty_sequence_preserves_carried_foot() -> None:
    program = fixtures._plan("loop").program
    run = ProgramExecutor(program)
    run.apply(0, np.ones((1, 1, program.d_model)))
    before = run.feet.copy()
    assert before
    for shape in [(1, 0, program.d_model), (0, 1, program.d_model)]:
        hidden = np.empty(shape)
        assert run.apply(0, hidden) is hidden
        assert run.feet.keys() == before.keys()
        assert all(run.feet[k] is v for k, v in before.items())


def test_reject_vector_hidden_state() -> None:
    program = fixtures._plan("loop").program
    with pytest.raises(BackendError, match="at least 2 dimensions"):
        ProgramExecutor(program).apply(0, np.ones(program.d_model))


def test_binding_cap_before_push_and_leace() -> None:
    means, whitener = fixtures._baseline()
    builder = fixtures.PlanBuilder(n_layers=2, means=means, whitener=whitener)
    builder.add_manifold("loop", fixtures._manifold("loop", means), "n4", 1.0, 1.0)
    curve = builder.build().program
    h = np.full((3, 8), 1e-5)
    curved = ProgramExecutor(curve).apply(0, h)
    np.testing.assert_allclose(np.linalg.norm(curved, axis=1), 3 * np.linalg.norm(h, axis=1))
    builder = fixtures.PlanBuilder(n_layers=2, means=means, whitener=whitener)
    builder.add_manifold("loop", fixtures._manifold("loop", means), "n4", 1.0, 1.0)
    builder.add_vector("v", {0: fixtures.torch.arange(8).float()}, 0.5)
    builder.add_ablation("!a", {0: fixtures.torch.ones(8)}, 1.0)
    program = builder.build().program
    expected, _ = program.reference_residual(0, h, program.frame(), [None] * len(program.state_lens))
    np.testing.assert_allclose(ProgramExecutor(program).apply(0, h), expected, rtol=1e-4, atol=1e-9)
