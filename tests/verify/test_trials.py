import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from drowse.verify import PromptMarginScorer, Trial, VerifyError, family_of, load_trials, run_null_arena
from drowse.verify.nulls import name_target
from drowse.verify.trials import holm, metric_digest, record_trial, trials_path
from tests.support.artifacts import MODEL, author_manifold
from tests.support.sessions import register_vectors

TRIAL = Trial("2027-01-01T00:00:00+00:00", "a", "m", 0.5, 0, [0, 1], 99, 0.3, 0.01)


def test_holm() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.9]) == [1.0, 1.0]
    assert holm([0.02]) == [0.02]


def test_family_shares_a_target_or_a_metric() -> None:
    trials = [
        TRIAL,
        replace(TRIAL, selector="b", p_value=0.5),  # same metric
        replace(TRIAL, metric="other", p_value=0.5),  # same target
        replace(TRIAL, seed=1, p_value=0.5),  # seed shopping
        replace(TRIAL, selector="b", metric="other"),  # unrelated
    ]
    family = family_of(TRIAL, trials)
    assert (family.size, family.survives, family.nulls_needed) == (4, True, 79)
    assert family.adjusted_p == pytest.approx(0.04)
    assert not family_of(replace(TRIAL, lift=-0.3), trials).survives
    alone = family_of(TRIAL, [TRIAL])
    assert (alone.size, alone.adjusted_p, alone.nulls_needed) == (1, 0.01, 19)


def test_log_keeps_the_most_precise_run(isolated_home: Path) -> None:
    assert load_trials("org/model") == []
    precise = replace(TRIAL, n_nulls=999, p_value=0.002)
    for trial in (TRIAL, precise, TRIAL, replace(TRIAL, seed=1)):
        record_trial("org/model", trial)
    assert load_trials("org/model") == [precise, replace(TRIAL, seed=1)]


@pytest.mark.parametrize("line", ["{", "[]", json.dumps({"selector": "a"})])
def test_damaged_log_is_an_error(isolated_home: Path, line: str) -> None:
    record_trial("org/model", TRIAL)
    with trials_path("org/model").open("a") as out:
        out.write(line + "\n")
    with pytest.raises(VerifyError, match="jsonl:2"):
        load_trials("org/model")


def test_metric_digest() -> None:
    scorer = PromptMarginScorer(["secret prompt"], "yes", "no")
    assert metric_digest(scorer) == metric_digest(PromptMarginScorer(["secret prompt"], "yes", "no"))
    assert metric_digest(scorer) != metric_digest(PromptMarginScorer(["other"], "yes", "no"))
    assert "secret" not in metric_digest(scorer)


def test_null_arena_records_unless_told_not_to(isolated_home: Path, make_tiny_session: Any) -> None:
    from drowse.witness.capture import capture_null_arena

    session = make_tiny_session()
    register_vectors(session, "signal")
    scorer = PromptMarginScorer(["Count"], "one", "two")
    seen: list[Trial] = []
    result = run_null_arena(session, "signal", scorer=scorer, n_nulls=2, on_trial=seen.append)
    assert load_trials(session.model_id) == seen
    assert (seen[0].p_value, seen[0].lift) == (result.p_value, result.target_delta)
    # Captured evidence is the same experiment, so it is not a second one.
    capture_null_arena(session, "signal", scorer=scorer, n_nulls=2)
    assert len(load_trials(session.model_id)) == 1
    run_null_arena(session, "signal", scorer=scorer, n_nulls=2, seed=5, record=False)
    assert len(load_trials(session.model_id)) == 1


def test_one_target_has_one_name(isolated_home: Path) -> None:
    author_manifold()
    for key in ("mood", "mood%calm", "local/mood", "local/mood%calm", "mood{2-5}"):
        assert name_target(key, MODEL) == ("local/mood", "local/mood%calm")
    assert name_target("mood%afraid", MODEL) == ("local/mood", "local/mood%afraid")
    # Not fitted for this model, or only in the session: nothing to look up.
    assert name_target("mood%calm", "org/other") == ("mood", "mood%calm")
    assert name_target("signal", MODEL) == ("signal", "signal")


def test_unwritable_log_keeps_the_result(monkeypatch: pytest.MonkeyPatch, tiny_session: Any) -> None:
    def refuse(*_: Any) -> None:
        raise OSError("read-only")

    monkeypatch.setattr("drowse.verify.nulls.record_trial", refuse)
    register_vectors(tiny_session, "signal")
    with pytest.warns(UserWarning, match="not recorded"):
        result = run_null_arena(tiny_session, "signal", scorer=lambda *_: 0.0, n_nulls=2)
    assert result.p_value == 1.0
