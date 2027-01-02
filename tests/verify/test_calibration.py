"""No selection on held-out cases, no silent regressions, and no fake probabilities."""
from __future__ import annotations

import json
import math
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from drowse.cli.main import main
from drowse.generation.scoring import ChoiceScore, ChoiceScores
from drowse.steering.grammar import parse_expr
from drowse.verify import CalibrationCase, CalibrationSpec, VerifyError, calibrate_steering
from tests.support.sessions import register_vectors


def spec(**changes: Any) -> CalibrationSpec:
    cases = [
        {"split": split, "kind": kind, "prompt": f"{split} {kind}", "preferred": "yes", "other": "no"}
        for split in ("tune", "holdout") for kind in ("target", "preserve")
    ]
    return CalibrationSpec.model_validate({
        "selector": "signal", "cases": cases, "alphas": [0.3, 0.1, 0.2],
        "scan_bands": False, "min_gain": 0.1, "max_drop": 0.05, **changes,
    })


def _scores(p: float) -> ChoiceScores:
    def choice(name: str, token: int, prob: float) -> ChoiceScore:
        return ChoiceScore(name, name, (token,), 1, math.log(prob), math.log(prob), prob, prob)
    return ChoiceScores((choice("yes", 1, p), choice("no", 2, 1 - p)))


def test_packaged_example_is_fresh_and_split() -> None:
    first = CalibrationSpec.example()
    assert first.selector == "default/formal.casual%formal"
    assert len(first.cases) == 10 and first.instruction
    first.cases.pop()
    assert len(CalibrationSpec.example().cases) == 10


def test_render_saved_search_without_retesting(
    tiny_session: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from drowse.cli.verbs import experiment
    from drowse.web.report import render_study_html

    register_vectors(tiny_session, "signal")
    report = calibrate_steering(tiny_session, spec(scan_bands=True, instruction="Hint"))
    source, html, blind = (tmp_path / name for name in ("search.json", "report.html", "blind.html"))
    source.write_text(report.model_dump_json())
    monkeypatch.setattr(experiment, "open_session", lambda *a, **kw: pytest.fail("rescored a saved study"))
    command = ["experiment", "report", str(source), "--html", str(html)]
    with pytest.raises(SystemExit) as failure:
        main([*command, "--blind-html", str(blind)])
    assert failure.value.code == 2 and not html.exists() and not blind.exists()
    main(command)
    expected = render_study_html(report)
    assert html.read_text() == expected
    for key in ("selected", "grid", "scores"):
        bad = report.model_dump(mode="json")
        if key == "selected":
            bad["selected"] = len(report.candidates)
        elif key == "grid":
            bad["candidates"].pop()
        else:
            bad["candidates"][0]["tune"]["scores"][0]["case_index"] = 99
        source.write_text(json.dumps(bad))
        with pytest.raises(SystemExit) as invalid:
            main(command)
        assert invalid.value.code == 2 and html.read_text() == expected


def test_search_rejects_flips_and_does_not_shop_the_holdout(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    session = tiny_session
    register_vectors(session, "signal")
    calls: list[tuple[str, str | None]] = []

    def score(messages: Any, choices: Any, *, steering: str | None) -> ChoiceScores:
        prompt = messages[0]["content"]
        calls.append((prompt, steering))
        if prompt.startswith("Instruction\n\n"):
            assert not steering
            return _scores(0.8)
        if steering is None:
            return _scores(0.51)
        alpha = parse_expr(steering).entries()["signal"][0]
        if prompt.endswith("preserve"):
            # A control flip is a failure even when the loss is below budget.
            return _scores(0.49 if alpha == 0.1 else 0.52)
        return _scores(0.52 if prompt == "holdout target" and alpha == 0.2 else 0.76)

    monkeypatch.setattr(session, "score_choices", score)
    report = calibrate_steering(session, spec(instruction="Instruction"))
    assert report.selected == 2 and report.candidates[2].alpha == 0.2
    assert report.candidates[1].tune.regressions == 1
    assert report.candidates[1].tune.worst_drop == pytest.approx(0.02)
    assert report.outcome == "failed" and report.holdout and not report.holdout.passed
    assert report.prompted_holdout and report.prompted_holdout.passed
    # Only the selected intervention is tested on the held-out set. A
    # runner-up with a higher gain would have passed if tried.
    assert [expr for prompt, expr in calls if prompt.startswith("holdout") and expr] == ["0.2 signal"] * 2
    first_test = next(i for i, (prompt, _) in enumerate(calls) if "holdout" in prompt)
    assert all("tune" in prompt for prompt, _ in calls[:first_test])
    assert all("holdout" in prompt for prompt, _ in calls[first_test:])
    assert sum(1 for prompt, expr in calls if prompt == "tune target" and expr is None) == 1


def test_no_candidate_stops_before_holdout(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    register_vectors(tiny_session, "signal")

    def score(messages: Any, choices: Any, *, steering: str | None) -> ChoiceScores:
        prompt = messages[0]["content"]
        assert "holdout" not in prompt
        return _scores(0.7 if not steering else 0.64 if prompt.endswith("preserve") else 0.91)

    monkeypatch.setattr(tiny_session, "score_choices", score)
    report = calibrate_steering(tiny_session, spec(instruction="Hint"))
    assert report.outcome == "no_match" and report.selected is None
    assert report.holdout is None and report.prompted_holdout is None
    assert all(not c.tune.passed and c.tune.regressions == 0 for c in report.candidates)


def test_existing_miss_is_disclosed_separately_from_a_regression(
    tiny_session: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_vectors(tiny_session, "signal")

    def score(messages: Any, choices: Any, *, steering: str | None) -> ChoiceScores:
        if messages[0]["content"].endswith("preserve"):
            return _scores(0.4)
        return _scores(0.8 if steering else 0.5)

    monkeypatch.setattr(tiny_session, "score_choices", score)
    report = calibrate_steering(tiny_session, spec())
    assert report.holdout and report.holdout.passed
    assert report.holdout.controls == report.holdout.baseline_misses == 1
    assert report.holdout.regressions == 0


def test_no_hidden_instruction_overlap_with_holdout(tiny_session: Any) -> None:
    cases = [row.model_dump() for row in spec().cases]
    cases[-1]["prompt"] = "Instruction\n\n" + cases[0]["prompt"]
    with pytest.raises(VerifyError, match="identical prompt tokens"):
        calibrate_steering(tiny_session, spec(instruction="Instruction", cases=cases))


def test_required_advantage_over_prompting_applies_to_both_splits(
    tiny_session: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_vectors(tiny_session, "signal")
    held_out: set[str] = set()

    def score(messages: Any, choices: Any, *, steering: str | None) -> ChoiceScores:
        prompt = messages[0]["content"]
        if prompt.endswith("preserve"):
            return _scores(0.9)
        if prompt.startswith("Hint"):
            return _scores(0.8)
        if not steering:
            return _scores(0.5)
        if prompt.startswith("holdout"):
            held_out.add(steering)
            return _scores(0.83)
        return _scores(0.91 if steering == "0.2 signal" else 0.81)

    monkeypatch.setattr(tiny_session, "score_choices", score)
    result = calibrate_steering(tiny_session, spec(instruction="Hint", min_advantage=0.12))
    assert result.outcome == "no_match" and not held_out
    result = calibrate_steering(tiny_session, spec(instruction="Hint", min_advantage=0.05))
    assert result.selected == 2 and held_out == {"0.2 signal"}
    assert result.candidates[2].tune.advantage == pytest.approx(0.11)
    assert result.holdout and result.holdout.advantage == pytest.approx(0.03)
    assert result.holdout.gain > 0.3 and result.outcome == "failed"
    assert result.prompted_holdout and result.prompted_holdout.passed


def test_layers_and_signed_recipes_are_the_ones_scored(tiny_session: Any) -> None:
    register_vectors(tiny_session, "signal")
    before = tiny_session.tree.to_dict()
    report = calibrate_steering(tiny_session, spec(selector="signal{0,2-3}", scan_bands=True, alphas=[-0.1, 0.2]))
    assert len(report.candidates) == 8
    for row in report.candidates:
        assert row.layers == {"selected": [0, 2, 3], "early": [0], "middle": [2], "late": [3]}[row.band]
        scope = tiny_session.steering(row.steering)
        assert list(next(iter(scope.term_layers().values())).layers) == row.layers
        sample = row.tune.scores[0]
        case = report.spec.cases[sample.case_index]
        actual = tiny_session.score_choices(
            [{"role": "user", "content": case.prompt}], [case.preferred, case.other], steering=row.steering,
        ).choices
        assert sample.after == pytest.approx(actual[0].prob_sum)
        assert sample.log_odds == pytest.approx(actual[0].sum_logprob - actual[1].sum_logprob)
    assert tiny_session.tree.to_dict() == before
    assert report.model.fingerprint
    json.dumps(report.model_dump(mode="json"), allow_nan=False)


def test_position_and_layers(tiny_session: Any, curve: Any) -> None:
    report = calibrate_steering(tiny_session, spec(selector="curve%left", scan_bands=True))
    assert len(report.candidates) == 3  # one layer, no duplicate subsets
    assert report.candidates[0].steering == "0.3 curve%left"
    with pytest.raises(VerifyError, match="Curved"):
        calibrate_steering(tiny_session, spec(selector="curve%left", alphas=[-0.1]))


def test_duplicate_holdout_and_missing_controls() -> None:
    cases = [row.model_dump() for row in spec().cases]
    cases[-1]["prompt"] = "   ｔｕｎｅ   TARGET\n"
    with pytest.raises(ValidationError, match="repeats a prompt"):
        spec(cases=cases)
    cases[-1].update(prompt="different", kind="target")
    with pytest.raises(ValidationError, match="preserve"):
        spec(cases=cases)
    with pytest.raises(ValidationError):
        CalibrationCase.model_validate({**cases[-1], "preferred": "no "})


@pytest.mark.parametrize("change", [
    {"min_gain": 0}, {"max_drop": 1.1}, {"alphas": []}, {"alphas": [0.1, 0.1]}, {"alphas": [0]},
    {"selector": "   "}, {"alphas": [True]}, {"alphas": [math.inf]}, {"instruction": " "}, {"unknown": 1},
    {"alphas": [0.1234567]}, {"min_advantage": 0.01}, {"min_advantage": 0, "instruction": "Hint"},
])
def test_invalid_study(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        spec(**change)


def test_partial_results_never_select(tiny_session: Any) -> None:
    register_vectors(tiny_session, "signal")
    cache = tiny_session.prefix_cache
    event = threading.Event()

    def progress(message: str) -> None:
        if message.startswith("Testing 2/"):
            event.set()

    with pytest.raises(VerifyError, match="stopped"):
        calibrate_steering(tiny_session, spec(), on_progress=progress, cancel=event)
    assert tiny_session.prefix_cache is cache
    cases = [row.model_dump() for row in spec().cases]
    cases[0]["other"] = "yesterday"  # byte tokenizer: 'yes' is a strict token prefix
    with pytest.raises(VerifyError, match="prefix"):
        calibrate_steering(tiny_session, spec(cases=cases))


def test_http_and_cli_regression_gate(
    tiny_session: Any, app_client: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from drowse.cli.verbs import experiment

    register_vectors(tiny_session, "signal")
    client = app_client(tiny_session)
    path = "/drowse/v1/verify/calibrate"
    body = spec(min_gain=1.0).model_dump(mode="json")
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    failed = response.json()
    assert failed["outcome"] == "no_match"
    assert client.post(path, json={**body, "cases": body["cases"] * 2}).status_code == 400
    source = tmp_path / "experiment.json"
    source.write_text(json.dumps(failed))
    monkeypatch.setattr(experiment, "open_session", lambda args, **kw: nullcontext(tiny_session))
    html = tmp_path / "failed.html"
    with pytest.raises(SystemExit) as stopped:
        main(["experiment", "calibrate", "m", str(source), "-j", "--check", "--html", str(html)])
    assert stopped.value.code == 1
    assert json.loads(capsys.readouterr().out) == failed
    assert '"outcome":"no_match"' in html.read_text(encoding="utf-8")
    source.write_text(json.dumps({**body, "alphas": [0]}))
    monkeypatch.setattr(experiment, "open_session", lambda *a, **kw: pytest.fail("loaded before validation"))
    with pytest.raises(SystemExit) as invalid:
        main(["experiment", "calibrate", "m", str(source)])
    assert invalid.value.code == 2
