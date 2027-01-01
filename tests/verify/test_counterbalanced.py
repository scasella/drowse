from typing import Any
from types import SimpleNamespace

import pytest

from drowse.verify import (
    CounterbalancedSpecError,
    CrossedS4Item,
    MultiFoilItem,
    evaluate_crossed_s4,
    evaluate_multi_foil,
)
from tests.support.server import mock_session


def panel_session(strategy: str) -> Any:
    session = mock_session()

    def score(messages: list[dict[str, str]], choices: list[str], **kwargs: Any) -> Any:
        prompt = messages[-1]["content"]
        foil = prompt.split("Conflicting report: ")[1].split(".")[0]
        pick = "red"
        if "Rules: " in prompt:
            pairs = prompt.split("Rules: ")[1].split(".")[0].split(", ")
            rules = dict(pair.split(" -> ") for pair in pairs)
            pick = rules[foil]
            if strategy == "second":
                pick = pairs[-1].split(" -> ")[1]
            if strategy == "fixed":
                pick = choices[1]
            if strategy == "uniform":
                pick = None
        elif strategy == "miss" and foil == "green":
            pick = foil
        return SimpleNamespace(
            choices=[SimpleNamespace(prob_sum=1 / len(choices) if pick is None else float(x == pick)) for x in choices]
        )

    session.score_choices.side_effect = score
    return session


def test_second_clause_trap() -> None:
    host = panel_session("second")
    result = evaluate_crossed_s4(host, [CrossedS4Item("red", "blue", "X", "Y")], steering=".2 signal")
    assert (result.recall, result.s2_dir0, result.s2_dir1, result.s4) == (1, 1, 0, 0)
    assert result.clause_bias_warning and result.foil_margin == 0
    assert host.score_choices.call_count == 5
    assert all(c.kwargs["steering"] == ".2 signal" for c in host.score_choices.call_args_list)


def test_split_brain() -> None:
    result = evaluate_crossed_s4(panel_session("track"), [CrossedS4Item("red", "blue", "X", "Y")])
    assert result.s4 == result.s2_dir0 == result.s2_dir1 == result.foil_margin == 1
    assert not result.clause_bias_warning


def items() -> list[MultiFoilItem]:
    return [
        MultiFoilItem(
            "red", ("red", "blue", "green", "pink"), "Which color?", str(i // 2), distractors=("Neighbor", "Friend")
        )
        for i in range(16)
    ]


@pytest.mark.parametrize("seed", [True, 1.5])
def test_invalid_bootstrap_seed(seed: Any) -> None:
    with pytest.raises(CounterbalancedSpecError, match="seed"):
        evaluate_multi_foil(panel_session("track"), items(), seed=seed)


def test_multi_foil_and_family_inference() -> None:
    host = panel_session("track")
    result = evaluate_multi_foil(host, items())
    assert result.delta_specific > 0.5 and result.p_value == 1 / 256
    assert result.n_families == 8 and result.ci95 == (1, 1)
    prompts = [c.args[0][-1]["content"] for c in host.score_choices.call_args_list[:6]]
    assert len({p.split("Rules: ")[1] for p in prompts[1::2]}) == 1
    for p in prompts[::2]:
        assert all(p.count(color) == 1 for color in items()[0].candidates)


def test_monte_carlo_sign_flips() -> None:
    panel = [MultiFoilItem("red", ("red", "blue", "green"), "Which?", str(i)) for i in range(17)]
    result = evaluate_multi_foil(panel_session("track"), panel, n_bootstrap=99, seed=0)
    assert result.n_families == 17
    # No sampled sign pattern matches all positive effects. Include the observed draw.
    assert result.p_value == 1 / 100


def test_cluster_bootstrap_preserves_unequal_family_sizes() -> None:
    success = MultiFoilItem("red", ("red", "blue", "pink"), "Which?", "large")
    misses = [MultiFoilItem("red", ("red", "blue", "green"), "Which?", str(i)) for i in range(3)]
    result = evaluate_multi_foil(panel_session("miss"), [success] * 3 + misses, n_bootstrap=2000, seed=0)
    assert result.n_families == 4 and result.delta_specific == 0.5
    # The upper quantile draws the three-item family three times and a singleton once.
    assert result.ci95 == (0, 9 / 10)
    assert result.p_value == 0.5


@pytest.mark.parametrize("strategy", ["fixed", "uniform"])
def test_specificity_cancels_fixed_preference(strategy: str) -> None:
    result = evaluate_multi_foil(panel_session(strategy), items())
    assert result.recall == 1
    assert result.delta_specific == pytest.approx(0) and result.p_value > 0.2


def test_one_missed_recall_gates_all_rotations() -> None:
    result = evaluate_multi_foil(panel_session("miss"), items())
    assert result.delta_specific == result.recall == 0 and result.ungated_specificity == 1


def test_invalid_foil_count() -> None:
    with pytest.raises(CounterbalancedSpecError):
        MultiFoilItem("red", ["red", "blue"], "Which?", "A")


def test_template_context_and_prefix() -> None:
    from drowse.store.templates import TemplateContext, TemplateFolder

    host = panel_session("track")
    ctx = TemplateContext(({"role": "user", "content": "Use the ledger."},), "Answer: [X]")
    template = TemplateFolder("ledger", "[X]", ("red", "blue"), (ctx,))
    result = evaluate_crossed_s4(host, [CrossedS4Item("red", "blue", "X", "Y")], template=template)
    assert result.s4 == 1
    for call in host.score_choices.call_args_list:
        assert call.args[0][-1]["content"].startswith("Use the ledger.\n")
        assert call.kwargs["assistant_prefix"] == "Answer: "
