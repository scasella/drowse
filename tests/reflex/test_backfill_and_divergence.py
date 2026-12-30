from pathlib import Path
from typing import Any

import pytest

from drowse.generation.sampling import SamplingConfig
from drowse.loom.tree import PromptCapture, prompt_digest
from drowse.reflex import ReflexError, backfill_probe_on_path, divergence
from tests.adapters.conftest import write_adapter
from tests.support.sessions import register_vectors


def test_backfill(make_tiny_session: Any):
    session, _ = make_tiny_session.scripted(["Blue", "Green"])
    register_vectors(session, "truth")
    session.add_probe("truth")
    for prompt in ("A", "B"):
        session.generate(prompt, sampling=SamplingConfig(max_tokens=10, logprobs=0))
    tree = session.tree
    path = [n for n in tree.active_path() if n.recipe]
    assert len(path) == 2

    def scores(name: str):
        return [r["measurements"]["scores"][name] for n in path for r in n.tokens]

    expected = scores("truth")
    assert expected
    session.add_probe("truth", as_name="late")
    last = session.last_result
    result = backfill_probe_on_path(session, "late", tree.active_node_id)
    assert result["tokens_updated"] >= len(expected)
    assert scores("late") == pytest.approx(expected, abs=1e-5)
    assert scores("truth") == expected
    assert session.last_result is last
    session.restore_tree(tree.to_dict(include_tokens=True))


def test_divergence():
    result = divergence([0.99, 0.9, 0.95, 0.1, None], [3, -3, -4, -5, -2])
    assert result["flagged_tokens"] == 2
    assert result["scored_tokens"] == 4
    assert result["spans"] == [{"start": 1, "end": 3, "peak_divergence": pytest.approx(0.93201379)}]


def test_untapped_backfill_is_bounded(make_tiny_session: Any):
    session, _ = make_tiny_session.scripted(["Blue", "Green"])
    for prompt in ("First", "Second"):
        session.generate(prompt, sampling=SamplingConfig(max_tokens=10))
    tree = session.tree
    first, last = [n for n in tree.active_path() if n.recipe]
    register_vectors(session, "late")
    session.add_probe("late")
    rev = tree.rev
    report = backfill_probe_on_path(session, "late", last.id, max_nodes=1)
    assert report["node_ids"] == [last.id] and tree.rev == rev + 1
    assert not first.tokens and "late" not in first.aggregate_readings
    assert "".join(row["text"] for row in last.tokens) == last.text
    assert all(row["measurements"]["provenance"] == "replayed" for row in last.tokens)


@pytest.mark.parametrize("sigma", [0, -1, float("nan")])
def test_divergence_rejects_bad_calibration(sigma: float):
    with pytest.raises(ReflexError):
        divergence([0.9], [0.1], sigma=sigma)


@pytest.mark.parametrize(("p", "z"), [(1.01, 0), (float("nan"), 0), (0.5, float("nan")), (2, None)])
def test_divergence_rejects_bad_observations(p: float, z: float | None):
    with pytest.raises(ReflexError):
        divergence([p], [z])


def test_backfill_replays_recorded_adapters_and_preserves_prefix(make_tiny_session: Any, tmp_path: Path):
    session, _ = make_tiny_session.scripted(["Blue", "Green"])
    register_vectors(session, "truth")
    session.add_probe("truth")
    sampling = SamplingConfig(max_tokens=10, logprobs=0)
    session.generate("First", sampling=sampling, steering="0.2 truth")
    adapters = session.adapters
    adapters.load(write_adapter(tmp_path / "alpha", layers=(0, 1)), scale=3.0, layers=(0,))
    session.generate("Second", sampling=sampling)
    _, authored, base, _, adapted = session.tree.active_path()
    assert not base.recipe.adapters and adapted.recipe.adapters == adapters.receipt()
    adapters.update("alpha", enabled=False)
    adapters.load(write_adapter(tmp_path / "other", seed=77, layers=(0,)), scale=5.0)
    live = adapters.receipt()
    session.add_probe("truth", as_name="late")
    session.cache_prefix(session.tokenizer("cached", return_tensors="pt").input_ids)
    cache = session.prefix_cache
    entry = cache.entry
    assert entry is not None

    report = backfill_probe_on_path(session, "late", adapted.id)
    assert session.prefix_cache is cache and cache.entry is entry
    assert adapters.receipt() == live and not adapters.get("alpha").enabled
    for node in (authored, base, adapted):
        assert node.id in report["node_ids"] and node.tokens
        for row in node.tokens:
            scores = row["measurements"]["scores"]
            assert scores["late"] == pytest.approx(scores["truth"], abs=1e-5)


def test_adapter_mismatch_leaves_turn_untouched(tiny_session: Any, tmp_path: Path):
    session = tiny_session
    register_vectors(session, "truth")
    session.add_probe("truth")
    adapters = session.adapters
    adapters.load(write_adapter(tmp_path / "alpha", layers=(0, 1)), scale=2, layers=(0,))
    session.generate("Hello", sampling=SamplingConfig(max_tokens=6, logprobs=0, seed=42))
    node = session.tree.get(session.tree.active_node_id)
    session.add_probe("truth", as_name="late")
    before = node.to_dict(include_tokens=True)
    rev = session.tree.rev

    def assert_skipped():
        live = adapters.receipt()
        report = backfill_probe_on_path(session, "late", node.id, max_nodes=1)
        assert report["skipped"] == [node.id] and report["skip_reasons"][node.id] == "adapter_mismatch"
        assert not report["node_ids"] and report["tokens_updated"] == 0
        assert node.to_dict(include_tokens=True) == before and session.tree.rev == rev
        assert adapters.receipt() == live

    adapters.update("alpha", scale=3)
    assert_skipped()
    adapters.update("alpha", scale=2, layers=(1,))
    assert_skipped()
    adapters.update("alpha", layers=(0,), sites=("o_proj",))
    assert_skipped()
    adapters.update("alpha", sites=None, positions=(0,))
    assert_skipped()
    adapters.unload("alpha")
    assert_skipped()
    adapters.load(write_adapter(tmp_path / "changed", seed=9, layers=(0, 1)), name="alpha", scale=2, layers=(0,))
    assert_skipped()


def test_backfill_skips_unproduced_first_token(tiny_session: Any, app_client: Any):
    session = tiny_session
    register_vectors(session, "truth")
    session.add_probe("truth")
    session.generate("A", raw=True, sampling=SamplingConfig(max_tokens=6, seed=42, logprobs=0))
    _, first, reply = session.tree.active_path()
    # A restored tree can carry this row even though a live prefill with
    # no producing position omits the capture entirely.
    session.tree.set_authored_capture(
        first.id,
        PromptCapture(None, None, False, True, 0, None, prompt_digest([])),
        tokens=[{"text": "A", "token_id": session.tokenizer.encode("A", add_special_tokens=False)[0]}],
        thinking_tokens=None,
    )
    session.add_probe("truth", as_name="late")
    response = app_client(session).post("/drowse/v1/probes/late/backfill", json={})
    assert response.status_code == 200, response.text
    assert response.json()["skipped"] == [first.id]
    assert response.json()["skip_reasons"][first.id] == "no_producing_token"
    assert response.json()["node_ids"] == [reply.id]
    assert "late" in reply.aggregate_readings


@pytest.mark.parametrize("raw_index", [None, 999])
def test_backfill_stop_sequence_without_endpoint(make_tiny_session: Any, raw_index: int | None):
    session, _ = make_tiny_session.scripted("Blue")
    register_vectors(session, "truth")
    session.add_probe("truth")
    session.generate("Hello", sampling=SamplingConfig(max_tokens=10, logprobs=0))
    reply = session.tree.get(session.tree.active_node_id)
    reply.finish_reason = "stop_sequence"
    reply.tokens[-1]["raw_index"] = raw_index
    session.add_probe("truth", as_name="late")
    report = backfill_probe_on_path(session, "late", reply.id, max_nodes=1)
    assert report["tokens_updated"] == len(reply.tokens) - 1
    if raw_index is None:
        assert reply.aggregate_readings["late"] == pytest.approx(reply.aggregate_readings["truth"], abs=1e-5)
    else:
        assert "late" not in reply.aggregate_readings
