from typing import Any
import torch
from drowse.generation.decode import GenerationConfig, GenerationState, generate_steered
from drowse.generation.sampling import SamplingConfig
from drowse.reflex import ReflexSpec, generate_with_reflex
from tests.support.decode import StopTokenizer, scripted_model
from tests.support.sessions import register_vectors


def test_repetition_and_pulse(monkeypatch: Any):
    from drowse.generation import decode

    temperatures = []
    original = decode._sampler_candidates

    def sampler(logits: torch.Tensor, config: GenerationConfig, topk: int):
        temperatures.append(config.temperature)
        return original(logits, config, topk)

    monkeypatch.setattr(decode, "_sampler_candidates", sampler)
    state = GenerationState()
    tokenizer: Any = StopTokenizer()
    ids = generate_steered(
        scripted_model([0]),
        tokenizer,
        torch.tensor([[1]]),
        GenerationConfig(max_new_tokens=32, temperature=0),
        state,
        reflexes=[
            ReflexSpec("anti_collapse", patience=2, action="pulse"),
            ReflexSpec("anti_collapse", entropy_floor=0, patience=2),
        ],
    )
    assert len(ids) == 6 and state.finish_reason == "reflex_stop"
    assert temperatures == [0, 0, 1.5, 0, 1.5, 0]
    assert [e["position"] for e in state.reflex_events] == [1, 3, 5]


def test_branch(tiny_session: Any):
    register_vectors(tiny_session, "truth")
    tiny_session.add_probe("truth")
    runs = generate_with_reflex(
        tiny_session,
        "Hello",
        sampling=SamplingConfig(max_tokens=6, seed=42),
        reflexes=[ReflexSpec("branch_on_doubt", probe="truth", threshold=1e6, k=2)],
    )
    assert len(runs) == 3 and len(set(runs.node_ids)) == 3
    assert runs.first.reflex_events[0]["position"] == 0
    assert len(runs.metrics["branch_scores"]) == 2
    for branch in runs[1:]:
        assert branch.tokens[:1] == runs.first.tokens
        assert len(branch.tokens) > 1


def test_default(tiny_session: Any):
    sampling = SamplingConfig(seed=8, max_tokens=6, logprobs=3)
    logits = []

    def record(_module: Any, _args: Any, output: Any):
        logits.append(output.logits.detach().clone())

    handle = tiny_session.model.register_forward_hook(record)
    try:
        a = tiny_session.generate("hi", stateless=True, sampling=sampling).first
        first, logits = logits, []
        b = tiny_session.generate("hi", stateless=True, sampling=sampling, reflexes=None).first
    finally:
        handle.remove()
    assert first and all(torch.equal(x, y) for x, y in zip(first, logits, strict=True))
    assert a.tokens == b.tokens and a.logprobs == b.logprobs and not b.reflex_events


def test_late_doubt_stops_after_low_step():
    state = GenerationState()
    tokenizer: Any = StopTokenizer()
    ids = generate_steered(
        scripted_model([1, 0, 2, 1, 0]),
        tokenizer,
        torch.tensor([[1]]),
        GenerationConfig(max_new_tokens=10, temperature=0),
        state,
        score_callback=lambda step: {"truth": -2.0 if step == 2 else 2.0},
        reflexes=[ReflexSpec("branch_on_doubt", probe="truth", divergence_threshold=0.8)],
    )
    assert ids == [1, 0, 2]
    assert state.reflex_events[0]["position"] == 2
    assert state.reflex_events[0]["probe_value"] == -2.0


def test_cancelled_branch_needs_no_reading(tiny_session: Any, monkeypatch: Any):
    from drowse.generation.results import GenerationResult

    register_vectors(tiny_session, "truth")
    tiny_session.add_probe("truth")
    cancelled = GenerationResult("", [], 0, 0, 0, finish_reason="cancelled")
    monkeypatch.setattr(tiny_session, "fork_from_token", lambda *args, **kwargs: cancelled)
    runs = generate_with_reflex(
        tiny_session,
        "Hello",
        sampling=SamplingConfig(max_tokens=6, seed=42),
        reflexes=[ReflexSpec("branch_on_doubt", probe="truth", threshold=1e6, k=2)],
    )
    assert runs[1:] == [cancelled]
    assert runs.metrics["branch_scores"] == []
