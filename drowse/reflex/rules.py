"""Opt-in per-call decode controls. Positions are zero-based raw decode steps."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

from .divergence import gap
from .errors import ReflexError

if TYPE_CHECKING:
    from drowse.generation.results import RunSet
    from drowse.session.session import DrowseSession


@dataclass(frozen=True)
class ReflexSpec:
    kind: Literal["anti_collapse", "branch_on_doubt", "verify_pause"]
    probe: str | None = None
    threshold: float = 0
    divergence_threshold: float | None = None
    mu: float = 0
    sigma: float = 1
    k: int = 2
    window: int = 32
    repetition_threshold: float = 0.5
    entropy_floor: float = 0.0
    patience: int = 3
    action: Literal["stop", "pulse"] = "stop"
    pulse_temperature: float = 1.5

    def __post_init__(self) -> None:
        if self.kind not in ("anti_collapse", "branch_on_doubt", "verify_pause"):
            raise ReflexError("Unknown reflex")
        if self.kind != "anti_collapse" and not (self.probe and self.probe.strip()):
            raise ReflexError("A doubt reflex needs an attached geometry probe")
        if self.action not in ("pulse", "stop") or (self.kind != "anti_collapse" and self.action != "stop"):
            raise ReflexError("Only anti_collapse can pulse")
        if any(type(v) is not int for v in (self.k, self.window, self.patience)) or not (
            1 <= self.k <= 64 and self.window >= 4 and self.patience >= 1
        ):
            raise ReflexError("Expected 1–64 branches, a window of at least four tokens and positive patience")
        if (
            not all(
                map(
                    math.isfinite,
                    (
                        self.threshold,
                        self.mu,
                        self.sigma,
                        self.repetition_threshold,
                        self.entropy_floor,
                        self.pulse_temperature,
                    ),
                )
            )
            or not (
                self.sigma > 0
                and 0 <= self.repetition_threshold <= 1
                and self.entropy_floor >= 0
                and self.pulse_temperature > 0
            )
            or (self.divergence_threshold is not None and not math.isfinite(self.divergence_threshold))
        ):
            raise ReflexError("Invalid reflex thresholds or calibration")


class ReflexRun:
    def __init__(self, specs: Sequence[ReflexSpec]):
        self.specs = tuple(specs)
        self.streaks = [0] * len(specs)
        self.events: list[dict[str, Any]] = []

    def observe(
        self,
        tokens: list[int],
        entropy: float,
        probability: float,
        scores: dict[str, float],
    ) -> float | None:
        """Return the next temperature, zero to stop or None for baseline."""
        pulse_event = None
        for index, rule in enumerate(self.specs):
            event: dict[str, Any] = dict(
                kind=rule.kind, position=len(tokens) - 1, token_id=tokens[-1], entropy=entropy, p_token=probability
            )
            if rule.kind == "anti_collapse":
                tail = tokens[-rule.window :]
                grams = list(zip(tail, tail[1:], tail[2:]))
                repeat = 1 - len(set(grams)) / len(grams) if grams else 0
                hit = repeat > rule.repetition_threshold or entropy < rule.entropy_floor
                self.streaks[index] = self.streaks[index] + 1 if hit else 0
                if self.streaks[index] < rule.patience:
                    continue
                self.streaks[index] = 0
                event.update(action=rule.action, repetition_rate=repeat)
                if rule.action == "pulse":
                    event.update(temperature=rule.pulse_temperature)
                    pulse_event = event
                    continue
            else:
                assert rule.probe
                if rule.probe not in scores:
                    raise ReflexError(f"Missing reading for {rule.probe!r}")
                z = scores[rule.probe]
                d = gap(probability, z, rule.mu, rule.sigma)
                if not (z < rule.threshold if rule.divergence_threshold is None else d > rule.divergence_threshold):
                    continue
                event.update(
                    probe=rule.probe,
                    probe_value=z,
                    epistemic_divergence=d,
                    action="branch" if rule.kind == "branch_on_doubt" else "reflex_pause",
                )
                if rule.kind == "branch_on_doubt":
                    event.update(k=rule.k)
            self.events.append(event)
            return 0
        if pulse_event:
            self.events.append(pulse_event)
            return pulse_event["temperature"]
        return None


@torch.inference_mode()
def _branch_tokens(session: DrowseSession, node_id: str, event: dict[str, Any]) -> list[int]:
    node = session.tree.get(node_id)
    position, k = event["position"], event["k"]
    # Thinking and buffered bytes can put the raw step in a different row,
    # or leave no emitted row at all. EOS ends a fork before it stamps a token.
    excluded = session.chat_traits.eos_ids | {event["token_id"]}
    rows = (r for channel in (node.tokens, node.thinking_tokens) for r in reversed(channel or []))
    row = next((r for r in rows if r.get("raw_index") == position), {})
    ranked = sorted(row.get("top_alts") or [], key=lambda a: a["logprob"], reverse=True)
    chosen = dict.fromkeys(a["id"] for a in ranked if a["id"] not in excluded)
    if len(chosen) >= k:
        return list(chosen)[:k]

    replay = session.token_replayer
    _, logits = replay.forward(
        node_id, position, label="branch_on_doubt", run=lambda f: replay.next_logits(f, session.model)
    )
    top = logits.topk(min(logits.numel(), k + len(excluded))).indices.tolist()
    chosen.update(dict.fromkeys(token for token in top if token not in excluded))
    if len(chosen) < k:
        raise ReflexError("Vocabulary too small for the requested number of distinct alternatives")
    return list(chosen)[:k]


def generate_with_reflex(
    session: DrowseSession,
    prompt: Any,
    *,
    reflexes: Sequence[ReflexSpec],
    **kwargs: Any,
) -> RunSet:
    """Return the stopped prefix followed by its scored Loom siblings."""
    from drowse.generation.results import RunSet

    if kwargs.get("stateless") or kwargs.get("raw") or kwargs.get("n", 1) != 1:
        raise ReflexError("Reflex branching requires one stateful chat generation")
    with session.reflex_scope():
        if any(rule.kind == "branch_on_doubt" for rule in reflexes):
            sampling = kwargs.get("sampling")
            if sampling is not None and not sampling.return_probe_readings:
                raise ReflexError("Branch scoring requires return_probe_readings")
        initial = session.generate(prompt, reflexes=reflexes, **kwargs)
        node_id = initial.node_id
        events = initial.first.reflex_events
        if node_id is None or not events or events[-1]["kind"] != "branch_on_doubt":
            return initial
        event = events[-1]
        branches = []
        ids = []
        scores = []
        recipe = session.tree.get(node_id).recipe
        base = recipe.sampling.seed if recipe and recipe.sampling and recipe.sampling.seed is not None else 0
        alternatives = _branch_tokens(session, node_id, event)
        for i, token in enumerate(alternatives):
            result = session.fork_from_token(node_id, event["position"], token, seed=(base + 1 + i) % (2**31))
            branches.append(result)
            ids.append(session.tree.active_node_id)
            if result.finish_reason == "cancelled":
                break
            reading = result.probe_readings.get(event["probe"])
            if not reading or not reading.coords:
                raise ReflexError("Branch returned no probe reading")
            scores.append(reading.coords[0])
        return RunSet(
            [initial.first, *branches], node_ids=[node_id, *ids], kind="reflex",
            metrics={"branch_scores": scores, "branch_token_ids": alternatives[:len(branches)]},
        )
