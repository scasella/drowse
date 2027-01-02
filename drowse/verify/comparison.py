"""Paired completions with exact same-prefix, full-vocabulary counterfactuals.

Each run writes its own answer. On *each* answer, teacher-force the same raw
answer IDs through every condition. Switching the answer being inspected
changes the path; switching the condition only changes the intervention.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from typing_extensions import Self

from drowse import __version__
from drowse.backends.protocol import ModelBackend
from drowse.generation.decode import GenerationState
from drowse.generation.render import PromptRenderer
from drowse.generation.results import FinishReasonValue, GenerationResult, RunSet
from drowse.generation.sampling import SamplingConfig
from drowse.generation.scoring import shared_prefix_len
from drowse.memory.lineage import CacheLineageKey
from drowse.model.chat import ChatTraits
from drowse.steering.composer import SteeringScope
from drowse.steering.terms import Steering, entry_trigger
from drowse.verify.depth import Trace, depth_bands
from drowse.verify.envelope import EnvelopeThresholds, Zone, repeated_tokens
from drowse.verify.errors import VerifyError

Condition = Literal["base", "steered", "prompted"]
Progress = Callable[[str], None]


class StudyHost(Protocol):
    @property
    def model_id(self) -> str: ...
    @property
    def backend(self) -> ModelBackend: ...
    @property
    def is_base_model(self) -> bool: ...
    @property
    def model(self) -> torch.nn.Module: ...
    @property
    def layers(self) -> Any: ...
    def cache_lineage(self) -> CacheLineageKey: ...
    def verification_scope(self) -> AbstractContextManager[None]: ...
    def steering(self, value: str | Steering) -> SteeringScope: ...


class ResponseReplay(Protocol):
    @property
    def write_layers(self) -> tuple[int, ...]: ...
    def response_logits(
        self, model: torch.nn.Module, prompt: torch.Tensor, tokens: Sequence[int],
        *, omit_layers: Sequence[int] = (),
    ) -> torch.Tensor: ...


class ComparisonHost(StudyHost, Protocol):
    @property
    def token_replayer(self) -> ResponseReplay: ...
    def unresolved_steering_gates(self) -> list[str]: ...
    @property
    def chat_traits(self) -> ChatTraits: ...
    @property
    def renderer(self) -> PromptRenderer: ...
    @property
    def generation_state(self) -> GenerationState: ...
    def generate(
        self, input: Any, *, steering: str | Steering, sampling: SamplingConfig,
        stateless: bool, raw: bool, thinking: bool, system_prompt: str | None,
    ) -> RunSet: ...


class StudyModel(BaseModel):
    """Base-model identity, without paths to local state or live credentials."""

    model_id: str
    n_layers: int
    backend: str
    kv_policy_digest: str
    fingerprint: str
    dtype: str
    quantization: str
    grammar_digest: str
    drowse_version: str

    @classmethod
    def read(cls, host: StudyHost) -> Self:
        key = host.cache_lineage()
        # A shareable report needs the checkpoint identity, not the owner's
        # home directory. Keep Hub identifiers (including the namespace).
        local = Path(host.model_id)
        name = (local.name or "local") if local.is_absolute() or local.is_dir() else host.model_id
        return cls(model_id=name, n_layers=len(host.layers), fingerprint=key.loaded_model_fingerprint,
                   backend=host.backend.backend_name, kv_policy_digest=key.kv_policy_digest,
                   dtype=key.dtype, quantization=key.quantization,
                   grammar_digest=key.grammar_digest, drowse_version=__version__)


class CompareSpec(BaseModel):
    """A standalone prompt, a recipe and/or an instruction, and matched sampling."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    prompt: str = Field(min_length=1, max_length=8192)
    steering: str | None = Field(default=None, max_length=4096)
    instruction: str | None = Field(default=None, max_length=2048)
    max_tokens: int = Field(default=96, ge=1, le=128)
    temperature: FiniteFloat = Field(default=0.0, ge=0, le=2)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    raw: bool = False
    trace: Trace = "off"

    @model_validator(mode="after")
    def check(self) -> Self:
        if not self.prompt.strip():
            raise ValueError("Give the model a nonblank prompt.")
        if any(x is not None and not x.strip() for x in (self.steering, self.instruction)):
            raise ValueError("Omit empty recipes and instructions.")
        if not self.steering and not self.instruction:
            raise ValueError("Choose a steering recipe or add a written instruction.")
        if self.trace != "off" and not self.steering:
            raise ValueError("Tracing layers requires a steering recipe.")
        return self


class TokenOdds(BaseModel):
    """One vocabulary entry. All parallel lists use the report's condition order."""

    token_id: int
    text: str
    logprobs: list[FiniteFloat]


class TokenComparison(BaseModel):
    observed: TokenOdds
    ranks: list[int]
    top_ids: list[int]
    kl: list[FiniteFloat]
    alternatives: list[TokenOdds]


class ComparedReply(BaseModel):
    condition: Condition
    text: str
    finish_reason: FinishReasonValue
    prompt_tokens: int
    shared_prefix: int
    mean_kl: FiniteFloat
    mean_entropy: FiniteFloat
    repetition_rate: FiniteFloat
    zone: Zone
    tokens: list[TokenComparison]


class LayerEffect(BaseModel):
    """The steered answer rescored without the listed writes, in raw token order."""

    layers: list[int]
    without_logprobs: list[FiniteFloat]
    without_top_ids: list[int]
    without_top_text: list[str]
    without_top_logprobs: list[FiniteFloat]


class ComparisonReport(BaseModel):
    format_version: Literal[1] = 1
    model: StudyModel
    spec: CompareSpec
    conditions: list[Condition]
    replies: list[ComparedReply]
    effects: list[LayerEffect]

    @model_validator(mode="after")
    def check_layout(self) -> Self:
        """A saved answer is a path of predictions, one column per condition."""
        expected = ["base"]
        if self.spec.steering:
            expected.append("steered")
        if self.spec.instruction:
            expected.append("prompted")
        if self.conditions != expected or [reply.condition for reply in self.replies] != expected:
            raise ValueError("Reply order must match the experiment conditions.")
        for reply in self.replies:
            if not 1 <= len(reply.tokens) <= self.spec.max_tokens:
                raise ValueError("Missing or oversized reply token sequence.")
            for row in reply.tokens:
                entries = [row.observed, *row.alternatives]
                columns = (row.ranks, row.top_ids, row.kl, *(entry.logprobs for entry in entries))
                if any(len(column) != len(expected) for column in columns):
                    raise ValueError("Every token needs one prediction per condition.")
                ids = {entry.token_id for entry in entries}
                if len(ids) != len(entries) or not ids.issuperset(row.top_ids):
                    raise ValueError("Token alternatives must be distinct and include the top predictions.")
        if bool(self.effects) != (self.spec.trace != "off"):
            raise ValueError("Layer effects must match the requested trace.")
        traced: set[int] = set()
        for effect in self.effects:
            if (not effect.layers or any(layer < 0 or layer >= self.model.n_layers for layer in effect.layers)
                    or traced.intersection(effect.layers) or len(effect.layers) != len(set(effect.layers))):
                raise ValueError("The trace needs distinct, in-range layers.")
            traced.update(effect.layers)
            series = (effect.without_logprobs, effect.without_top_ids, effect.without_top_text,
                      effect.without_top_logprobs)
            if any(len(values) != len(self.replies[1].tokens) for values in series):
                raise ValueError("Each layer effect needs one prediction per steered token.")
        return self


@dataclass(frozen=True)
class _Arm:
    name: Condition
    prompt: str
    steering: str | None


def instructed(prompt: str, instruction: str) -> str:
    """The instruction is part of the user text, including on system-less templates."""
    return f"{instruction}\n\n{prompt}"


def check_cancelled(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise VerifyError("Experiment stopped.")


def check_context(host: StudyHost, tokens: int) -> None:
    """Decline an overlong experiment before allocating its attention buffers."""
    if tokens <= 0:
        raise VerifyError("The prompt produced no tokens.")
    limit = getattr(getattr(host.model, "config", None), "max_position_embeddings", None)
    if isinstance(limit, int) and 0 < limit < tokens:
        raise VerifyError(f"This run needs {tokens:,} tokens. Shorten it to fit the model's {limit:,}-token context.")


def _arms(host: ComparisonHost, spec: CompareSpec) -> list[_Arm]:
    if host.is_base_model and not spec.raw:
        raise VerifyError("This model needs a raw prompt. Set raw to true.")
    arms = [_Arm("base", spec.prompt, None)]
    if spec.steering:
        # Resolve before spending a decode on the baseline. Role variants
        # change the rendered input and would confound the comparison.
        scope = host.steering(spec.steering)
        if scope.role is not None and not spec.raw:
            raise VerifyError("Choose a recipe without a role override to keep the chat header fixed.")
        if not scope.entries:
            raise VerifyError("Choose a nonempty steering recipe.")
        if any(entry_trigger(entry).gate for entry in scope.entries.values()):
            with scope:
                missing = host.unresolved_steering_gates()
            if missing:
                raise VerifyError("Attach the probes needed for these gates first: " + ", ".join(missing))
        arms.append(_Arm("steered", spec.prompt, spec.steering))
    if spec.instruction:
        arms.append(_Arm("prompted", instructed(spec.prompt, spec.instruction), None))
    return arms


def _checked(logits: torch.Tensor, length: int) -> torch.Tensor:
    if logits.shape[0] != length or not torch.isfinite(logits).all():
        raise VerifyError("Incomplete or nonfinite model predictions. Try a smaller strength.")
    return logits


@torch.inference_mode()
def _trace(
    host: ComparisonHost, trace: Trace, prompt: torch.Tensor, reply: ComparedReply,
    on_progress: Progress | None, cancel: threading.Event | None,
) -> list[LayerEffect]:
    """Ablate installed writes only. Keep other gains, the prompt and the steered answer IDs fixed."""
    replay = host.token_replayer
    layers = replay.write_layers
    if not layers:
        raise VerifyError("The recipe has no active layers to trace.")
    groups = [[layer] for layer in layers] if trace == "layers" else list(depth_bands(layers, len(host.layers)).values())
    effects = []
    tokens = [row.observed.token_id for row in reply.tokens]
    targets = torch.tensor(tokens, dtype=torch.long, device="cpu")
    for i, group in enumerate(groups):
        if on_progress:
            on_progress(f"Tracing the steered reply · {i + 1}/{len(groups)}")
        check_cancelled(cancel)
        logits = _checked(replay.response_logits(host.model, prompt, tokens, omit_layers=group), len(tokens))
        lp: list[float] = []
        best_ids: list[int] = []
        best_lp: list[float] = []
        for start in range(0, len(tokens), 8):
            scores = logits[start:start + 8].log_softmax(-1)
            if not torch.isfinite(scores).all():
                raise VerifyError("Nonfinite layer comparison. Try a smaller strength.")
            lp.extend(scores.gather(1, targets[start:start + 8, None]).flatten().tolist())
            values, ids = scores.max(-1)
            best_ids.extend(ids.tolist())
            best_lp.extend(values.tolist())
        effects.append(LayerEffect(
            layers=group, without_logprobs=lp, without_top_ids=best_ids, without_top_logprobs=best_lp,
            without_top_text=[host.chat_traits.token_text(tid) for tid in best_ids],
        ))
        del logits
    return effects


@torch.inference_mode()
def _compare_tokens(
    logits: list[torch.Tensor], tokens: list[int], text: Callable[[int], str],
) -> tuple[list[TokenComparison], list[float]]:
    """Measure on the full distribution. Limit only what travels over the wire.

    For a given position expose each condition's best guesses and largest
    changes in probability mass, including alternatives absent from the
    original sampler's top-k. Keep temporary [condition, token, vocab]
    tensors small even for large vocabularies.
    """
    rows: list[TokenComparison] = []
    entropies = torch.zeros(len(logits), dtype=torch.float64)
    for start in range(0, len(tokens), 8):
        chunk = tokens[start:start + 8]
        lp = torch.stack([arm[start:start + 8] for arm in logits]).log_softmax(-1)
        if not torch.isfinite(lp).all():
            raise VerifyError("The model returned invalid probabilities. Try a smaller strength.")
        p = lp.exp()
        entropies -= (p * lp).sum((1, 2), dtype=torch.float64)
        kl = (p * (lp - lp[:1])).sum(-1).clamp_min(0)
        top = lp.argmax(-1)
        width = min(3, p.shape[-1])
        likely = p.topk(width, dim=-1).indices
        movers = (p[1:] - p[:1]).abs().topk(width, dim=-1).indices
        for j, token in enumerate(chunk):
            scores = lp[:, j]
            best = top[:, j].tolist()
            choices = set(best + likely[:, j].flatten().tolist() + movers[:, j].flatten().tolist())
            choices.discard(token)

            def odds(tid: int) -> TokenOdds:
                return TokenOdds(token_id=tid, text=text(tid), logprobs=scores[:, tid].tolist())

            # Stable tie break for display. The observed rank counts strictly better logits.
            ranked = sorted(choices, key=lambda tid: (-float(scores[:, tid].max()), tid))
            rows.append(TokenComparison(
                observed=odds(token), ranks=((scores > scores[:, token, None]).sum(-1) + 1).tolist(),
                top_ids=best, kl=kl[:, j].tolist(), alternatives=[odds(tid) for tid in ranked],
            ))
    return rows, (entropies / len(tokens)).tolist()


def compare_replies(
    host: ComparisonHost,
    spec: CompareSpec,
    *,
    on_progress: Progress | None = None,
    cancel: threading.Event | None = None,
) -> ComparisonReport:
    """Run base, steering and/or prompting, then cross-score every generated path.

    Temperature and seed affect sampling only. The returned odds, ranks,
    entropies and KL divergences are raw model predictions before sampling.
    No history, custom system prompt, cast, adapters or register is used.
    """
    sampling = SamplingConfig(
        max_tokens=spec.max_tokens, seed=spec.seed, temperature=spec.temperature,
        top_p=1.0, top_k=0, return_probe_readings=False,
    )
    # The shared sampler seeds torch before each decode. Keep even the next
    # unseeded conversation independent of the experiment and its stop point.
    with host.verification_scope(), torch.random.fork_rng():
        check_cancelled(cancel)
        arms = _arms(host, spec)
        prompts = {
            text: host.renderer.prepare_input(
                text, raw=spec.raw, stateless=True, thinking=False, system_prompt=None,
            ) for text in dict.fromkeys(arm.prompt for arm in arms)
        }
        for prompt in prompts.values():
            check_context(host, prompt.shape[1])
            check_context(host, prompt.shape[1] + spec.max_tokens - 1)
        results: list[GenerationResult] = []
        state = host.generation_state
        with state.cancellation_scope(cancel) if cancel is not None else nullcontext():
            for i, arm in enumerate(arms):
                check_cancelled(cancel)
                if on_progress:
                    on_progress(f"Writing {arm.name} reply · {i + 1}/{len(arms)}")
                result = host.generate(
                    arm.prompt, stateless=True, raw=spec.raw, steering=arm.steering or Steering({}),
                    sampling=sampling, thinking=False, system_prompt=None,
                ).first
                if result.finish_reason == "cancelled":
                    raise VerifyError("Experiment stopped.")
                if not result.tokens:
                    remedy = "Reduce the strength or try a different prompt." if arm.steering else "Try a different prompt."
                    raise VerifyError(f"The {arm.name} run stopped before writing a token. {remedy}")
                if prompts[arm.prompt].shape[1] != result.prompt_tokens:
                    raise VerifyError("Generation and replay prompt lengths disagree.")
                results.append(result)

        replies: list[ComparedReply] = []
        thresholds = EnvelopeThresholds()
        paths: dict[tuple[int, ...], tuple[list[TokenComparison], list[float]]] = {}
        for i, (arm, result) in enumerate(zip(arms, results, strict=True)):
            check_cancelled(cancel)
            tokens = result.tokens
            path = tuple(tokens)
            if path not in paths:
                if on_progress:
                    on_progress(f"Replaying the {arm.name} answer under every condition · {i + 1}/{len(arms)}")
                predictions = []
                for candidate in arms:
                    check_cancelled(cancel)
                    with host.steering(candidate.steering) if candidate.steering else nullcontext():
                        logits = host.token_replayer.response_logits(host.model, prompts[candidate.prompt], tokens)
                        predictions.append(_checked(logits, len(tokens)))
                        del logits
                paths[path] = _compare_tokens(predictions, tokens, host.chat_traits.token_text)
                del predictions
            rows, entropies = paths[path]
            mean_kl = sum(row.kl[i] for row in rows) / len(rows)
            repeat = repeated_tokens(tokens) / len(tokens)
            baseline = replies[0].mean_entropy if replies else entropies[0]
            replies.append(ComparedReply(
                condition=arm.name, text=result.text, finish_reason=result.finish_reason,
                prompt_tokens=result.prompt_tokens, shared_prefix=shared_prefix_len(results[0].tokens, tokens),
                mean_kl=mean_kl, mean_entropy=entropies[i], repetition_rate=repeat,
                zone=thresholds.zone(mean_kl, repeat, entropies[i], baseline_entropy=baseline),
                tokens=rows,
            ))
        effects = []
        if spec.trace != "off" and spec.steering:
            with host.steering(spec.steering):
                effects = _trace(host, spec.trace, prompts[spec.prompt], replies[1], on_progress, cancel)
        check_cancelled(cancel)
        return ComparisonReport(model=StudyModel.read(host), spec=spec, effects=effects,
                                conditions=[arm.name for arm in arms], replies=replies)
