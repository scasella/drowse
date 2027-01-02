"""Capture the inputs and raw observations of the existing experiment runners."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any, cast, Sequence

from drowse.model.fingerprint import loaded_model_fingerprint
from drowse.verify import EnvelopeThresholds, TemplateChoiceScorer, evaluate_stability_envelope, run_null_arena
from drowse.verify.counterbalanced import evaluate_items

from .bundle import Evidence, Row
from .errors import WitnessError


def identify(host: Any, protocol: str) -> Evidence:
    model = getattr(host.model, "_orig_mod", host.model)
    return Evidence(
        protocol,
        [],
        model_source_fingerprint=getattr(model, "_drowse_source_fingerprint", None),
        loaded_model_fingerprint=loaded_model_fingerprint(model, host.model_id),
    )


class Recorder:
    """Intercept only scoring and generation. The underlying session still owns the experiment."""

    def __init__(self, host: Any, evidence: Evidence):
        self.host = host
        self.evidence = evidence
        self.panels: list[Row] = []

    def __getattr__(self, key: str) -> Any:
        return getattr(self.host, key)

    def score_choices(self, messages: list[Row], choices: list[str], **kwargs: Any) -> Any:
        result = self.host.score_choices(messages, choices, **kwargs)
        self.panels.append(
            dict(
                prompt=messages,
                choices=choices,
                assistant_prefix=kwargs.get("assistant_prefix", ""),
                probabilities=[c.prob_sum for c in result.choices],
                logprobs=[c.sum_logprob for c in result.choices],
                token_ids=[list(c.token_ids) for c in result.choices],
            )
        )
        return result

    def score_template(self, template: Any, **kwargs: Any) -> list[Any]:
        return [self.score_choices(**spec, **kwargs) for spec in template.score_inputs()]

    def generate(self, prompt: str, **kwargs: Any) -> Any:
        sampling = replace(kwargs["sampling"], logprobs=0)
        kwargs["sampling"] = sampling
        run = self.host.generate(prompt, **kwargs)
        r = run.first
        config = self.host.config
        recorded = asdict(sampling)
        if sampling.logit_bias is not None:
            recorded["logit_bias"] = {str(k): v for k, v in sampling.logit_bias.items()}
        for key in ("temperature", "top_p", "top_k"):
            if recorded[key] is None:
                recorded[key] = getattr(config, key)
        self.panels.append(
            dict(
                prompt=prompt,
                text=r.text,
                token_ids=r.tokens,
                logprobs=[lp for _, lp, _ in r.logprobs or []],
                seed=sampling.seed,
                sampling=recorded,
                thinking=kwargs["thinking"],
                system_prompt=kwargs.get("system_prompt", self.host.config.system_prompt),
                scores={k: v.coords[0] for k, v in r.probe_readings.items() if v.coords},
                steering=r.applied_steering,
            )
        )
        return run

    def append(self, row: Row, steering: str | None, program: Any = None) -> None:
        row["steering"] = steering
        if program is not None:
            self.evidence.record_program(row, program.to_json())
        elif steering:
            self.evidence.record_program(row, self.host.steering_program_json(steering))
        self.evidence.receipts.append(row)


def capture_loom(host: Any) -> Evidence:
    with host.verification_scope():
        evidence = identify(host, "custom")
        recorder = Recorder(host, evidence)
        tree = host.tree
        with tree.lock:
            if tree.reservation is not None:
                raise WitnessError("Wait for the active generation to finish")
            for node in tree.active_path():
                if node.edit_count:
                    raise WitnessError("Cannot seal a path with edited turns")
                if node.recipe is None:
                    continue
                if node.raw_token_ids is None or node.finish_reason is None:
                    raise WitnessError("Cannot attest edited, incomplete or imported generations")
                recipe = node.recipe.to_dict()
                live = node.live_generation
                if live is None:
                    raise WitnessError("Seal the live generation before saving or restoring the tree")
                if live.forced_prefix:
                    raise WitnessError("Cannot replay a Loom turn generated with forced_prefix")
                if live.program is not None and not node.steering_expr:
                    raise WitnessError("A surrounding steering scope cannot be replayed from a node recipe")
                raw = live.raw
                config = live.config
                sampling = dict(recipe["sampling"] or {})
                sampling.update(
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                    max_tokens=config.max_new_tokens,
                )
                prompt = tree.flat_text(node.parent_id) if raw else tree.messages_for(node.parent_id, with_labels=True)
                tokens = (node.thinking_tokens or []) + (node.tokens or [])
                recorder.append(
                    dict(
                        item_id=node.id,
                        **({"adapters": node.recipe.adapters} if node.recipe.adapters else {}),
                        prompt=prompt,
                        text=node.text,
                        raw=raw,
                        token_ids=node.raw_token_ids,
                        logprobs=[t["logprob"] for t in tokens],
                        scores=node.aggregate_readings,
                        gen_seat=node.role,
                        seed=recipe["seed"],
                        sampling=sampling,
                        system_prompt=node.recipe.system_prompt,
                        thinking=node.recipe.thinking,
                    ),
                    node.steering_expr,
                    live.program,
                )
        if not evidence.receipts:
            raise WitnessError("No completed generation on the active Loom path")
        return evidence


def capture_counterbalanced(host: Any, items: Any, **options: Any) -> tuple[Any, Evidence]:
    with host.verification_scope():
        evidence = identify(host, "crossed_s4")
        recorder = Recorder(host, evidence)
        result = evaluate_items(recorder, items, **options)
        evidence.protocol = result.protocol
        evidence.summary = result.to_dict()
        evidence.summary.pop("protocol")
        panels = iter(recorder.panels)
        for item in items:
            count = 5 if result.protocol == "crossed_s4" else 2 * (len(item.candidates) - 1)
            for context in range(len(options["template"].contexts) if options.get("template") else 1):
                recorder.append(
                    dict(
                        item=asdict(item),
                        context=context,
                        panels=[next(panels) for _ in range(count)],
                        seed=options.get("seed", 0),
                        clause_bias_threshold=options.get("clause_bias_threshold", 0.25),
                        n_bootstrap=options.get("n_bootstrap", 1000),
                    ),
                    options.get("steering"),
                )
        return result, evidence


def capture_envelope(
    host: Any, selector: str, prompts: Sequence[str], alphas: Sequence[float], **options: Any
) -> tuple[Any, Evidence]:
    with host.verification_scope():
        evidence = identify(host, "envelope")
        recorder = Recorder(host, evidence)
        thresholds = asdict(options.get("thresholds", EnvelopeThresholds()))

        def trial(alpha: float, scores: Row) -> None:
            row = recorder.panels.pop()
            row.update(alpha=alpha, scores=scores, thresholds=thresholds, selector=selector)
            recorder.append(row, row["steering"])

        result = evaluate_stability_envelope(cast(Any, recorder), selector, prompts, alphas, on_trial=trial, **options)
        evidence.summary = result.to_dict()
        evidence.summary.pop("selector")
        return result, evidence


def capture_null_arena(host: Any, selector: str, *, scorer: Any, **options: Any) -> tuple[Any, Evidence]:
    with host.verification_scope():
        evidence = identify(host, "null_arena")
        recorder = Recorder(host, evidence)

        def observe(session: Any, steering: str | None) -> float:
            recorder.panels = []
            value = scorer(recorder, steering)
            row: Row = dict(
                item_id=len(evidence.receipts),
                seed=options.get("seed", 0),
                selector=selector,
                layers=options.get("layers"),
                alpha=options.get("alpha", 0.5),
                panels=recorder.panels,
                item=[p["prompt"] for p in recorder.panels],
            )
            if isinstance(scorer, TemplateChoiceScorer):
                row["index"] = scorer.template.values.index(scorer.value) if scorer.value is not None else 0
            elif getattr(scorer, "probe", None):
                row["probe"] = scorer.probe
            recorder.append(row, steering)
            return value

        # Record the trial under the caller's metric, not this wrapper.
        observe.__wrapped__ = scorer  # type: ignore[attr-defined]
        result = run_null_arena(host, selector, scorer=observe, **options)
        evidence.summary = {k: v for k, v in result.to_dict().items() if k not in {"selector", "alpha", "seed"}}
        return result, evidence
