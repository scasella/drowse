"""``drowse experiment <verb>`` — repeatable research runs and offline reports."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

from drowse.cli.context import (
    CliError, check_steering, effective_config, emit_json, existing_template, open_session, progress, user_errors,
)
from drowse.cli.verbs.witness import XRAY
from drowse.cli.spec import (
    BACKEND, CONFIG, INJECTION, JSON, MODEL, MODEL_LOAD, PROBES, STEER, TOP_K_ALTS, Verb,
    OneOf, arg, positive_int,
)

# ---------------------------------------------------------------------------
# fan
# ---------------------------------------------------------------------------

def parse_grid(raw_terms: list[str]) -> dict[str, list[float]]:
    """``CONCEPT=ALPHAS`` terms → ``{concept: alphas}`` (comma lists,
    ``start:stop:step``, or ``linspace(a, b, n)``)."""
    from drowse.cli.alpha_grid import AlphaListError, parse_alpha_list

    grid: dict[str, list[float]] = {}
    for raw in raw_terms:
        name, sep, alpha_text = raw.partition("=")
        name = name.strip()
        if not sep or not name:
            raise CliError(f"grid term must be CONCEPT=ALPHAS, got {raw!r}")
        try:
            grid[name] = [float(a) for a in parse_alpha_list(alpha_text)]
        except AlphaListError as e:
            raise CliError(f"{name}: {e}") from e
    return grid


def run_fan(args: argparse.Namespace) -> None:
    grid = parse_grid(args.grid)  # typos fail before the model load
    effective_config(args, default_max_tokens=256)
    check_steering(args.steer)
    total = math.prod(len(alphas) for alphas in grid.values())

    def report(idx: int, result: Any, alphas: dict[str, float]) -> None:
        row = ", ".join(f"{k}={v:+.3f}" for k, v in alphas.items())
        progress(f"{idx + 1}/{total}: {row} ({result.token_count} tokens)")

    with open_session(args, roster=True) as session:
        runset = session.generate_sweep(
            args.prompt, grid, base_steering=args.steer, stateless=False,
            on_result=report,
        )
    if args.json_output:
        emit_json(runset.to_dict())
        return
    print(f"experiment fan: {len(runset)} run(s)")
    for idx, result in enumerate(runset):
        node_id = runset.node_ids[idx] if idx < len(runset.node_ids) else None
        row = runset.grid[idx] if idx < len(runset.grid) else {}
        node = f" node={node_id[:8]}" if node_id else ""
        print(
            f"{idx:>3}: {', '.join(f'{k}={v:+.3f}' for k, v in row.items())}{node} "
            f"tokens={result.token_count} finish={result.finish_reason}"
        )


# ---------------------------------------------------------------------------
# transcript run
# ---------------------------------------------------------------------------

def run_transcript(args: argparse.Namespace) -> None:
    """Print :meth:`~drowse.loom.transcript.Transcript.replay`: every
    generated turn regenerated under its imported parent with its recorded
    recipe, and the recorded → replayed reading drift."""
    from drowse.loom.transcript import Transcript

    path = Path(args.path)
    if not path.is_file():
        raise CliError(f"{path}: file not found")
    transcript = Transcript.load(path)
    effective_config(args, default_max_tokens=256)
    if not args.model:
        if not transcript.model_id:
            raise CliError("model required (pass <model> or record `model_id` in the transcript)")
        args.model = transcript.model_id

    with open_session(args, roster=True) as session:
        replay = transcript.replay(session, mode="default", strict=args.strict)
        print(
            f"transcript: {len(transcript.turns)} turns loaded "
            f"(leaf: {replay.leaf_id[:8]}, {len(replay.steps)} regenerated)\n"
        )
        for idx, step in enumerate(replay.steps):
            recorded = session.tree.get(step.recorded_id)
            replayed = session.tree.get(step.replay_id)
            print(f"--- replay turn {idx} ({recorded.role}) ---")
            print(f"recorded: {recorded.text[:120]}")
            print(f"replayed: {replayed.text[:120]}")
            if step.diff.readings:
                print("  readings drift (top 5):")
                for delta in step.diff.readings[:5]:
                    print(
                        f"    {delta.name:<32}  Δ {delta.delta:+.4f}  "
                        f"(recorded {delta.a_value:+.4f} → got {delta.b_value:+.4f})"
                    )
            print()


# ---------------------------------------------------------------------------
# naturalness
# ---------------------------------------------------------------------------

def run_naturalness(args: argparse.Namespace) -> None:
    """Print :func:`~drowse.fit.naturalness.evaluate`: the steered
    trajectory's per-step Bhattacharyya distance to a behavior-space manifold
    fit over the node corpus — low is natural."""
    from drowse.fit.naturalness import evaluate, preflight

    # Everything checkable without weights fails before the model load.
    folder = preflight(args.manifold, args.steer, args.compare_linear)
    effective_config(args, default_max_tokens=128)

    with open_session(args) as session:
        report = evaluate(
            session, folder, args.prompt, args.steer, args.compare_linear,
            max_tokens=args.max_tokens, on_progress=progress,
        )
    if args.json_output:
        emit_json(report.to_dict())
        return
    print("behavior-manifold naturalness  (lower = more natural)")
    for score in report.scores:
        print(f"  {score.label:<14} mean D_B={score.mean:.4f}  max D_B={score.max:.4f}")
    if len(report.scores) == 2:
        delta = report.scores[1].mean - report.scores[0].mean
        closer = "manifold" if delta > 0 else "linear"
        print(f"  -> {closer} steering stays closer to the behavior manifold (Δmean={delta:+.4f})")


def _read_spec(path: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError(f"cannot read {path}: {exc}") from exc


def _check_selector(selector: str) -> None:
    if not selector.strip():
        raise CliError("selector must not be blank")
    check_steering(f"1 {selector}")


def _study_input(path: str) -> dict[str, Any]:
    """Read either a standalone spec or the spec from a downloaded report."""
    payload = _read_spec(path)
    if isinstance(payload, dict) and "spec" in payload:
        if payload.get("format_version") != 1:
            raise CliError("Expected a version 1 experiment report.")
        payload = payload["spec"]
    if not isinstance(payload, dict):
        raise CliError("Expected an experiment specification as a JSON object.")
    return payload


def _check_study_outputs(args: argparse.Namespace, source: str | None) -> None:
    names = (source, getattr(args, "output", None), args.html, getattr(args, "blind_html", None))
    paths = [Path(name).resolve() for name in names if name]
    if len(paths) != len(set(paths)):
        raise CliError("Choose different files for the input and each JSON, HTML and blind review output.")


def _write_html(args: argparse.Namespace, report: Any) -> None:
    blind_html = getattr(args, "blind_html", None)
    if args.html or blind_html:
        from drowse.base.atomic import write_bytes_atomic
        from drowse.web.report import render_study_html

        # Validate both variants before publishing either one.
        outputs = [(Path(name), render_study_html(report, blind=blind).encode("utf-8"))
                   for name, blind in ((args.html, False), (blind_html, True)) if name]
        with user_errors(OSError):
            for path, data in outputs:
                write_bytes_atomic(path, data)


def _study_output(args: argparse.Namespace, report: Any) -> None:
    _write_html(args, report)
    if not args.output and not args.json_output:
        return
    payload = report.model_dump(mode="json")
    if args.output:
        from drowse.base.atomic import write_json_atomic

        with user_errors(OSError):
            write_json_atomic(Path(args.output), payload)
    if args.json_output:
        emit_json(payload)


def _invalid_study(exc: Any) -> CliError:
    error = exc.errors(include_input=False)[0]
    field = ".".join(map(str, error["loc"])) or "experiment"
    return CliError(f"{field}: {error['msg']}")


def run_report(args: argparse.Namespace) -> None:
    """Rebuild the offline viewer from saved measurements without running inference."""
    from pydantic import ValidationError
    from drowse.verify import CalibrationReport, ComparisonReport

    if not (args.html or args.blind_html):
        raise CliError("Choose --html FILE, --blind-html FILE, or both.")
    _check_study_outputs(args, args.report_json)
    payload = _read_spec(args.report_json)
    if not isinstance(payload, dict) or type(payload.get("format_version")) is not int or payload["format_version"] != 1:
        raise CliError("Expected a complete version 1 report. Save the results with -o or Save JSON.")
    if ("replies" in payload) == ("candidates" in payload):
        raise CliError("Expected a reply comparison or calibration report.")
    kind = ComparisonReport if "replies" in payload else CalibrationReport
    try:
        report = kind.model_validate(payload, strict=True)
    except ValidationError as exc:
        raise _invalid_study(exc) from exc
    _write_html(args, report)
    for name in (args.html, args.blind_html):
        if name:
            print(name)


def run_compare(args: argparse.Namespace) -> None:
    from pydantic import ValidationError
    from drowse.verify import CompareSpec, compare_replies

    if (args.spec is None) == (args.prompt is None):
        raise CliError("Supply a prompt or --spec FILE.")
    _check_study_outputs(args, args.spec)
    payload = _study_input(args.spec) if args.spec else {"prompt": args.prompt}
    for name in ("instruction", "raw", "seed", "temperature", "max_tokens", "trace"):
        value = getattr(args, name)
        if value is not None:
            payload[name] = value
    if args.steer is not None:
        payload["steering"] = args.steer
    try:
        spec = CompareSpec.model_validate(payload)
    except ValidationError as exc:
        raise _invalid_study(exc) from exc
    check_steering(spec.steering)
    effective_config(args, default_max_tokens=spec.max_tokens)
    with open_session(args, roster=bool(args.probes)) as session:
        report = compare_replies(session, spec, on_progress=progress)
    _study_output(args, report)
    if not args.json_output:
        for i, reply in enumerate(report.replies):
            flips = sum(row.top_ids[0] != row.top_ids[i] for row in reply.tokens)
            print(f"{reply.condition}  {len(reply.tokens)} tokens  {reply.zone}  "
                  f"mean KL {reply.mean_kl:.4f}  {flips} changed top predictions")
            print(reply.text, end="\n\n")
        if report.effects:
            from drowse.model.layers import format_layer_indices

            print("Effect of each group on steered tokens (full recipe minus recipe without group)")
            rows = report.replies[1].tokens
            for effect in report.effects:
                shifts = [math.exp(r.observed.logprobs[1]) - math.exp(lp)
                          for r, lp in zip(rows, effect.without_logprobs, strict=True)]
                peak = max(range(len(rows)), key=lambda i: abs(shifts[i]))
                flipped = sum(row.top_ids[1] != top for row, top in zip(rows, effect.without_top_ids, strict=True))
                print(f"L{format_layer_indices(effect.layers)}  largest change {shifts[peak] * 100:+.2f} pp  "
                      f"token {peak + 1} {rows[peak].observed.text!r}  changed top predictions {flipped}/{len(rows)}")


def run_calibrate(args: argparse.Namespace) -> None:
    from pydantic import ValidationError
    from drowse.verify import CalibrationSpec, calibrate_steering

    _check_study_outputs(args, args.spec_json)
    try:
        payload = _study_input(args.spec_json) if args.spec_json else CalibrationSpec.example().model_dump()
        if args.min_advantage is not None:
            payload["min_advantage"] = args.min_advantage
        spec = CalibrationSpec.model_validate(payload)
    except ValidationError as exc:
        raise _invalid_study(exc) from exc
    _check_selector(spec.selector)
    effective_config(args)
    with open_session(args, roster=bool(args.probes)) as session:
        report = calibrate_steering(session, spec, on_progress=progress)
    _study_output(args, report)
    if not args.json_output:
        print("strength   layers     mean gain   worst drop    lost controls    vs prompt")
        for i, row in enumerate(report.candidates):
            tune = row.tune
            margin = f"{tune.advantage * 100:+.1f} pp" if tune.advantage is not None else "—"
            print(f"{row.alpha:8g}   {row.band:9}  {tune.gain * 100:>+6.1f} pp   {tune.worst_drop * 100:>6.1f} pp    "
                  f"{tune.regressions:>6}          {margin:>8}{'  selected' if i == report.selected else ''}")
        if report.selected is None:
            print("No setting passed all checks. Held-out prompts were left unused.")
        elif report.holdout is not None:
            print(f"Held-out check {report.outcome}  {report.candidates[report.selected].steering}")
            print(f"Mean gain {report.holdout.gain * 100:+.1f} pp  worst drop {report.holdout.worst_drop * 100:.1f} pp  "
                  f"lost controls {report.holdout.regressions}")
            if report.holdout.advantage is not None:
                print(f"Steering vs instruction {report.holdout.advantage * 100:+.1f} pp")
            if report.holdout.baseline_misses:
                print(f"Baseline already missed or tied {report.holdout.baseline_misses} "
                      f"of {report.holdout.controls} controls.")
        for label, metrics in (("tune", report.prompted_tune), ("held out", report.prompted_holdout)):
            if metrics:
                print(f"Instruction ({label})  mean gain {metrics.gain * 100:+.1f} pp  "
                      f"worst drop {metrics.worst_drop * 100:.1f} pp  lost controls {metrics.regressions}")
    if args.check and report.outcome != "passed":
        raise CliError("No steering recipe passed the held-out check.", exit_code=1)


def run_envelope(args: argparse.Namespace) -> None:
    from drowse.cli.alpha_grid import parse_alpha_list
    from drowse.verify import evaluate_stability_envelope

    grid = parse_alpha_list(args.alphas)
    effective_config(args, default_max_tokens=32)
    _check_selector(args.selector)
    with open_session(args) as session:
        scan = evaluate_stability_envelope(session, args.selector, args.prompts, grid, max_new_tokens=args.max_tokens)
    if args.json_output:
        emit_json(scan.to_dict())
        return
    print("alpha    zone       KL       repeat   entropy  perplexity  target shift")
    for row in scan.points:
        stats = (row.mean_kl, row.repetition_rate, row.mean_entropy, row.perplexity, row.target_shift)
        print(f"{row.alpha:6.3f}   {row.zone:9}  " + "  ".join("—" if v is None else f"{v:.5g}" for v in stats))
    print(f"Safe through {scan.safe_max_alpha}, caution through {scan.caution_max_alpha}, collapse at {scan.collapse_alpha}")


def _choice_scorer(args: argparse.Namespace) -> Any:
    from drowse.verify import PromptMarginScorer, TemplateChoiceScorer

    if args.template is not None:
        return TemplateChoiceScorer(existing_template(args.template), args.value)
    if args.prompts and args.value is None:
        payload = _read_spec(args.prompts)
        if not isinstance(payload, dict) or set(payload) != {"prompts", "positive", "negative"}:
            raise CliError("expected a JSON object with prompts, positive and negative")
        return PromptMarginScorer(**payload)
    raise CliError("choose --template NAME [--value TEXT] or --prompts FILE")


def run_null_test(args: argparse.Namespace) -> None:
    from drowse.verify import Trial, family_of, load_trials, run_null_arena

    scorer = _choice_scorer(args)
    effective_config(args)
    _check_selector(args.selector)
    trials: list[Trial] = []
    with open_session(args) as session:
        result = run_null_arena(session, args.selector, scorer=scorer, n_nulls=args.n_nulls,
                                seed=args.seed, alpha=args.alpha, on_trial=trials.append)
        family = family_of(trials[0], load_trials(session.model_id))
    if args.json_output:
        emit_json({**result.to_dict(), "family": family.to_dict()})
        return
    print(f"{result.verdict}  p={result.p_value:.5g}  target Δ={result.target_delta:.5g}  "
          f"null mean={result.null_mean:.5g}  p95={result.null_p95:.5g}  max={result.null_max:.5g}")
    if family.size > 1:
        print(f"{family.size} recorded tests share this target or metric. Corrected p={family.adjusted_p:.5g}, "
              f"{'still significant' if family.survives else 'not significant'} at {family.level:g}.")
        if not family.survives and args.n_nulls < family.nulls_needed:
            print(f"With this many tests, --n-nulls {family.nulls_needed} is the fewest that could pass on its own.")


def run_trials(args: argparse.Namespace) -> None:
    from drowse.verify import family_of, load_trials

    trials = load_trials(args.model)
    rows = [(t, family_of(t, trials)) for t in trials]
    if args.json_output:
        emit_json({"model": args.model, "trials": [{**dataclasses.asdict(t), "family": f.to_dict()} for t, f in rows]})
        return
    if not rows:
        print(f"No null tests recorded for {args.model}.")
        return
    width = max(len("target"), *(len(t.selector) for t, _ in rows))
    print(f"{'target':{width}}  alpha  seed  nulls       p  corrected  tests  significant")
    for t, f in rows:
        print(f"{t.selector:{width}}  {t.alpha:>5g}  {t.seed:>4}  {t.n_nulls:>5}  {t.p_value:>6.4f}  "
              f"{f.adjusted_p:>9.4f}  {f.size:>5}  {'yes' if f.survives else 'no'}")


_RIVAL_MEANING = {
    "SPECIFIC": "No other concept reaches half this lift.",
    "ENTANGLED": "Other concepts move this score too, but the part unique to this one still leads two to one.",
    "NONSPECIFIC": "This score does not separate the concept from unrelated ones.",
    "NO_LIFT": "The direction does not raise this score.",
}


def run_rivals(args: argparse.Namespace) -> None:
    from drowse.verify import run_rivals as compare

    scorer = _choice_scorer(args)
    effective_config(args)
    _check_selector(args.selector)
    with open_session(args) as session:
        report = compare(session, args.selector, scorer=scorer, alpha=args.alpha, against=args.against)
    if args.json_output:
        emit_json(report.to_dict())
        return

    def cell(value: float | None) -> str:
        return f"{value:>+9.3f}" if value is not None else f"{'—':>9}"

    print(f"{report.verdict}  {_RIVAL_MEANING[report.verdict]}")
    if report.lift > 0:
        print(f"{len(report.matching)} of {len(report.rivals)} rivals reach half the target's lift.")
    print(f"{'change in ' + report.metric:36}  cosine  as fitted   isolated")
    print(f"{report.selector:36}  {'':6}  {cell(report.lift)}  {cell(report.isolated_lift)}")
    for r in report.rivals:
        print(f"  {'+-'[r.pole < 0]} {r.selector:32}  {r.cosine * r.pole:>+6.2f}  {cell(r.lift)}  {cell(r.isolated_lift)}")
    for name, reason in report.skipped.items():
        progress(f"Skipped {name}: {reason}")


def run_counterbalanced(args: argparse.Namespace) -> None:
    from drowse.verify.counterbalanced import evaluate_items, parse_items

    spec = _read_spec(args.spec_json)
    rows = spec.get("items") if isinstance(spec, dict) else spec
    protocol = args.protocol or (spec.get("protocol") if isinstance(spec, dict) else None) or "crossed_s4"
    items = parse_items(protocol, rows)
    effective_config(args)
    check_steering(args.steer)
    with open_session(args) as session:
        report = evaluate_items(session, items, steering=args.steer)
    if args.json_output:
        emit_json(report.to_dict())
        return
    for key, value in report.to_dict().items():
        print(f"{key:<22} {value}")


def run_backfill(args: argparse.Namespace) -> None:
    from drowse.loom.tree import LoomTree
    from drowse.reflex import backfill_probe_on_path

    effective_config(args)
    tree = LoomTree.load(args.tree)
    with open_session(args) as session:
        session.restore_tree(tree.to_dict(include_tokens=True))
        name = session.add_probe(args.selector)
        report = backfill_probe_on_path(session, name, args.leaf or session.tree.active_node_id,
                                        max_nodes=args.max_nodes)
        session.tree.save(args.output)
    if args.json_output:
        emit_json(report)
    else:
        print(f"Updated {report['tokens_updated']} tokens in {len(report['node_ids'])} turns. Saved {args.output}")


def run_reflex(args: argparse.Namespace) -> None:
    from drowse.reflex import ReflexSpec, generate_with_reflex
    from drowse.generation.sampling import SamplingConfig

    effective_config(args, default_max_tokens=128)
    spec = ReflexSpec(args.reflex, probe=args.probe, threshold=args.threshold, k=args.branches,
                      patience=args.patience, action=args.action)
    with open_session(args) as session:
        if args.probe:
            session.add_probe(args.probe, as_name=args.probe)
        runs = generate_with_reflex(session, args.prompt, reflexes=[spec],
                                    sampling=SamplingConfig(max_tokens=args.max_tokens, seed=args.seed, logprobs=0))
        if args.output:
            session.tree.save(args.output)
    if args.json_output:
        emit_json(runs.to_dict())
    else:
        for row in runs:
            print(row.text)
            for event in row.reflex_events:
                print(event)
        if runs.metrics:
            print(runs.metrics)


_MAX_TOKENS = "--max-tokens"
_HTML = arg("--html", metavar="FILE", help="Write a self-contained interactive HTML report")
_BLIND = arg("--blind-html", metavar="FILE", help="Write a blind review with shuffled, unlabeled replies")

GROUP = Verb(
    "experiment", "Run and replay experiment trees",
    description="Repeatable research runs.",
    verbs=(
        XRAY,
        Verb(
            "compare", "Compare base, steered and prompted replies on identical answer prefixes",
            run=run_compare,
            args=(
                MODEL, arg("prompt", nargs="?", help="Standalone prompt (or use --spec)"),
                arg("--spec", metavar="FILE", help="Comparison spec or exported report JSON"),
                STEER, arg("--instruction", help="Additional instruction for the prompt-only control"),
                arg("--trace", choices=("off", "bands", "layers"),
                    help="Replay the steered reply omitting one depth band or layer at a time (default off)"),
                arg("--raw", action="store_true", default=None, help="Continue raw text without a chat template"),
                arg("--seed", type=int), arg("--temperature", type=float, help="Default: greedy"),
                arg(_MAX_TOKENS, type=positive_int, help="Tokens per reply (1 to 128, default 96)"),
                arg("-o", "--output", help="Save the full JSON report, including per-token odds"),
                _HTML, _BLIND,
                PROBES.but(help="Fit and attach probe categories first (default: none)"),
                MODEL_LOAD, BACKEND, JSON, INJECTION, CONFIG,
            ),
        ),
        Verb(
            "calibrate", "Choose a strength and layer range, then test on held-out prompts",
            run=run_calibrate,
            args=(
                MODEL, arg("spec_json", nargs="?", help="Calibration spec or report JSON (default: bundled email greetings)"),
                arg("--check", action="store_true", help="Exit 1 unless the held-out check passes"),
                arg("--min-advantage", type=float, metavar="DELTA",
                    help="Require steering to beat the instruction by DELTA in both splits (0.02 = 2 points)"),
                arg("-o", "--output", help="Save all settings and per-example measurements as JSON"),
                _HTML,
                PROBES.but(help="Fit and attach probe categories first (default: none)"),
                MODEL_LOAD, BACKEND, JSON, INJECTION, CONFIG,
            ),
        ),
        Verb(
            "report", "Turn a saved comparison or calibration into HTML without loading a model",
            run=run_report,
            args=(arg("report_json", help="Full result JSON from the dashboard, CLI or API"), _HTML, _BLIND),
        ),
        Verb("backfill", "Replay a probe on a saved Loom path", run=run_backfill,
             args=(MODEL, arg("selector"), arg("tree"), arg("--leaf"), arg("--max-nodes", type=positive_int, default=8),
                   arg("-o", "--output", required=True), MODEL_LOAD, JSON, CONFIG)),
        Verb("reflex", "Generate with a closed-loop control", run=run_reflex,
             args=(MODEL, arg("prompt"), arg("--reflex", choices=("anti_collapse", "branch_on_doubt", "verify_pause"),
                   default="anti_collapse"), arg("--probe"), arg("--threshold", type=float, default=0),
                   arg("--branches", type=positive_int, default=2), arg("--patience", type=positive_int, default=3),
                   arg("--action", choices=("stop", "pulse"), default="stop"), arg("--seed", type=int, default=0),
                   arg(_MAX_TOKENS, type=positive_int), arg("-o", "--output"), MODEL_LOAD, JSON, CONFIG)),
        Verb(
            "envelope", "Scan coherence limits for one steering selector", run=run_envelope,
            args=(
                MODEL, arg("selector"),
                arg("--prompts", nargs="+", default=["Describe a quiet morning.", "How does a bicycle work?"]),
                arg("--alphas", default="0:1:0.1", help="Comma list, start:stop:step or linspace(a,b,n)"),
                arg(_MAX_TOKENS, type=positive_int, default=None, help="Tokens per prompt (default 32)"),
                MODEL_LOAD, JSON, INJECTION, CONFIG,
            ),
        ),
        Verb(
            "null-test", "Compare a direction against matched random writes", run=run_null_test,
            args=(
                MODEL, arg("selector"),
                OneOf((arg("--template", metavar="NAME"), arg("--prompts", metavar="FILE",
                       help="JSON object with prompts (array), positive and negative completions"))),
                arg("--value", help="Template value to score (default first)"),
                arg("--n-nulls", type=positive_int, default=99), arg("--alpha", type=float, default=.5),
                arg("--seed", type=int, default=0), MODEL_LOAD, JSON, INJECTION, CONFIG,
            ),
        ),
        Verb(
            "rivals", "Compare a direction against other fitted concepts at the same dose", run=run_rivals,
            args=(
                MODEL, arg("selector"),
                OneOf((arg("--template", metavar="NAME"), arg("--prompts", metavar="FILE",
                       help="JSON object with prompts (array), positive and negative completions"))),
                arg("--value", help="Template value to score (default first)"),
                arg("--against", nargs="+", metavar="CONCEPT", help="Rivals to use (default: every fitted concept)"),
                arg("--alpha", type=float, default=.25), MODEL_LOAD, JSON, INJECTION, CONFIG,
            ),
        ),
        Verb("trials", "List every recorded null test with its corrected p-value", run=run_trials, args=(MODEL, JSON)),
        Verb(
            "counterbalanced", "Test recall and conflicting rule choices", run=run_counterbalanced,
            args=(
                MODEL, arg("spec_json", help="Path to a JSON item array or an object with protocol and items"),
                arg("--protocol", choices=("crossed_s4", "multi_foil")), STEER, MODEL_LOAD, JSON, INJECTION, CONFIG,
            ),
        ),
        Verb(
            "fan", "Run an alpha grid as one experiment", run=run_fan,
            description="Generate one loom sibling per alpha-grid row.",
            args=(
                MODEL,
                arg("prompt", help="Prompt to fan out"),
                arg("-g", "--grid", action="append", required=True, metavar="CONCEPT=ALPHAS",
                    help="Alpha grid term, repeatable (e.g. happy.sad=-0.4,0,0.4)"),
                STEER.but(help="Fixed steering composed under every grid row "
                               "(YAML vectors: is serve-only and never applies)"),
                MODEL_LOAD, PROBES,
                arg(_MAX_TOKENS, type=positive_int, default=None,
                    help="Max tokens per grid row (default: 256)"),
                JSON, INJECTION, TOP_K_ALTS, CONFIG,
            ),
        ),
        Verb(
            "transcript", "Replay saved transcripts",
            verbs=(
                Verb(
                    "run", "Replay a transcript and report probe-reading drift",
                    run=run_transcript,
                    description="Import a YAML transcript as a fresh branch, "
                                "regenerate each assistant turn under its imported "
                                "parent with the recorded recipe, and report the "
                                "per-turn reading drift.",
                    args=(
                        arg("path", help="Path to a drowse transcript YAML file"),
                        MODEL.but(nargs="?", default=None,
                                  help="Model ID (default: the transcript's model_id)"),
                        MODEL_LOAD, PROBES,
                        arg(_MAX_TOKENS, type=positive_int, default=None,
                            help="Max tokens per replayed turn (default: 256)"),
                        INJECTION,
                        CONFIG[0],
                        arg("-s", "--strict", action="store_true",
                            help="Refuse to replay when the probe roster drifted"),
                    ),
                ),
            ),
        ),
        Verb(
            "naturalness", "Score a steered generation's behavior-manifold naturalness",
            run=run_naturalness,
            description="Fit a behavior-space manifold over a manifold's node "
                        "corpus (on its authored layout, or a discover manifold's "
                        "per-model fitted one) and report the mean / max "
                        "Bhattacharyya distance of a steered trajectory to it "
                        "(low = natural).",
            args=(
                MODEL,
                arg("prompt", help="Prompt to generate from"),
                arg("--manifold", required=True, metavar="NAME",
                    help="Manifold (name, ns/name, or folder) whose node corpus "
                         "seeds the behavior manifold (>= 3 nodes)"),
                STEER.but(required=True, help="Steering expression to evaluate (e.g. 'mood%%0.5')"),
                arg("--compare-linear", action="store_true",
                    help="Also score the straight-chord baseline (-S must be one '%%' term)"),
                arg(_MAX_TOKENS, type=positive_int, default=None,
                    help="Max tokens per scored run (default: 128)"),
                MODEL_LOAD, JSON, INJECTION, CONFIG,
            ),
        ),
    ),
)
