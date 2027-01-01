"""``drowse experiment <verb>`` — repeatable research runs: an alpha-grid
fan, transcript replay, and the behavior-manifold naturalness eval."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from drowse.cli.context import (
    CliError, check_steering, effective_config, emit_json, existing_template, open_session, progress,
)
from drowse.cli.verbs.witness import XRAY
from drowse.cli.spec import (
    CONFIG, INJECTION, JSON, MODEL, MODEL_LOAD, PROBES, STEER, TOP_K_ALTS, Verb,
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


def run_null_test(args: argparse.Namespace) -> None:
    from drowse.verify import PromptMarginScorer, TemplateChoiceScorer, run_null_arena

    if args.template is not None:
        scorer = TemplateChoiceScorer(existing_template(args.template), args.value)
    elif args.prompts and args.value is None:
        payload = _read_spec(args.prompts)
        if not isinstance(payload, dict) or set(payload) != {"prompts", "positive", "negative"}:
            raise CliError("expected a JSON object with prompts, positive and negative")
        scorer = PromptMarginScorer(**payload)
    else:
        raise CliError("choose --template NAME [--value TEXT] or --prompts FILE")
    effective_config(args)
    _check_selector(args.selector)
    with open_session(args) as session:
        result = run_null_arena(session, args.selector, scorer=scorer, n_nulls=args.n_nulls,
                                seed=args.seed, alpha=args.alpha)
    if args.json_output:
        emit_json(result.to_dict())
        return
    print(f"{result.verdict}  p={result.p_value:.5g}  target Δ={result.target_delta:.5g}  "
          f"null mean={result.null_mean:.5g}  p95={result.null_p95:.5g}  max={result.null_max:.5g}")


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

GROUP = Verb(
    "experiment", "Run and replay experiment trees",
    description="Repeatable research runs.",
    verbs=(
        XRAY,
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
