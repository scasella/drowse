"""CLI for portable witnesses and the model forensics card."""

import argparse
import json
from pathlib import Path

from drowse.base.atomic import write_bytes_atomic, write_json_atomic
from drowse.cli.context import CliError, effective_config, emit_json, open_session
from drowse.cli.spec import CONFIG, INJECTION, MODEL, MODEL_LOAD, PROBES, Verb, arg, positive_int


def run_verify(args: argparse.Namespace) -> None:
    from drowse.witness import verify_witness_bundle

    result = verify_witness_bundle(args.path)
    emit_json(result.to_dict())
    if result.status != "PASS":
        raise CliError(result.status, exit_code=1)


def run_seal(args: argparse.Namespace) -> None:
    from drowse.witness import seal_witness_bundle

    try:
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        out = seal_witness_bundle(args.output, **spec)
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        raise CliError(f"Invalid witness specification ({exc})") from exc
    print(out)


def run_replay(args: argparse.Namespace) -> None:
    from drowse.witness import replay_witness_bundle, verify_witness_bundle

    status = verify_witness_bundle(args.path).status
    if status not in ("PASS", "FAIL_CLAIM"):
        raise CliError(status)
    effective_config(args)
    with open_session(args, roster=bool(args.probes)) as host:
        emit_json(replay_witness_bundle(host, args.path).to_dict())


def run_xray(args: argparse.Namespace) -> None:
    from drowse.witness.xray import CHECKS, run_model_xray, render_xray_html

    if args.checks and (set(args.checks) - set(CHECKS) or len(set(args.checks)) != len(args.checks)):
        raise CliError("Choose distinct checks from " + ", ".join(CHECKS))
    effective_config(args, default_max_tokens=24)
    with open_session(args, roster=bool(args.probes)) as host:
        report = run_model_xray(
            host, checks=args.checks, seed=args.seed, include_envelope=not args.no_envelope, max_tokens=args.max_tokens
        )
    if args.html:
        write_bytes_atomic(Path(args.html), render_xray_html(report).encode())
    if args.seal:
        report.seal(args.seal)
    if args.output:
        write_json_atomic(Path(args.output), report.to_dict())
    else:
        emit_json(report.to_dict())


XRAY = Verb(
    "xray",
    "Scan model behavior, unembedding and decode parity",
    run=run_xray,
    args=(
        MODEL,
        MODEL_LOAD,
        PROBES,
        INJECTION,
        CONFIG,
        arg("--seed", type=int, default=0),
        arg("--checks", nargs="+"),
        arg("--no-envelope", action="store_true"),
        arg("--max-tokens", type=positive_int),
        arg("-o", "--output"),
        arg("--html"),
        arg("--seal"),
    ),
)

GROUP = Verb(
    "witness",
    "Seal and verify experiment evidence",
    verbs=(
        Verb("verify", "Check a witness offline", run=run_verify, args=(arg("path"),)),
        Verb(
            "seal",
            "Seal a JSON specification with protocol and receipts",
            run=run_seal,
            args=(arg("spec"), arg("-o", "--output", required=True)),
        ),
        Verb(
            "replay",
            "Replay a verified witness statelessly",
            run=run_replay,
            args=(MODEL, arg("path"), MODEL_LOAD, PROBES, INJECTION, CONFIG),
        ),
    ),
)
