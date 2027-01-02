"""The ``drowse`` command line: twelve verb groups, one error boundary.

    drowse serve <model> [...]
    drowse manifold {extract,generate,from-template,fit,bake,isolate,merge,transfer,platonic-transfer,compare,why,compile} ...
    drowse pack {ls,show,install,search,push,rm,clear,refresh,export} ...
    drowse experiment {compare,calibrate,report,fan,transcript,naturalness,envelope,null-test,rivals,trials,counterbalanced,xray,backfill,reflex} ...
    drowse memory {parity,transplant,sidecar} ...
    drowse adapter {ls,load,unload,audit,collide,leakage} ...
    drowse witness {seal,verify,replay} ...
    drowse config {show,validate} ...
    drowse template {create,ls,show,score,rm} ...
    drowse lens {fit,fetch,ls,show,use,top,decompose,rm} ...
    drowse sae {train,fetch,ls,show,use,rm} ...
    drowse unit {read,top,find,stats,transfer-circuit,fetch,ls,rm} ...

Each group lives in ``drowse.cli.verbs.<group>`` as a declarative
:class:`~drowse.cli.spec.Verb` tree.  Building the parser imports only those
modules — runners import the engine lazily — so ``drowse --help`` never loads
torch.  ``drowse`` alone, or a bare group, prints that level's help (exit 0).
"""

from __future__ import annotations

import argparse
import os
import sys

from drowse.cli.context import CliError, exit_code_for
from drowse.cli.spec import Verb, attach
from drowse.errors import DrowseError

os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning:multiprocessing.resource_tracker")


def _groups() -> tuple[Verb, ...]:
    from drowse.cli.verbs import (
        adapter, config, experiment, lens, manifold, memory, pack, sae, serve, template, unit, witness,
    )

    return (
        serve.GROUP, manifold.GROUP, pack.GROUP, config.GROUP,
        experiment.GROUP, template.GROUP, lens.GROUP, sae.GROUP, unit.GROUP, witness.GROUP, adapter.GROUP, memory.GROUP,
    )


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="drowse",
        description="Activation steering + trait monitoring for local HuggingFace models",
        epilog="Run `drowse <verb> -h` for verb-specific options.",
    )
    attach(root, Verb("drowse", "", verbs=_groups()), ())
    return root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = list(sys.argv[1:] if argv is None else argv)
    # argparse mistakes a negative range or comma grid for a flag.
    if args[:2] == ["experiment", "envelope"] and "--alphas" in args:
        i = args.index("--alphas")
        if i + 1 < len(args) and args[i + 1].startswith("-") and not args[i + 1].startswith("--"):
            args[i:i + 2] = ["--alphas=" + args[i + 1]]
    return build_parser().parse_args(args)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    prefix = f"drowse {args.command}".rstrip()
    try:
        args.func(args)
    except CliError as e:
        print(f"{prefix}: {e}", file=sys.stderr)
        sys.exit(e.exit_code)
    except DrowseError as e:
        status, message = e.user_message()
        print(f"{prefix}: {message}", file=sys.stderr)
        sys.exit(exit_code_for(status))
    except (FileNotFoundError, FileExistsError) as e:
        print(f"{prefix}: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print(f"{prefix}: interrupted", file=sys.stderr)
        sys.exit(130)
