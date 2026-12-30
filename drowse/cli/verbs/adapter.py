"""Offline factor audit and control of the local server's resident LoRAs."""

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from drowse.cli.context import CliError, emit_json
from drowse.cli.local import LIVE, local_request
from drowse.cli.spec import JSON, Verb, arg, nonnegative_int, positive_int


def run_audit(args: argparse.Namespace) -> None:
    from drowse.adapters import audit_adapters

    result = audit_adapters(args.paths)
    if args.json_output:
        emit_json(result)
        return
    for adapter in result["adapters"]:
        print(f"{adapter['name']}  ‖ΔW‖ {adapter['frobenius']:.7g}  {adapter['sha256']}")
        for row in adapter["spectra"]:
            print(
                f"  L{row['layer']}.{row['site']}  {row['frobenius']:.7g}  "
                f"rank {row['effective_rank']:.3f}  top-1 {row['top1_energy']:.2%}"
            )
    for pair in result["pairwise"]:
        print(f"{pair['left']} × {pair['right']}  cosine {pair['cosine']}")


def _matrix(path: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError(f"Expected a JSON matrix or site map in {path}") from exc


def run_live(args: argparse.Namespace) -> None:
    verb = args.command.split()[-1]
    method, path = "POST", "/" + verb
    body: dict[str, Any] | None = None
    if verb == "ls":
        method, path = "GET", ""
    elif verb == "unload":
        method, path = "DELETE", "/" + quote(args.name, safe="")
    elif verb == "load":
        body = dict(
            path=str(Path(args.path).expanduser().absolute()),
            name=args.name,
            enabled=not args.disabled,
            scale=args.scale,
            mlx_scale=args.mlx_scale,
            layers=args.layers,
            sites=args.sites,
            positions=args.positions,
        )
    elif verb == "collide":
        body = dict(
            texts=args.texts,
            adapter_old=args.old,
            adapter_new=args.name,
            stack=not args.replace,
            top_k=args.top_k,
            mode=args.mode,
            collision_positions=args.positions,
            sites=args.sites,
            protected_basis_V=_matrix(args.basis) if args.basis else None,
        )
    elif verb == "leakage":
        body = dict(
            adapter_name=args.name, protected_basis_V=_matrix(args.basis), heldout_activations_X=_matrix(args.heldout)
        )
        if args.texts:
            body["texts"] = args.texts
    emit_json(local_request(args.port, method, "/drowse/v1/adapters" + path, body))


SITES = arg("--sites", nargs="+")
POSITIONS = arg("--positions", nargs="+", type=nonnegative_int)
GROUP = Verb(
    "adapter",
    "Audit LoRA weights or control a running drowse server",
    verbs=(
        Verb("audit", "Audit adapter paths on CPU", run_audit, (arg("paths", nargs="+"), JSON)),
        Verb("ls", "List mounted adapters", run_live, LIVE),
        Verb(
            "load",
            "Mount a PEFT directory or MLX file",
            run_live,
            (
                arg("path"),
                arg("--name"),
                arg("--scale", type=float, default=1.0),
                arg("--mlx-scale", type=float),
                arg("--disabled", action="store_true"),
                arg("--layers", nargs="+", type=nonnegative_int),
                SITES,
                POSITIONS,
                LIVE,
            ),
        ),
        Verb("unload", "Unmount an adapter", run_live, (arg("name"), LIVE)),
        Verb(
            "collide",
            "Scan aligned tokens or preview a repair",
            run_live,
            (
                arg("name"),
                arg("texts", nargs="+"),
                arg("--old"),
                arg("--replace", action="store_true"),
                arg("-k", "--top-k", type=positive_int, default=10),
                arg("--mode", choices=("mask_positions", "site_filter", "input_nullspace", "shift_centroid")),
                arg("--basis", metavar="JSON"),
                SITES,
                POSITIONS,
                LIVE,
            ),
        ),
        Verb(
            "leakage",
            "Measure held-out leakage and layer amplification",
            run_live,
            (
                arg("name"),
                arg("--basis", required=True, metavar="JSON"),
                arg("--heldout", required=True, metavar="JSON"),
                arg("--texts", nargs="+"),
                LIVE,
            ),
        ),
    ),
)
