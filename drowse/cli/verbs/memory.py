"""Inspect and transfer the running server's memory, keeping file IO local."""
import argparse
import base64
from pathlib import Path
from typing import Any

from drowse.base.atomic import write_bytes_atomic
from drowse.cli.context import CliError, emit_json
from drowse.cli.local import LIVE, local_request
from drowse.cli.spec import Verb, arg, nonnegative_int, positive_int


def run(args: argparse.Namespace) -> None:
    action = args.command.split()[-1]
    path = "/drowse/v1/memory/"
    body: dict[str, Any] = {}
    if action == "parity":
        path += action
        body = dict(prompt_prefix=args.prefix, suffix=args.suffix, steering=args.steer)
    elif action == "transplant":
        path += action
        body = dict(donor_input=args.donor, recipient_input=args.recipient, component=args.component,
                    layers=args.layers, kv_heads=args.kv_heads, span=args.span, followers=args.followers,
                    write_mask_before=not args.post_write, decision_cue_token=args.decision_cue_token,
                    max_new_tokens=args.max_new_tokens)
    elif action == "status":
        path += "status"
    elif action == "save":
        path += "sidecar/export"
    elif action == "load" or (action == "attach" and args.checkpoint is not None):
        from drowse.memory.register_v41 import inspect_safetensors_kind, safetensors_header

        try:
            data = Path(args.path if action == "load" else args.checkpoint).read_bytes()
            kind = inspect_safetensors_kind(data) if action == "load" else "v41_checkpoint"
            encoded = base64.b64encode(data).decode()
            if kind == "v41_checkpoint":
                path += "sidecar/attach"
                body = dict(checkpoint_base64=encoded)
            elif kind == "v41_state":
                path += "sidecar/import"
                body = dict(safetensors_base64=encoded)
            else:
                path += "sidecar/attach"
                body = dict(n_slots=safetensors_header(data)["slots"]["shape"][0], safetensors_base64=encoded)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise CliError("Cannot read register safetensors") from exc
    else:
        path += "sidecar/" + action
        if action == "attach":
            body = dict(n_slots=args.slots)
    result = local_request(args.port, "GET" if action == "status" else "POST", path, body)
    if action == "save":
        write_bytes_atomic(Path(args.path), base64.b64decode(result.pop("safetensors_base64")))
    emit_json(result)


GROUP = Verb("memory", "Inspect or transplant memory on a local drowse server", verbs=(
    Verb("parity", "Compare cached and cold suffix logits", run,
         (arg("prefix"), arg("suffix"), arg("-S", "--steer"), LIVE)),
    Verb("transplant", "Compare donor and recipient states", run, (
        arg("donor"), arg("recipient"), arg("--component", default="full_KV",
            choices=("pre_rope_K", "V", "full_KV", "deltanet_recurrent", "deltanet_conv", "factorial")),
        arg("--layers", nargs="+", type=nonnegative_int), arg("--kv-heads", nargs="+", type=nonnegative_int),
        arg("--span", nargs=2, type=nonnegative_int, metavar=("START", "END")),
        arg("--followers", type=nonnegative_int, default=0), arg("--post-write", action="store_true"),
        arg("--decision-cue-token", type=nonnegative_int), arg("--max-new-tokens", type=positive_int, default=16), LIVE)),
    Verb("sidecar", "Control register memory", verbs=(
        Verb("status", "Inspect lineage and register state", run, LIVE),
        Verb("attach", "Attach a prototype or trained register checkpoint", run, (
            arg("--slots", type=int, choices=(16, 32), default=16), arg("--checkpoint", metavar="PATH"), LIVE)),
        Verb("detach", "Detach register memory", run, LIVE),
        Verb("save", "Save register safetensors", run, (arg("path"), LIVE)),
        Verb("load", "Restore register safetensors", run, (arg("path"), LIVE)),
        Verb("reset", "Clear both banks", run, LIVE),
    )),
))
