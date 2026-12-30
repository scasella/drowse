"""Project a single geometry replay into the Loom's existing row shapes."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any
from typing_extensions import TypedDict

import torch

from drowse.readout.monitor import Monitor
from drowse.model.tokens import last_content_index
from drowse.readout.measurements import (
    aggregate_measurements,
    build_measurements,
    summary_measurements,
    token_row_measurements,
)
from .errors import ReflexError

if TYPE_CHECKING:
    from drowse.loom.replay import ReplayForward
    from drowse.readout.types import ProbeReading
    from drowse.session.session import DrowseSession


class BackfillReport(TypedDict):
    node_ids: list[str]
    tokens_updated: int
    skipped: list[str]
    skip_reasons: dict[str, str]


def _merge(old: Any, name: str, reading: ProbeReading, *, aggregate: bool = False) -> Any:
    envelope = build_measurements(
        scope="aggregate" if aggregate else "token", provenance="replayed", geometry_readings={name: reading}
    )
    assert envelope is not None
    instruments = (old or {}).get("instruments", {})
    readings = instruments.get("geometry", {}).get("readings", {})
    whole = instruments.keys() - {"geometry"} or any("coords_per_layer" in r for r in readings.values())
    patch: Any
    if aggregate:
        patch = aggregate_measurements(envelope)
    elif whole:
        patch = summary_measurements(envelope, per_layer=True)
    else:
        patch = token_row_measurements(envelope)
    if not old:
        return patch
    merged = deepcopy(old)
    merged["provenance"] = "replayed"
    merged["instruments"].setdefault("geometry", {}).setdefault("readings", {}).update(
        patch["instruments"]["geometry"]["readings"]
    )
    if not aggregate:
        merged.setdefault("scores", {}).update(patch["scores"])
    return merged


@torch.inference_mode()
def backfill_probe_on_path(
    session: DrowseSession,
    probe_name: str,
    leaf_node_id: str,
    *,
    max_nodes: int = 8,
) -> BackfillReport:
    """Replay each recipe with its recorded adapters. Authored captures have
    no adapter receipt, so they always use base weights.
    """
    if type(max_nodes) is not int or max_nodes < 1:
        raise ReflexError("max_nodes must be positive")
    # Isolate the prefix before steering or changing adapters can invalidate it.
    with session.verification_scope():
        tree, replay = session.tree, session.token_replayer
        loaded = {info["name"] for info in session.adapters.list()}
        layers = sorted(session.monitor.probe_layers({probe_name}))
        if not layers:
            raise ReflexError(f"Attach geometry probe {probe_name!r} before backfill")
        monitor = Monitor(
            {probe_name: session.monitor.manifolds[probe_name]},
            whitener=session.monitor.whitener,
            n_layers=len(session.layers),
        )
        rev = tree.rev
        updates = {}
        skipped: dict[str, str] = {}
        count = 0

        def read(forward: ReplayForward) -> dict[int, ProbeReading]:
            block = replay.capture_rows(forward, session.model, session.layers, layers)
            if not block:
                return {}
            offset = max(0, -forward.producing_position(0))
            return {
                j + offset: monitor.score_single_token({i: h[j] for i, h in block.items()})[probe_name]
                for j in range(len(next(iter(block.values()))))
            }

        for node in tree.path_to(leaf_node_id)[1:][-max_nodes:]:
            thinking = node.thinking_tokens or []
            visible: list[dict[str, Any]] = node.tokens or []
            raw = node.raw_token_ids or []
            generated = node.recipe is not None
            size = len(raw) if generated else len(thinking) + len(visible)
            if not size or (not generated and not node.prompt_capture):
                skipped[node.id] = "missing_capture"
                continue
            if not generated and size == 1 and node.prompt_capture is not None:
                capture = node.prompt_capture
                if (capture.thinking_start if thinking else capture.start) == 0:
                    skipped[node.id] = "no_producing_token"
                    continue
            if generated and not (thinking or visible):
                # Untapped, plain completion. Never guess channel boundaries.
                if session.tokenizer.decode(raw, skip_special_tokens=True) != node.text or node.thinking_text:
                    skipped[node.id] = "unknown_channels"
                    continue
                visible = [
                    dict(raw_index=i, token_id=t, text=session.tokenizer.decode([t]), logprob=None, perplexity=None)
                    for i, t in enumerate(raw)
                ]
            recorded = node.recipe.adapters if node.recipe is not None else []
            names = [entry["name"] for entry in recorded]
            if len(set(names)) != len(names) or not loaded.issuperset(names):
                skipped[node.id] = "adapter_mismatch"
                continue
            with session.adapters.use(names):
                # Compare the actual selection, including order, scale, filters and digest.
                if session.adapters.receipt() != recorded:
                    skipped[node.id] = "adapter_mismatch"
                    continue
                _, readings = replay.forward(
                    node.id, size - 1, run=read, label="probe backfill", raw=session.is_base_model
                )
            rows = []
            for i, row in enumerate([*thinking, *visible]):
                value = readings.get(row.get("raw_index", -1) if generated else i)
                if value is None or not value.coords:
                    rows.append(row)
                    continue
                rows.append({**row, "measurements": _merge(row.get("measurements"), probe_name, value)})
                count += 1
            scores, aggregate = dict(node.aggregate_readings), node.aggregate_measurements
            if generated and readings:
                endpoint = last_content_index(raw, session.tokenizer)
                if node.finish_reason == "stop_sequence" and visible:
                    raw_idx = visible[-1].get("raw_index")
                    if raw_idx is not None:
                        endpoint = raw_idx
                value = readings.get(endpoint)
                if value is not None and value.coords:
                    scores[probe_name] = value.coords[0]
                    aggregate = _merge(aggregate, probe_name, value, aggregate=True)
            updates[node.id] = (rows[len(thinking) :] or None, rows[: len(thinking)] or None, scores, aggregate)
        tree.publish_backfill(rev, updates)
        return BackfillReport(node_ids=list(updates), tokens_updated=count, skipped=list(skipped), skip_reasons=skipped)
