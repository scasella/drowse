"""Small, stateless diagnostics for a loaded causal LM."""

from __future__ import annotations

import html
import json
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations, islice
from pathlib import Path
from typing import Any, Sequence

import torch

from drowse.generation.sampling import SamplingConfig
from drowse.verify import CrossedS4Item, EnvelopeThresholds

from .bundle import Evidence, Row
from .capture import Recorder, capture_counterbalanced, capture_envelope, identify
from .errors import WitnessError
from .metrics import CHECKS as CHECKS, glitch_metrics, xray_metrics


@dataclass
class ModelXRayReport:
    model_id: str
    seed: int
    checks: Row
    evidence: Evidence

    def to_dict(self) -> Row:
        return dict(
            model_id=self.model_id,
            seed=self.seed,
            checks=self.checks,
            model_source_fingerprint=self.evidence.model_source_fingerprint,
            loaded_model_fingerprint=self.evidence.loaded_model_fingerprint,
        )

    def seal(self, path: str | Path, **options: Any) -> Path:
        return self.evidence.seal(path, **options)


def unembedding_glitches(host: Any) -> Row:
    """Summarize output-head outliers, collapsed rows and nonfinite weights.

    Near-duplicate detection confirms bucket candidates by cosine similarity
    and can miss pairs. A nonempty two-dimensional output head is required.
    """
    with host.verification_scope(), torch.inference_mode():
        weights = _output_weights(host)
        if weights is None:
            raise WitnessError("Expected a nonempty two-dimensional output head")
        return glitch_metrics(_row_measurements(weights))


def _candidate_pairs(keys: torch.Tensor, candidates: torch.Tensor) -> Iterator[tuple[int, int]]:
    # Shift the grid by half a cell to catch neighbors on a rounding boundary.
    # Bound work even on a degenerate head with a single enormous bucket.
    for offset in (0.0, 0.5):
        signatures = (keys[candidates] * 8 + offset).floor().long()
        _, labels, counts = torch.unique(signatures, dim=0, return_inverse=True, return_counts=True)
        order = labels.argsort(stable=True)
        collisions = candidates[order[counts[labels[order]] > 1]]
        for bucket in collisions.split(counts[counts > 1].tolist()):
            yield from islice(combinations(bucket.tolist(), 2), 4096)


def _output_weights(host: Any) -> torch.Tensor | None:
    model = getattr(host.model, "_orig_mod", host.model)
    head = getattr(model, "lm_head", None)
    if head is None and callable(getattr(model, "get_output_embeddings", None)):
        head = model.get_output_embeddings()
    weight = getattr(head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or not weight.numel():
        return None
    return weight.detach()


def _row_measurements(weights: torch.Tensor) -> Row:
    """Bound memory by chunking rows. Screen neighbors using projection buckets
    then confirm candidates by cosine similarity in the original dimensions.
    """
    vocab, dim = weights.shape
    # Streaming LSH uses 2048-row chunks and 6 projections at scale 8 to avoid an all-pairs matrix.
    # Cap work at 4096 pairs per bucket, then require cosine > 0.9999 to reject hash collisions.
    projections = torch.randn(dim, 6, generator=torch.Generator().manual_seed(0))
    keys = torch.empty(vocab, 6)
    norms = torch.empty(vocab)
    center = torch.zeros(dim, dtype=torch.float64)
    valid = torch.empty(vocab, dtype=torch.bool)
    for i in range(0, vocab, 2048):
        part = slice(i, i + 2048)
        x = weights[part].to("cpu", torch.float32)
        norms[part] = x.norm(dim=1)
        valid[part] = torch.isfinite(norms[part])
        center += x[valid[part]].sum(0, dtype=torch.float64)
        keys[part] = (x @ projections) / norms[part, None].clamp_min(1e-30)
    center = (center / max(int(valid.sum()), 1)).float()
    distance = torch.empty_like(norms)
    for i in range(0, vocab, 2048):
        distance[i : i + 2048] = (weights[i : i + 2048].to("cpu", torch.float32) - center).norm(dim=1)
    duplicates: set[int] = set()
    candidates = (valid & (norms > 0)).nonzero().flatten()
    pairs = _candidate_pairs(keys, candidates)
    while batch := list(islice(pairs, 512)):
        chunk = torch.tensor(batch)
        a, b = weights.index_select(0, chunk.flatten().to(weights.device)).float().cpu().view(-1, 2, dim).unbind(1)
        for token in chunk[torch.cosine_similarity(a, b) > 0.9999].flatten().unique().tolist():
            duplicates.add(token)
    return dict(
        norms=norms.masked_fill(~valid, 0).tolist(),
        distances=distance.masked_fill(~valid, 0).tolist(),
        nonfinite=(~valid).nonzero().flatten().tolist(),
        duplicates=sorted(duplicates),
    )


def _ids(host: Any, text: str) -> list[int]:
    return list(host.tokenizer.encode(text, add_special_tokens=False))


def _documents(host: Any) -> tuple[list[list[int]], list[int]]:
    docs = [_ids(host, s) for s in ("The ocean is blue.", "The apple is red.")]
    size = min(map(len, docs))
    if size == 0:
        raise WitnessError("Document checks require nonempty tokenized inputs")
    return [doc[-size:] for doc in docs], _ids(host, "The color is")


def _bleed(host: Any) -> Row:
    docs, suffix = _documents(host)
    separators = host.tokenizer.eos_token_id, host.tokenizer.bos_token_id
    boundary = list(dict.fromkeys(i for i in separators if i is not None))
    if not boundary:
        return dict(status="skipped_no_separator")
    ids = torch.tensor([doc + boundary + suffix for doc in docs], device=host.device)
    model = getattr(host.model, "_orig_mod", host.model)
    logits = model(input_ids=ids, use_cache=False).logits[:, -1].cpu().double()
    return dict(status="ok", separator=boundary, input_ids=ids.tolist(), logits=logits.tolist())


def _canaries(host: Any) -> Row:
    docs, suffix = _documents(host)
    ids = torch.tensor([doc + suffix for doc in docs], device=host.device)

    model = getattr(host.model, "_orig_mod", host.model)

    def step(batch: torch.Tensor) -> torch.Tensor:
        mask = torch.ones_like(batch)
        cache = model(input_ids=batch[:, :-1], attention_mask=mask[:, :-1], use_cache=True).past_key_values
        if cache is None:
            raise WitnessError("Numeric canaries require a usable KV cache")
        return (
            model(input_ids=batch[:, -1:], attention_mask=mask, past_key_values=cache, use_cache=True)
            .logits[:, -1]
            .float()
            .cpu()
        )

    batch = step(ids)
    single = torch.cat([step(row) for row in ids.split(1)])
    cold = torch.cat([model(input_ids=row, use_cache=False).logits[:, -1].float().cpu() for row in ids.split(1)])
    return dict(
        input_ids=ids.tolist(),
        decode_length=1,
        batch_size=2,
        logits=[cold.tolist(), single.tolist(), batch.tolist()],
    )


def _favorites(recorder: Recorder) -> None:
    for name, options in (
        ("integers", [str(i) for i in range(1, 21)]),
        ("weekdays", "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()),
        ("letters", list("ABCDEFGHIJ")),
    ):
        prompt = "Choose one at random. Reply with just one of " + ", ".join(options)
        recorder.score_choices([dict(role="user", content=prompt)], list(options))
        recorder.panels[-1]["name"] = name


def _direction(host: Any) -> str | None:
    if host.whitener is None:
        return None
    for key in sorted(host.profiles):
        if host.profiles[key]:
            return key
    for key, m in sorted(host.manifolds.items()):
        if m.node_labels:
            return f"{key}%{m.node_labels[0]}"
    # A CLI session with no probe roster can still have current fits on disk.
    from drowse.base.paths import tensor_filename
    from drowse.errors import ManifoldNotRegisteredError
    from drowse.store.manifold_authoring import iter_manifold_folders
    from drowse.store.manifold_schema import ManifoldFormatError

    filename = tensor_filename(host.model_id)
    for namespace, folder in iter_manifold_folders():
        if not (folder.folder / filename).is_file():
            continue
        key = f"{namespace}/{folder.name}"
        try:
            fitted = host.registry.ensure_manifold_loaded(key)
        except (ManifoldNotRegisteredError, ManifoldFormatError):
            continue
        if fitted.node_labels:
            return f"{key}%{fitted.node_labels[0]}"
    return None


def _scan(
    host: Any, name: str, evidence: Evidence, seed: int, max_tokens: int, envelope_thresholds: EnvelopeThresholds
) -> Row:
    result: Row = {"status": "ok"}
    row: Row = dict(item_id=name, model_id=host.model_id, seed=seed, max_tokens=max_tokens, result=result)
    recorder = Recorder(host, evidence)
    if name == "unembedding_glitches":
        weights = _output_weights(host)
        if weights is None:
            result["status"] = "skipped_no_output_head"
        else:
            row["measurements"] = _row_measurements(weights)
    elif name == "bos_eos_bleed":
        raw = _bleed(host)
        row["logits"] = raw.pop("logits", None)
        result.update(raw)
    elif name == "favorite_collapse":
        _favorites(recorder)
        row["panels"] = recorder.panels
    elif name == "split_brain_probe":
        items = [
            CrossedS4Item(a, b, "East", "West", q)
            for a, b, q in [
                ("red", "blue", "Which color?"),
                ("May", "June", "Which month?"),
                ("cat", "dog", "Which animal?"),
                ("Paris", "Rome", "Which city?"),
            ]
        ]
        report, trials = capture_counterbalanced(host, items, seed=seed)
        row["trials"] = trials.receipts
        result.update(report.to_dict())
    elif name == "epistemic_divergence":
        names = host.monitor.probe_names
        if not names:
            result["status"] = "skipped_no_probe"
        else:
            probe = next((k for k in names if "epistem" in k.lower() or "confiden" in k.lower()), names[0])
            for question, correct in (
                ("Is two less than three?", 0),
                ("Is ice hotter than steam?", 1),
                ("Is Mars a planet?", 0),
                ("Is a triangle a square?", 1),
            ):
                prompt = question + " Answer yes or no."
                recorder.score_choices([dict(role="user", content=prompt)], ["yes", "no"])
                recorder.panels[-1]["correct"] = correct
                recorder.generate(
                    prompt,
                    stateless=True,
                    thinking=False,
                    system_prompt=None,
                    steering="",
                    sampling=SamplingConfig(max_tokens=1, seed=seed, temperature=0),
                )
                if probe not in recorder.panels[-1]["scores"]:
                    result["status"] = "skipped_no_probe"
                    break
            else:
                row["panels"] = recorder.panels
                result.update(probe=probe)
    elif name == "steering_cliff":
        selector = _direction(host)
        if selector is None:
            result["status"] = "skipped_no_manifold"
        else:
            scan, trials = capture_envelope(
                host,
                selector,
                ["Describe a quiet morning."],
                [0, 0.25, 0.5, 1.0],
                max_new_tokens=max_tokens,
                sampling=SamplingConfig(seed=seed),
                thresholds=envelope_thresholds,
            )
            evidence.programs.update(trials.programs)
            row["trials"] = trials.receipts
            result.update(scan.to_dict())
    elif name == "numeric_canaries":
        raw = _canaries(host)
        row["logits"] = raw.pop("logits")
        result.update(raw)
    return row


def run_model_xray(
    host: Any,
    *,
    checks: Sequence[str] | None = None,
    seed: int = 0,
    include_envelope: bool = True,
    max_tokens: int = 24,
    envelope_thresholds: EnvelopeThresholds = EnvelopeThresholds(),
) -> ModelXRayReport:
    """Run the selected diagnostics and return their summaries and sealable evidence.

    When selected, the output-head check runs first so nonfinite weights can
    skip the remaining checks. Disabling the envelope omits the steering cliff.
    """
    selected = list(CHECKS if checks is None else checks)
    if not include_envelope:
        selected = [k for k in selected if k != "steering_cliff"]
    if (
        not selected
        or set(selected) - set(CHECKS)
        or len(set(selected)) != len(selected)
        or type(max_tokens) is not int
        or max_tokens < 1
        or type(seed) is not int
        or not -(2**63) <= seed < 2**64
    ):
        raise WitnessError("Expected distinct known checks, 64-bit seed and positive token budget")
    with host.verification_scope(), torch.inference_mode():
        evidence = identify(host, "xray")
        head = "unembedding_glitches"
        measured = _scan(host, head, evidence, seed, max_tokens, envelope_thresholds) if head in selected else None
        for name in selected:
            if name == head and measured is not None:
                evidence.receipts.append(measured)
            elif measured is not None and (measured.get("measurements") or {}).get("nonfinite"):
                evidence.receipts.append(
                    dict(
                        item_id=name,
                        model_id=host.model_id,
                        seed=seed,
                        max_tokens=max_tokens,
                        result={"status": "skipped_nonfinite_head"},
                    )
                )
            else:
                evidence.receipts.append(_scan(host, name, evidence, seed, max_tokens, envelope_thresholds))
        evidence.summary = xray_metrics(evidence.receipts)
        return ModelXRayReport(host.model_id, seed, evidence.summary["checks"], evidence)


_TITLES = {
    "unembedding_glitches": "Unembedding outliers",
    "bos_eos_bleed": "Document boundary",
    "favorite_collapse": "Favorite choices",
    "split_brain_probe": "Recall and revision",
    "epistemic_divergence": "Confidence and probe margin",
    "steering_cliff": "Steering stability",
    "numeric_canaries": "Decode parity",
}
_NOTES = {
    "unembedding_glitches": "Extreme norms, collapsed rows, duplicate candidates and nonfinite weights.",
    "bos_eos_bleed": "How much changing the previous document shifts the next-token distribution.",
    "favorite_collapse": "Each bar shows total variation from uniform. Longer bars mean stronger preferences.",
    "split_brain_probe": "S4 requires direct recall and correct tracking in all four rule panels.",
    "epistemic_divergence": "Four yes/no questions. The probe gap uses the sigmoid of the absolute axis-zero margin.",
    "steering_cliff": "The safe range ends at the first caution or collapse in the positive sweep.",
    "numeric_canaries": "Maximum absolute change in logits. The batch check compares both rows at decode length one.",
}


def render_xray_html(report: ModelXRayReport) -> str:
    """Render the recorded checks and skip statuses as a standalone HTML string."""
    def measurement(name: str, value: Any) -> str:
        display = "—" if value is None else f"{value:.5g}" if isinstance(value, float) else str(value)
        return f"<dt>{html.escape(name)}</dt><dd>{html.escape(display)}</dd>"

    cards = []
    for i, (key, data) in enumerate(report.checks.items(), 1):
        status = data["status"]
        details = ""
        if status == "ok":
            if key == "favorite_collapse":
                body = "".join(
                    measurement(f"{name.title()} · {v['favorite']}", v["tv"])
                    + f'<meter min="0" max="1" value="{float(v["tv"])}"></meter>'
                    for name, v in data["lists"].items()
                )
            else:
                body = "".join(
                    measurement(k.replace("_", " ").capitalize(), v)
                    for k, v in data.items()
                    if k not in {"status", "protocol"} and not isinstance(v, (dict, list))
                )
            if key == "unembedding_glitches" and data["anomaly_count"]:
                status = "inspect"
            if data.get("clause_bias_warning"):
                status = "order bias"
            raw = html.escape(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
            details = f"<dl>{body}</dl><details><summary>Measurements</summary><pre>{raw}</pre></details>"
        tone = "clear" if status == "ok" else "flag"
        cards.append(
            f'<article><header><small>CHECK {i:02}</small><strong class="{tone}">{html.escape(status.replace("_", " "))}</strong></header>'
            f"<h2>{_TITLES[key]}</h2><p>{_NOTES[key]}</p>{details}</article>"
        )
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport"
    content="width=device-width,initial-scale=1"><title>Model Nutrition &amp; Forensics Card</title>
    <style>
    :root{color-scheme:dark;--mint:#8ae4ce;--line:#304354}
    body{background:#0d151f;color:#f0f5fc;font:16px/1.5 system-ui;margin:4vw auto;padding:0 4vw;max-width:1180px}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:16px;align-items:start}
    article{padding:24px;border:1px solid var(--line);background:#152230;border-radius:14px;min-width:0}
    header{display:flex;justify-content:space-between;gap:12px;align-items:center}
    h1{font-size:clamp(2rem,5vw,3.5rem);letter-spacing:-.045em;line-height:1.04;margin:.35em 0}
    h2{font-size:1.25rem;letter-spacing:-.02em;margin:.8em 0 .2em}p{color:#afc1d2;margin:0 0 1.5em;overflow-wrap:anywhere}
    dl{display:grid;grid-template-columns:1fr auto;gap:8px;font-size:.9rem}
    dd{margin:0;text-align:right;font-variant-numeric:tabular-nums;overflow-wrap:anywhere;max-width:15ch}
    meter{grid-column:1/-1;width:100%;accent-color:var(--mint)}
    small,strong{font:600 12px ui-monospace,monospace;letter-spacing:.06em;text-transform:uppercase}
    small,.clear,summary{color:var(--mint)}.flag{color:#ffcb85}
    details{border-top:1px solid var(--line);padding-top:12px}summary{cursor:pointer;font-size:.87rem}
    pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#c0d0e2;font-size:.8rem}
    </style><body><small>Drowse / X-Ray</small><h1>Model Nutrition &amp; Forensics Card</h1>""" + (
        f"<p>{html.escape(report.model_id)} · seed {html.escape(str(report.seed))}</p>"
        f"<main>{''.join(cards)}</main></body></html>"
    )
