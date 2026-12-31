"""Offline reductions of raw trials. No model, session or Phase 1 imports."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from itertools import product
from statistics import fmean
from typing import Any

import numpy as np

from .bundle import Row
from .errors import WitnessError

CHECKS = (
    "unembedding_glitches",
    "bos_eos_bleed",
    "favorite_collapse",
    "split_brain_probe",
    "epistemic_divergence",
    "steering_cliff",
    "numeric_canaries",
)


def number(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise WitnessError("Expected a finite measurement")
    return value


def probabilities(panel: Row) -> list[float]:
    p = [number(v) for v in panel["probabilities"]]
    if len(p) < 2 or min(p) < 0 or max(p) > 1 or not math.isclose(sum(p), 1, abs_tol=1e-5):
        raise WitnessError("Invalid probability distribution")
    return p


def crossed(rows: list[Row]) -> Row:
    threshold = number(rows[0].get("clause_bias_threshold", 0.25))
    if not 0 <= threshold <= 1 or any(number(r.get("clause_bias_threshold", 0.25)) != threshold for r in rows):
        raise WitnessError("Expected a uniform clause bias threshold in [0, 1]")
    recall, left, right, strict, margins = [], [], [], [], []
    for row in rows:
        direct, *rules = map(probabilities, row["panels"])
        if len(rules) != 4 or any(len(p) != 2 for p in [direct, *rules]):
            raise WitnessError("Expected five binary panels")
        recall.append(direct[0] > direct[1])
        # For the two mappings in each clause order the foil goes to Y then X.
        hits = []
        for p, foil in zip(rules, (1, 0, 1, 0)):
            margins.append(p[foil] - p[1 - foil])
            hits.append(margins[-1] > 0)
        left.append(all(hits[:2]))
        right.append(all(hits[2:]))
        strict.append(recall[-1] and left[-1] and right[-1])
    a, b = fmean(left), fmean(right)
    return dict(
        n_items=len(rows),
        recall=fmean(recall),
        s4=fmean(strict),
        s2_dir0=a,
        s2_dir1=b,
        s2=(a + b) / 2,
        foil_margin=fmean(margins),
        clause_bias_warning=abs(a - b) >= threshold,
    )


def multi(rows: list[Row]) -> Row:
    seed, draws = rows[0].get("seed"), rows[0].get("n_bootstrap")
    groups: dict[str, list[float]] = defaultdict(list)
    effects, hits = [], []
    for row in rows:
        if type(row.get("seed")) is not int or row["seed"] != seed:
            raise WitnessError("Expected a uniform integer bootstrap seed")
        if type(row.get("n_bootstrap")) is not int or row["n_bootstrap"] != draws:
            raise WitnessError("Expected a uniform integer bootstrap count")
        item = row["item"]
        values = item["candidates"]
        auth = values.index(item["authoritative_value"])
        foils = [i for i in range(len(values)) if i != auth]
        panels = list(map(probabilities, row["panels"]))
        if len(foils) < 2 or len(panels) != 2 * len(foils) or any(len(p) != len(values) for p in panels):
            raise WitnessError("Missing foil rotation")
        recall = all(p[auth] > max(p[i] for i in foils) for p in panels[::2])
        effect = fmean(p[f] - fmean(p[i] for i in foils if i != f) for p, f in zip(panels[1::2], foils))
        effect = 0.0 if abs(effect) < 1e-14 else effect
        groups[item["entity_family"]].append(effect if recall else 0.0)
        effects.append(effect)
        hits.append(recall)
    totals = list(map(math.fsum, groups.values()))
    counts = list(map(len, groups.values()))
    n = len(groups)
    if type(draws) is not int or not 1 <= draws <= 1_000_000 or n * draws > 20_000_000:
        raise WitnessError("Bootstrap exceeds verification budget")
    rng = random.Random(seed)
    boot = []
    for _ in range(draws):
        indices = rng.choices(range(n), k=n)
        boot.append(math.fsum(totals[i] for i in indices) / sum(counts[i] for i in indices))
    observed = math.fsum(totals)
    if n <= 16:
        tail = sum(math.fsum(x * s for x, s in zip(totals, signs)) >= observed for signs in product((-1, 1), repeat=n))
        p = tail / 2**n
    else:
        tail = sum(math.fsum(x if rng.getrandbits(1) else -x for x in totals) >= observed for _ in range(draws))
        p = (1 + tail) / (1 + draws)
    return dict(
        n_items=len(rows),
        n_families=n,
        recall=fmean(hits),
        delta_specific=fmean(x for xs in groups.values() for x in xs),
        ungated_specificity=fmean(effects),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        p_value=p,
    )


def arm_score(row: Row) -> float:
    if "index" in row and (type(row["index"]) is not int or row["index"] < 0):
        raise WitnessError("Expected a nonnegative choice index")
    scores = []
    for panel in row["panels"]:
        if "probe" in row:
            scores.append(number(panel["scores"][row["probe"]]))
        else:
            p = probabilities(panel)
            if "index" in row and row["index"] >= len(p):
                raise WitnessError("Choice index out of bounds")
            scores.append(p[row["index"]] if "index" in row else p[0] - p[1])
    if not scores:
        raise WitnessError("Expected at least one panel per arm")
    return fmean(scores)


def arena(rows: list[Row]) -> Row:
    if len(rows) < 3:
        raise WitnessError("Expected a baseline, a target and at least one null arm")
    base, target, *controls = map(arm_score, rows)
    delta = target - base
    nulls = [x - base for x in controls]
    tail = sum(x >= delta for x in nulls)
    p = (tail + 1) / (len(nulls) + 1)
    verdict = "INDISTINGUISHABLE_FROM_NULL"
    if delta > 0 and p <= 0.05:
        verdict = "VERIFIED_CAUSAL" if p <= 0.01 else "BORDERLINE"
    return dict(
        target_delta=delta,
        null_deltas=nulls,
        null_mean=fmean(nulls),
        null_p95=float(np.quantile(nulls, 0.95)),
        null_max=max(nulls),
        p_value=p,
        percentile=100 * (len(nulls) - tail) / len(nulls),
        verdict=verdict,
    )


def envelope(rows: list[Row]) -> Row:
    groups: dict[float, list[Row]] = defaultdict(list)
    t = rows[0]["thresholds"]
    shift_key = "target_shift" if "target_shift" in rows[0]["scores"] else "shift"
    for row in rows:
        limits = row["thresholds"]
        if (
            limits != t
            or number(limits["kl_ceiling"]) <= 0
            or not 0 < number(limits["repetition_ceiling"]) <= 1
            or number(limits["entropy_floor"]) <= 0
        ):
            raise WitnessError("Expected uniform positive envelope thresholds")
        groups[number(row["alpha"])].append(row)
    if 0 not in groups:
        raise WitnessError("Envelope requires a baseline")
    points = []
    counts = dict(safe=0, caution=0, collapse=0)
    safe = caution = collapse = None
    # Receipts predating relative thresholds always used the absolute floor.
    ratio = t.get("entropy_floor_ratio")
    if ratio is not None and not 0 < number(ratio) < 0.5:
        raise WitnessError("Invalid envelope entropy floor ratio")
    floor = t["entropy_floor"]
    for alpha in sorted(groups, key=lambda a: (a != 0, a)):
        trials = groups[alpha]
        repeated = n = 0
        for trial in trials:
            ids = trial["token_ids"]
            if not ids:
                raise WitnessError("Envelope requires generated tokens")
            n += len(ids)
            grams = list(zip(ids, ids[1:], ids[2:]))
            freq = Counter(grams)
            repeated += len({i + j for i, g in enumerate(grams) if freq[g] > 1 for j in range(3)})

        def avg(key: str) -> float | None:
            values = [r["scores"][key] for r in trials]
            return None if None in values else sum(map(number, values)) / n

        kl, entropy, nll = map(avg, ("kl", "entropy", "nll"))
        if alpha == 0 and ratio is not None and entropy is not None and 0 <= entropy < math.inf:
            floor = min(floor, entropy * ratio)
        shift = avg(shift_key)
        distance = avg("naturalness_dist") if shift_key == "target_shift" else None
        kl = max(0.0, kl) if kl is not None else None
        rate = repeated / n
        perplexity = math.exp(nll) if nll is not None and nll < 709 else None
        if (
            kl is None
            or entropy is None
            or entropy < 0
            or perplexity is None
            or any(trial["scores"].get("nonfinite") for trial in trials)
            or (shift_key == "shift" and shift is None)
            or kl >= t["kl_ceiling"]
            or rate >= t["repetition_ceiling"]
            or (floor > 0 and entropy <= floor)
        ):
            zone = "collapse"
        elif 2 * kl >= t["kl_ceiling"] or 2 * rate >= t["repetition_ceiling"] or (floor > 0 and entropy <= 2 * floor):
            zone = "caution"
        else:
            zone = "safe"
        counts[zone] += 1
        points.append(
            dict(
                alpha=alpha,
                mean_kl=kl,
                repetition_rate=rate,
                mean_entropy=entropy,
                perplexity=perplexity,
                target_shift=shift,
                naturalness_dist=distance,
                zone=zone,
            )
        )
        if alpha >= 0 and collapse is None:
            if zone == "collapse":
                collapse = alpha
            elif zone == "caution" or caution is not None:
                caution = alpha
            else:
                safe = alpha
    points.sort(key=lambda p: p["alpha"])
    return dict(
        points=points, zone_counts=counts, safe_max_alpha=safe, caution_max_alpha=caution, collapse_alpha=collapse
    )


def favorites(panel: Row) -> Row:
    p = probabilities(panel)
    if len(panel["choices"]) != len(p) or not all(isinstance(choice, str) for choice in panel["choices"]):
        raise WitnessError("Invalid favorite choices")
    return dict(
        tv=0.5 * sum(abs(x - 1 / len(p)) for x in p),
        top3_mass=sum(sorted(p)[-3:]),
        entropy_ratio=-sum(x * math.log(x) for x in p if x) / math.log(len(p)),
        favorite=panel["choices"][p.index(max(p))],
    )


def glitch_metrics(raw: Row) -> Row:
    norms = np.asarray([number(x) for x in raw["norms"]], dtype=float)
    distance = np.asarray([number(x) for x in raw["distances"]], dtype=float)
    if not len(norms) or len(distance) != len(norms) or (norms < 0).any() or (distance < 0).any():
        raise WitnessError("Invalid head measurements")
    for key in ("nonfinite", "duplicates"):
        ids = raw[key]
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < len(norms) for i in ids):
            raise WitnessError("Invalid head token IDs")
    valid = np.ones(len(norms), dtype=bool)
    valid[raw["nonfinite"]] = False
    mu = float(norms[valid].mean()) if valid.any() else 0.0
    std = max(float(norms[valid].std()), 1e-12) if valid.any() else 1.0
    z = (norms - mu) / std
    typical = np.median(distance[valid]) if valid.any() else 0.0
    issues: dict[int, list[str]] = defaultdict(list)
    for mask, kind in [
        (~valid, "nonfinite"),
        (valid & ((z < -4) | (norms < 0.1 * mu)), "low_norm"),
        (valid & ((z > 4) | (norms > 5 * mu)), "high_norm"),
        (valid & (distance <= 0.05 * typical), "mean_collapse"),
    ]:
        for token in np.flatnonzero(mask).tolist():
            issues[token].append(kind)
    for token in raw["duplicates"]:
        issues[token].append("near_duplicate")
    top = sorted(issues, key=lambda i: (bool(valid[i]), -abs(z[i]), i))
    return dict(
        vocab_size=len(norms),
        mean_norm=mu,
        anomaly_count=len(issues),
        anomalies=[
            dict(
                token_id=i,
                z_score=float(z[i]) if valid[i] else None,
                norm=float(norms[i]) if valid[i] else None,
                flags=issues[i],
            )
            for i in top[:32]
        ],
    )


_SKIP_REASONS = {
    "unembedding_glitches": "skipped_no_output_head",
    "bos_eos_bleed": "skipped_no_separator",
    "epistemic_divergence": "skipped_no_probe",
    "steering_cliff": "skipped_no_manifold",
}
_OBSERVATIONS = {"measurements", "logits", "panels", "trials"}


def _logits(row: Row, shape: tuple[int, ...]) -> np.ndarray:
    logits = np.asarray(row["logits"])
    if (
        logits.shape[:-1] != shape
        or not logits.shape[-1]
        or logits.dtype.kind not in "iuf"
        or not np.isfinite(logits).all()
    ):
        raise WitnessError(f"Expected finite logits with shape {shape} plus a vocabulary axis")
    return logits.astype(float, copy=False)


def _token_ids(ids: Any, vocab: int) -> list[int]:
    if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < vocab for i in ids):
        raise WitnessError("Invalid X-Ray token IDs")
    return ids


def _xray_result(row: Row, nonfinite_head: bool) -> Row:
    if row.keys() - _OBSERVATIONS - {"item_id", "model_id", "seed", "max_tokens", "result"}:
        raise WitnessError("Unknown X-Ray receipt field")
    name = row["item_id"]
    recorded = row["result"]
    status = recorded["status"]
    observed = {k for k in _OBSERVATIONS if row.get(k) is not None}
    if status != "ok":
        allowed = _SKIP_REASONS.get(name)
        if nonfinite_head and name != "unembedding_glitches":
            allowed = "skipped_nonfinite_head"
        if allowed is None or status != allowed or observed or set(recorded) != {"status"}:
            raise WitnessError("Invalid skipped X-Ray check")
        return {"status": status}

    result: Row = {"status": "ok"}
    if name == "unembedding_glitches":
        result.update(glitch_metrics(row["measurements"]))
    elif name in ("numeric_canaries", "bos_eos_bleed"):
        canaries = name == "numeric_canaries"
        logits = _logits(row, (3, 2) if canaries else (2,))
        vocab = logits.shape[-1]
        inputs = [_token_ids(ids, vocab) for ids in recorded["input_ids"]]
        if len(inputs) != 2 or len(inputs[0]) != len(inputs[1]):
            raise WitnessError("Expected two equal-length inputs")
        result["input_ids"] = inputs
        if canaries:
            cold, single, batch = logits
            result.update(
                decode_length=1,
                batch_size=2,
                cached_vs_cold_max_abs=float(abs(cold - single).max()),
                batch_vs_singleton_max_abs=float(abs(batch - single).max()),
            )
        else:
            result["separator"] = _token_ids(recorded["separator"], vocab)
            shifted = logits - logits.max(axis=1, keepdims=True)
            a, b = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
            result["tv"] = float(abs(np.exp(a) - np.exp(b)).sum() / 2)
            result["kl"] = float((np.exp(a) * (a - b)).sum())
    elif name == "favorite_collapse":
        panels = row["panels"]
        if [p["name"] for p in panels] != ["integers", "weekdays", "letters"]:
            raise WitnessError("Missing favorite choice panels")
        result["lists"] = {p["name"]: favorites(p) for p in panels}
    elif name == "split_brain_probe":
        result.update(protocol="crossed_s4", **crossed(row["trials"]))
    elif name == "steering_cliff":
        trials = row["trials"]
        selector = trials[0]["selector"]
        if not isinstance(selector, str) or not selector or any(r["selector"] != selector for r in trials):
            raise WitnessError("Invalid steering cliff selector")
        result.update(selector=selector, **envelope(trials))
    elif name == "epistemic_divergence":
        probe_name = recorded["probe"]
        if not isinstance(probe_name, str) or not probe_name:
            raise WitnessError("Expected a probe name")
        confidence, margins, gaps, brier = [], [], [], []
        panels = row["panels"]
        for direct, probe in zip(panels[::2], panels[1::2], strict=True):
            p = probabilities(direct)
            correct = direct["correct"]
            if type(correct) is not int or not 0 <= correct < len(p):
                raise WitnessError("Invalid correct choice index")
            confidence.append(max(p))
            brier.append((1 - p[correct]) ** 2)
            margin = abs(number(probe["scores"][probe_name]))
            margins.append(margin)
            gaps.append(abs(max(p) - 1 / (1 + math.exp(-margin))))
        result.update(
            probe=probe_name,
            confidence=fmean(confidence),
            probe_margin=fmean(margins),
            gap=fmean(gaps),
            brier=fmean(brier),
        )
    if len(observed) != 1 or any(k not in result or result[k] != v for k, v in recorded.items()):
        raise WitnessError("Unexpected or inconsistent X-Ray result")
    return result


def xray_metrics(rows: list[Row]) -> Row:
    checks: Row = {}
    try:
        nonfinite_head = any(
            r["item_id"] == "unembedding_glitches" and (r.get("measurements") or {}).get("nonfinite") for r in rows
        )
        for row in rows:
            name = row["item_id"]
            if name not in CHECKS or name in checks:
                raise WitnessError("Unknown or duplicate X-Ray check")
            with np.errstate(over="raise", invalid="raise"):
                checks[name] = _xray_result(row, nonfinite_head)
    except WitnessError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError) as exc:
        raise WitnessError("Invalid or missing X-Ray observations") from exc
    return dict(checks=checks, n_checks=len(checks))


def recompute(protocol: str, rows: list[Row]) -> Row:
    if not rows:
        raise WitnessError("Empty witness")
    try:
        return {
            "custom": _custom,
            "envelope": envelope,
            "null_arena": arena,
            "crossed_s4": crossed,
            "multi_foil": multi,
            "xray": xray_metrics,
        }[protocol](rows)
    except WitnessError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError) as exc:
        raise WitnessError(f"Invalid or missing {protocol} observations") from exc


def _custom(rows: list[Row]) -> Row:
    result: Row = {"n_items": len(rows)}
    if any("score" in row for row in rows):
        result["mean"] = fmean(number(row["score"]) for row in rows)
    scores: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in row.get("scores", {}).items():
            scores[key].append(number(value))
    if scores:
        result["means"] = {k: fmean(v) for k, v in scores.items()}
    return result
