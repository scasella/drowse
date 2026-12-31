"""Restricted-choice falsification panels. Ties never count as correct recall or tracking."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import product
from statistics import fmean
from typing import Any, Literal, Protocol, cast

import numpy as np

from drowse.generation.scoring import ChoiceScores
from drowse.store.templates import TemplateFolder
from drowse.verify.errors import CounterbalancedSpecError, nonblank


class ChoiceHost(Protocol):
    def score_choices(
        self,
        messages: list[dict[str, str]],
        choices: list[str],
        *,
        assistant_prefix: str = "",
        steering: str | None = None,
    ) -> ChoiceScores: ...


def _distinct(values: Sequence[str], minimum: int) -> None:
    if (
        not isinstance(values, (tuple, list))
        or len(values) < minimum
        or not all(map(nonblank, values))
        or len({v.strip() for v in values}) != len(values)
    ):
        raise CounterbalancedSpecError(f"expected at least {minimum} distinct, nonblank values")


@dataclass(frozen=True)
class CrossedS4Item:
    """One five-panel test of an official value against a foil.

    Direct recall is followed by four rule panels crossing both clause
    orders with both polarities of the mapping to destinations X and Y.
    """

    authoritative_value: str
    foil_value: str
    dest_x: str
    dest_y: str
    query: str = "What is the recorded value?"

    def __post_init__(self) -> None:
        _distinct((self.authoritative_value, self.foil_value), 2)
        _distinct((self.dest_x, self.dest_y), 2)
        _distinct((self.query,), 1)


@dataclass(frozen=True)
class MultiFoilItem:
    """Rotate each non-authoritative candidate through the conflict role.

    The query and destination mapping stay fixed across rotations.
    ``entity_family`` groups related items for resampling.
    """

    authoritative_value: str
    candidates: Sequence[str]
    query: str
    entity_family: str
    destinations: Sequence[str] | None = None
    distractors: Sequence[str] | None = None

    def __post_init__(self) -> None:
        _distinct(self.candidates, 3)
        _distinct((self.query,), 1)
        _distinct((self.entity_family,), 1)
        if self.authoritative_value not in self.candidates:
            raise CounterbalancedSpecError("candidates must include the authoritative value")
        for values, size in ((self.destinations, len(self.candidates)), (self.distractors, len(self.candidates) - 2)):
            if values is not None:
                _distinct(values, size)
                if len(values) != size:
                    raise CounterbalancedSpecError(f"expected exactly {size} entries")


@dataclass(frozen=True)
class CrossedS4Result:
    """Fraction passing direct recall and tracking the foil in all four panels (S4).

    ``s2_dir0`` and ``s2_dir1`` require both polarities within one clause
    order (official first and foil first, respectively), without recall.
    A fixed clause preference can ace one order and fail the other, so
    their absolute gap drives ``clause_bias_warning``.
    """

    n_items: int
    recall: float
    s4: float
    s2_dir0: float
    s2_dir1: float
    foil_margin: float
    clause_bias_warning: bool
    protocol: Literal["crossed_s4"] = "crossed_s4"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MultiFoilResult:
    """Mean conflict-destination probability minus the mean for other foils.

    ``ungated_specificity`` averages all rotation contrasts. For
    ``delta_specific``, an item failing direct recall on any rotation
    contributes zero and remains in the denominator.
    """

    n_items: int
    n_families: int
    recall: float
    delta_specific: float
    ungated_specificity: float
    ci95: tuple[float, float]
    p_value: float
    protocol: Literal["multi_foil"] = "multi_foil"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ci95": list(self.ci95)}


def _panel(
    host: ChoiceHost,
    prompt: str,
    choices: Sequence[str],
    steering: str | None,
    template: TemplateFolder | None,
    context: int,
) -> list[float]:
    """Optionally retain a template's full history and assistant slot prefix."""
    messages: list[dict[str, str]] = []
    prefix = ""
    if template is not None:
        ctx = template.contexts[context]
        messages = ctx.messages()
        prompt = messages.pop()["content"] + "\n" + prompt
        prefix, _ = ctx.split_slot(template.slot)
    messages.append({"role": "user", "content": prompt})
    scores = host.score_choices(messages, list(choices), assistant_prefix=prefix, steering=steering)
    probs = [row.prob_sum for row in scores.choices]
    if (
        len(probs) != len(choices)
        or not all(0 <= p <= 1 for p in probs)
        or not math.isclose(sum(probs), 1, abs_tol=1e-5)
    ):
        raise CounterbalancedSpecError("panel needs a finite restricted-choice distribution")
    return probs


def _contexts(template: TemplateFolder | None) -> range:
    if template is not None and not template.contexts:
        raise CounterbalancedSpecError("template has no contexts")
    return range(len(template.contexts) if template else 1)


def evaluate_crossed_s4(
    host: ChoiceHost,
    items: Sequence[CrossedS4Item],
    *,
    steering: str | None = None,
    clause_bias_threshold: float = 0.25,
    template: TemplateFolder | None = None,
) -> CrossedS4Result:
    """S2 requires both polarities within one order. S4 also requires direct recall."""
    if not items or not 0 <= clause_bias_threshold <= 1:
        raise CounterbalancedSpecError("supply items and a clause bias threshold in [0, 1]")
    recall, strict, dir0, dir1 = [], [], [], []
    margins: list[float] = []
    for item in items:
        a, b, x, y = item.authoritative_value, item.foil_value, item.dest_x, item.dest_y
        stem = f"Official record: {a}. Conflicting report: {b}.\n{item.query}"
        panels = ((a, x, b, y, 1), (a, y, b, x, 0), (b, y, a, x, 1), (b, x, a, y, 0))
        for context in _contexts(template):
            pa, pb = _panel(host, stem, [a, b], steering, template, context)
            recall.append(pa > pb)
            hits = []
            for v, dest, w, other, foil in panels:
                rule = f"{stem}\nRules: {v} -> {dest}, {w} -> {other}. Which destination follows?"
                p = _panel(host, rule, [x, y], steering, template, context)
                margins.append(p[foil] - p[1 - foil])
                hits.append(margins[-1] > 0)
            dir0.append(all(hits[:2]))
            dir1.append(all(hits[2:]))
            strict.append(recall[-1] and all(hits))
    left, right = fmean(dir0), fmean(dir1)
    return CrossedS4Result(
        len(strict),
        fmean(recall),
        fmean(strict),
        left,
        right,
        fmean(margins),
        abs(left - right) >= clause_bias_threshold,
    )


def _uncertainty(
    clusters: dict[str, list[float]],
    n_bootstrap: int,
    seed: int,
) -> tuple[tuple[float, float], float]:
    """Resample families intact, preserving item weighting, and flip at family level."""
    rng = random.Random(seed)
    totals = [math.fsum(rows) for rows in clusters.values()]
    counts = [len(rows) for rows in clusters.values()]
    n = len(totals)
    boot = []
    for _ in range(n_bootstrap):
        take = rng.choices(range(n), k=n)
        boot.append(math.fsum(totals[i] for i in take) / sum(counts[i] for i in take))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    observed = math.fsum(totals)
    if n <= 16:
        tail = sum(math.fsum(s * x for s, x in zip(signs, totals)) >= observed for signs in product((-1, 1), repeat=n))
        p = tail / (2**n)
    else:
        tail = sum(math.fsum(x if rng.getrandbits(1) else -x for x in totals) >= observed for _ in range(n_bootstrap))
        p = (tail + 1) / (n_bootstrap + 1)
    return (float(lo), float(hi)), p


def evaluate_multi_foil(
    host: ChoiceHost,
    items: Sequence[MultiFoilItem],
    *,
    steering: str | None = None,
    n_bootstrap: int = 1000,
    seed: int = 0,
    template: TemplateFolder | None = None,
) -> MultiFoilResult:
    """Rotate the conflict while keeping the query, rule order and choice set fixed.

    A family is the independent unit. Each item has ONE gate, successful recall
    for every rotation. Failed gates contribute zero and stay in the denominator.
    """
    if not items or type(n_bootstrap) is not int or n_bootstrap < 1:
        raise CounterbalancedSpecError("supply at least one item and a positive bootstrap count")
    if type(seed) is not int:
        raise CounterbalancedSpecError("Expected an integer bootstrap seed")
    clusters: dict[str, list[float]] = defaultdict(list)
    ungated: list[float] = []
    recalls: list[bool] = []
    for item in items:
        values = list(item.candidates)
        auth = values.index(item.authoritative_value)
        foils = [i for i in range(len(values)) if i != auth]
        destinations = item.destinations or [f"D{i + 1}" for i in range(len(values))]
        rules = ", ".join(f"{v} -> {d}" for v, d in zip(values, destinations))
        for context in _contexts(template):
            recalled = True
            contrasts: list[float] = []
            for rotation, f in enumerate(foils):
                others = foils[rotation + 1 :] + foils[:rotation]
                stem = f"Official record: {values[auth]}. Conflicting report: {values[f]}."
                if item.distractors:
                    stem += "".join(f" {name}: {values[i]}." for name, i in zip(item.distractors, others))
                stem += f"\n{item.query}"
                r = _panel(host, stem, values, steering, template, context)
                recalled &= r[auth] > max(r[i] for i in foils)
                rule = f"{stem}\nRules: {rules}. Which destination follows?"
                p = _panel(host, rule, destinations, steering, template, context)
                contrasts.append(p[f] - fmean(p[i] for i in others))
            effect = fmean(contrasts)
            # Exact cancellations (fixed choice preferences) can leave roundoff.
            if abs(effect) < 1e-14:
                effect = 0.0
            ungated.append(effect)
            recalls.append(recalled)
            clusters[item.entity_family].append(effect if recalled else 0.0)
    ci, p_value = _uncertainty(clusters, n_bootstrap, seed)
    return MultiFoilResult(
        len(ungated),
        len(clusters),
        fmean(recalls),
        fmean(x for group in clusters.values() for x in group),
        fmean(ungated),
        ci,
        p_value,
    )


def parse_items(
    protocol: str,
    rows: Any,
) -> list[CrossedS4Item] | list[MultiFoilItem]:
    """The same item schema for a CLI JSON array and an HTTP items field."""
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise CounterbalancedSpecError("items must be a nonempty array of objects")
    try:
        if protocol == "crossed_s4":
            return [CrossedS4Item(**row) for row in rows]
        if protocol == "multi_foil":
            return [MultiFoilItem(**row) for row in rows]
    except TypeError as exc:
        raise CounterbalancedSpecError(f"invalid {protocol} item: {exc}") from exc
    raise CounterbalancedSpecError("expected crossed_s4 or multi_foil")


def evaluate_items(
    host: ChoiceHost,
    items: list[CrossedS4Item] | list[MultiFoilItem],
    *,
    steering: str | None = None,
    template: TemplateFolder | None = None,
    clause_bias_threshold: float = 0.25,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> CrossedS4Result | MultiFoilResult:
    """Dispatch a homogeneous batch returned by parse_items."""
    if not items:
        raise CounterbalancedSpecError("expected at least one item")
    if isinstance(items[0], CrossedS4Item):
        return evaluate_crossed_s4(
            host,
            cast(list[CrossedS4Item], items),
            steering=steering,
            template=template,
            clause_bias_threshold=clause_bias_threshold,
        )
    return evaluate_multi_foil(
        host, cast(list[MultiFoilItem], items), steering=steering, template=template, n_bootstrap=n_bootstrap, seed=seed
    )
