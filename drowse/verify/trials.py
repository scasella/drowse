"""Remember every null test, so a reported p-value can account for the rest.

Each test appends one line to ``models/<model>/trials.jsonl``. The correction
covers every recorded test that shares this one's target or its metric: trying
many concepts on one metric, or many metrics, doses and seeds on one concept,
all raise the bar. Prompts are kept only as a digest.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from drowse.base.atomic import artifact_lock
from drowse.base.paths import model_dir
from drowse.verify.errors import VerifyError


@dataclass(frozen=True)
class Trial:
    time: str
    selector: str
    metric: str
    alpha: float
    seed: int
    layers: list[int]
    n_nulls: int
    lift: float
    p_value: float

    @property
    def hypothesis(self) -> tuple[Any, ...]:
        """Everything but precision: a rerun with more nulls is the same test."""
        return self.selector, self.metric, self.alpha, self.seed, tuple(self.layers)


@dataclass(frozen=True)
class Family:
    """``adjusted_p`` is Holm's. ``nulls_needed`` lets the strictest step reach ``level``."""

    size: int
    adjusted_p: float
    level: float
    survives: bool
    nulls_needed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def metric_digest(scorer: Callable[..., Any]) -> str:
    """Identify a scorer by its settings, or a plain callable by its name."""
    scorer = inspect.unwrap(scorer)
    if is_dataclass(scorer) and not isinstance(scorer, type):
        body = json.dumps(asdict(scorer), sort_keys=True, default=str)
        name = type(scorer).__qualname__
    else:
        body, name = getattr(scorer, "__module__", ""), getattr(scorer, "__qualname__", type(scorer).__qualname__)
    return f"{name}:{hashlib.sha256(f'{name}{body}'.encode()).hexdigest()[:12]}"


def trials_path(model_id: str) -> Path:
    return model_dir(model_id) / "trials.jsonl"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_trial(model_id: str, trial: Trial) -> None:
    path = trials_path(model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_lock(path), path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(asdict(trial)) + "\n")
        out.flush()
        os.fsync(out.fileno())


def load_trials(model_id: str) -> list[Trial]:
    """Every distinct hypothesis, each at its most precise run, oldest first.

    An unreadable line is an error. Skipping it would quietly shrink the family.
    """
    path = trials_path(model_id)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    names = [f.name for f in fields(Trial)]
    best: dict[tuple[Any, ...], Trial] = {}
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            trial = Trial(**{name: row[name] for name in names})
            key = trial.hypothesis
            previous = best.get(key)
        except (ValueError, KeyError, TypeError) as exc:
            raise VerifyError(f"{path}:{number} is not a recorded trial") from exc
        if previous is None or trial.n_nulls >= previous.n_nulls:
            best[key] = trial
    return list(best.values())


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in input order."""
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def family_of(trial: Trial, trials: Iterable[Trial], *, level: float = 0.05) -> Family:
    """Correct one trial for every recorded trial with its selector or its metric."""
    related = [
        t for t in trials
        if t.hypothesis != trial.hypothesis and (t.selector == trial.selector or t.metric == trial.metric)
    ]
    adjusted = holm([trial.p_value, *(t.p_value for t in related)])[0]
    size = 1 + len(related)
    return Family(
        size, adjusted, level, trial.lift > 0 and adjusted <= level, math.ceil(round(size / level, 9)) - 1,
    )
