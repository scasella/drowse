"""Control generation with reflex rules, measure divergence and backfill probe readings."""

from typing import TYPE_CHECKING, Any

from .divergence import DivergenceReport, divergence
from .errors import ReflexError
from .rules import ReflexSpec, generate_with_reflex

if TYPE_CHECKING:
    from .backfill import BackfillReport, backfill_probe_on_path


def __getattr__(name: str) -> Any:
    if name in {"BackfillReport", "backfill_probe_on_path"}:
        from . import backfill

        return getattr(backfill, name)
    raise AttributeError(name)


__all__ = [
    "BackfillReport",
    "DivergenceReport",
    "ReflexError",
    "ReflexSpec",
    "backfill_probe_on_path",
    "divergence",
    "generate_with_reflex",
]
