"""Session-scoped memory experiments and persistent register state."""

from typing import TYPE_CHECKING, Any

from drowse.errors import MemorySurgeryError
from drowse.memory.lineage import CacheLineageKey, rope_batch_row_canary, verify_cold_replay_parity
from drowse.memory.register_sidecar import RegisterSidecar, RegisterState
from drowse.memory.register_v41 import RegisterV41Config, SymState

if TYPE_CHECKING:
    from drowse.memory.transplant import StateTransplantSpec, run_state_transplant

__all__ = [
    "CacheLineageKey",
    "MemorySurgeryError",
    "RegisterSidecar",
    "RegisterState",
    "RegisterV41Config",
    "SymState",
    "StateTransplantSpec",
    "rope_batch_row_canary",
    "run_state_transplant",
    "verify_cold_replay_parity",
]


def __getattr__(name: str) -> Any:
    if name in {"StateTransplantSpec", "run_state_transplant"}:
        from . import transplant

        return getattr(transplant, name)
    raise AttributeError(name)
