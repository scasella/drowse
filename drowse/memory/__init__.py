"""Session-scoped memory experiments and persistent register state."""

from drowse.errors import MemorySurgeryError
from drowse.memory.lineage import CacheLineageKey, rope_batch_row_canary, verify_cold_replay_parity
from drowse.memory.register_sidecar import RegisterSidecar, RegisterState
from drowse.memory.transplant import StateTransplantSpec, run_state_transplant

__all__ = [
    "CacheLineageKey",
    "MemorySurgeryError",
    "RegisterSidecar",
    "RegisterState",
    "StateTransplantSpec",
    "rope_batch_row_canary",
    "run_state_transplant",
    "verify_cold_replay_parity",
]
