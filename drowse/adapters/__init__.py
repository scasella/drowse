"""Low-rank adapters and aligned diagnostics."""

from .audit import audit_adapters
from .collision import measure_nullspace_leakage, preview_collision_repair, scan_token_collisions
from .errors import AdapterError, AdapterIncompatibleError, AdapterNotFoundError
from .loader import Adapter, Factors, load_adapter
from .runtime import AdapterManager, LoRAHook

__all__ = [
    "audit_adapters",
    "measure_nullspace_leakage",
    "preview_collision_repair",
    "scan_token_collisions",
    "Adapter",
    "AdapterError",
    "AdapterIncompatibleError",
    "AdapterManager",
    "AdapterNotFoundError",
    "Factors",
    "LoRAHook",
    "load_adapter",
]
