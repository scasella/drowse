"""Low-rank adapters and aligned diagnostics."""

from .audit import audit_adapters
from .collision import capture_adapter_subspace, measure_nullspace_leakage, preview_collision_repair, scan_token_collisions
from .errors import AdapterError, AdapterIncompatibleError, AdapterNotFoundError, AdapterPathError
from .loader import Adapter, Factors, load_adapter
from .runtime import AdapterManager, LoRAHook

__all__ = [
    "audit_adapters",
    "capture_adapter_subspace",
    "measure_nullspace_leakage",
    "preview_collision_repair",
    "scan_token_collisions",
    "Adapter",
    "AdapterError",
    "AdapterIncompatibleError",
    "AdapterManager",
    "AdapterNotFoundError",
    "AdapterPathError",
    "Factors",
    "LoRAHook",
    "load_adapter",
]
