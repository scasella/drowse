"""Portable verification and live forensics. Keep the offline entry points lightweight."""

from typing import TYPE_CHECKING, Any
from .audit import AuditTicket
from .bundle import Evidence, SplitLockbox, seal_witness_bundle
from .errors import AuditDenied, WitnessConflict, WitnessError
from .replay import ReplayReport, replay_witness_bundle
from .verifier import WitnessVerificationReport, verify_witness_bundle

__all__ = [
    "AuditDenied",
    "AuditTicket",
    "ModelXRayReport",
    "run_model_xray",
    "render_xray_html",
    "Evidence",
    "SplitLockbox",
    "WitnessConflict",
    "WitnessError",
    "WitnessVerificationReport",
    "ReplayReport",
    "seal_witness_bundle",
    "verify_witness_bundle",
    "replay_witness_bundle",
]

if TYPE_CHECKING:
    from .xray import ModelXRayReport, render_xray_html, run_model_xray


def __getattr__(name: str) -> Any:
    if name in {"ModelXRayReport", "run_model_xray", "render_xray_html"}:
        from . import xray

        return getattr(xray, name)
    raise AttributeError(name)
