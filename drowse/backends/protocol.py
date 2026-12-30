"""A forward returns backend-native arrays, with sequence on the penultimate axis."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from drowse import _core


@dataclass(frozen=True)
class BackendModelInfo:
    model_id: str
    n_layers: int
    d_model: int
    vocab_size: int
    quantized: bool
    weight_format: str
    memory_bytes: int


@dataclass(frozen=True)
class StepOutput:
    logits: Any
    kv_cache: Any
    residuals: dict[int, Any]


@runtime_checkable
class ModelBackend(Protocol):
    backend_name: str

    def model_info(self) -> BackendModelInfo: ...
    def install_program(self, program: _core.Program) -> None: ...
    def clear_program(self) -> None: ...
    def forward_step(
        self,
        input_ids: Any,
        *,
        kv_cache: Any = None,
        frame: Sequence[int] | None = None,
        capture_layers: Sequence[int] = (),
        adapters: Sequence[Any] = (),
    ) -> StepOutput: ...
    def prefix_cache_snapshot(self, kv_cache: Any) -> Any: ...
    def prefix_cache_restore(self, kv_cache: Any, snapshot: Any) -> Any: ...
    def health(self) -> dict[str, Any]: ...


def swap_used() -> int | None:
    """System-wide, so the delta can include changes from other applications."""
    import psutil

    try:
        return psutil.swap_memory().used
    except (OSError, psutil.Error, NotImplementedError):
        return None


def swap_delta_mb(start: int | None) -> float | None:
    now = swap_used()
    return None if start is None or now is None else (now - start) / 1e6
