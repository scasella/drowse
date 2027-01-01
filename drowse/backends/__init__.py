"""Backend interfaces. Importing this module never initializes an accelerator."""

from typing import TYPE_CHECKING, Any

from .errors import BackendError, BackendUnavailableError
from .protocol import BackendModelInfo, ModelBackend, StepOutput
from .mlx_backend import MLXBackend

if TYPE_CHECKING:
    from .torch_backend import TorchBackend
    from .modal_proxy import ModalProxy


def __getattr__(name: str) -> Any:
    if name == "TorchBackend":
        from .torch_backend import TorchBackend

        return TorchBackend
    if name == "ModalProxy":
        from .modal_proxy import ModalProxy

        return ModalProxy
    raise AttributeError(name)


__all__ = [
    "BackendError",
    "BackendUnavailableError",
    "BackendModelInfo",
    "ModelBackend",
    "StepOutput",
    "MLXBackend",
    "TorchBackend",
    "ModalProxy",
]
