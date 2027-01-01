"""The only dependency boundary for MLX. No module-level Metal initialization."""

from importlib import import_module
from typing import Any

from ..errors import BackendUnavailableError


def core() -> Any:
    return import_module("mlx.core")


def dependencies() -> tuple[Any, Any, Any, Any]:
    try:
        return (
            core(),
            import_module("mlx_lm"),
            import_module("mlx_lm.models.cache"),
            import_module("mlx.utils").tree_flatten,
        )
    except (ImportError, OSError) as exc:
        raise BackendUnavailableError(
            "MLX requires Apple Silicon and the optional dependencies. Install with pip install 'drowse.ai[mlx]'"
        ) from exc
