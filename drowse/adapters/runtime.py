"""Session-owned, composable forward overlays. Only configuration changes touch hooks."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Unpack
from weakref import WeakKeyDictionary

import torch
from typing_extensions import TypedDict

from drowse.adapters.errors import AdapterError, AdapterNotFoundError
from drowse.adapters.loader import Adapter, Factors, Site, bind_targets, load_adapter
from drowse.base.exclusive import ExclusiveGuard

_BUSY = "Cannot change adapters while a model operation is in flight"


class MountChanges(TypedDict, total=False):
    scale: float
    enabled: bool
    layers: tuple[int, ...] | None
    sites: tuple[str, ...] | None
    positions: tuple[int, ...] | None


class AdapterInfo(TypedDict):
    name: str
    sha256: str
    format: str
    enabled: bool
    scale: float
    layers: list[int] | None
    sites: list[str] | None
    positions: list[int] | None
    available_layers: list[int]
    available_sites: list[str]


# _install skips reinstallation only when the same Mount instances are still live.
@dataclass(frozen=True, eq=False)
class Mount:
    adapter: Adapter
    targets: dict[Site, torch.nn.Module]
    scale: float = 1.0
    enabled: bool = True
    layers: tuple[int, ...] | None = None
    sites: tuple[str, ...] | None = None
    positions: tuple[int, ...] | None = None
    excluded: tuple[int, ...] = ()

    def selected(self) -> dict[Site, Factors]:
        return {
            key: pair
            for key, pair in self.adapter.factors.items()
            if (self.layers is None or key[0] in self.layers) and (self.sites is None or key[1] in self.sites)
        }

    def info(self) -> AdapterInfo:
        return AdapterInfo(
            name=self.adapter.name,
            sha256=self.adapter.sha256,
            format=self.adapter.format,
            scale=self.scale,
            enabled=self.enabled,
            layers=None if self.layers is None else list(self.layers),
            sites=None if self.sites is None else list(self.sites),
            positions=None if self.positions is None else list(self.positions),
            available_layers=sorted({k[0] for k in self.targets}),
            available_sites=sorted({k[1] for k in self.targets}),
        )

    def checked(self) -> Mount:
        info = self.info()
        if type(self.enabled) is not bool or type(self.scale) not in (float, int) or not math.isfinite(self.scale):
            raise AdapterError("Expected a finite scale and boolean enabled flag")
        if self.positions is not None and any(type(p) is not int or p < 0 for p in self.positions):
            raise AdapterError("Expected nonnegative token indices")
        if (
            self.layers is not None
            and (
                any(type(layer) is not int for layer in self.layers)
                or not set(self.layers).issubset(info["available_layers"])
            )
            or self.sites is not None
            and not set(self.sites).issubset(info["available_sites"])
            or not self.selected()
        ):
            raise AdapterError("Layer/site filter does not match adapter projections")
        return self


class LoRAHook:
    """One low-rank overlay. Factors stay resident after the first output cast."""

    def __init__(self, factors: Factors, mount: Mount) -> None:
        self.a, self.b = factors.a, factors.b
        self.scale = factors.scale * mount.scale
        self.positions = mount.positions
        self.excluded = mount.excluded
        self.offset: int | torch.Tensor = 0
        self.ids: torch.Tensor | None = None

    def __call__(self, module: torch.nn.Module, args: tuple[Any, ...], y: torch.Tensor) -> torch.Tensor:
        x = args[0]
        if self.a.dtype != y.dtype or self.a.device != y.device or self.b.dtype != y.dtype:
            self.a, self.b = self.a.to(y), self.b.to(y)
        delta = (x.to(y) @ self.a.T) @ self.b.T
        if self.positions is not None or self.excluded:
            ids = self.ids
            if ids is None:
                ids = torch.arange(x.shape[-2], device=y.device) + self.offset
            elif ids.device != y.device:
                ids = ids.to(y.device)
            mask = torch.full_like(ids, self.positions is None, dtype=torch.bool)
            for pos in self.positions or ():
                mask |= ids == pos
            for pos in self.excluded:
                mask &= ids != pos
            delta = delta.masked_fill(~mask.unsqueeze(-1), 0)
        return y + delta * self.scale


class AdapterManager:
    """Own the loaded CPU cartridges and a reversible selection of live projections."""

    def __init__(self, model: torch.nn.Module, *, exclusive: ExclusiveGuard, invalidate: Callable[[], None]) -> None:
        self.model: torch.nn.Module = getattr(model, "_orig_mod", model)
        self._exclusive = exclusive
        self._invalidate = invalidate
        self._loaded: dict[str, Mount] = {}
        self._live: tuple[Mount, ...] = ()
        self._handles = ExitStack()
        # Keyed by the CPU factors. Dropping the cartridge also releases its device copy.
        self._resident: WeakKeyDictionary[Factors, Factors] = WeakKeyDictionary()
        self._temporary = False

    @property
    def active(self) -> bool:
        return bool(self._live)

    def lineage(self) -> list[dict[str, Any]]:
        """Return live mounts in order, including excluded positions for cache identity."""
        return [dict(entry.info(), excluded=entry.excluded) for entry in self._live]

    def receipt(self) -> list[AdapterInfo]:
        """Return ordered live adapter identities and settings for witness replay."""
        return [entry.info() for entry in self._live]

    def list(self) -> list[AdapterInfo]:
        return [entry.info() for entry in self._loaded.values()]

    def get(self, name: str) -> Mount:
        try:
            return self._loaded[name]
        except KeyError:
            raise AdapterNotFoundError(f"Adapter {name!r} is not loaded") from None

    def bind(self, adapter: Adapter) -> dict[Site, torch.nn.Module]:
        return bind_targets(self.model, adapter)

    def load(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        mlx_scale: float | None = None,
        root: str | Path | None = None,
        scale: float = 1.0,
        enabled: bool = True,
        layers: tuple[int, ...] | None = None,
        sites: tuple[str, ...] | None = None,
        positions: tuple[int, ...] | None = None,
    ) -> AdapterInfo:
        """Bind a uniquely named adapter and activate it when enabled with nonzero scale."""
        adapter = load_adapter(path, name=name, mlx_scale=mlx_scale, root=root)
        if not re.fullmatch(r"[\w.-]+", adapter.name) or adapter.name in {".", ".."}:
            raise AdapterError("Use a simple adapter name with letters, digits, dots, underscores or hyphens")
        with self._exclusive(_BUSY, phase_msg=_BUSY):
            if adapter.name in self._loaded:
                raise AdapterError(f"Adapter {adapter.name!r} already loaded")
            mount = Mount(
                adapter, self.bind(adapter), scale, enabled, layers, sites, positions
            ).checked()
            self._commit({**self._loaded, adapter.name: mount})
            return mount.info()

    def update(self, name: str, **changes: Unpack[MountChanges]) -> AdapterInfo:
        """Validate and apply changes to scale, enabled state or layer, site and position filters."""
        with self._exclusive(_BUSY, phase_msg=_BUSY):
            if changes.keys() - {"scale", "enabled", "layers", "sites", "positions"}:
                raise AdapterError("Unknown adapter option")
            mount = replace(self.get(name), **changes).checked()
            self._commit({**self._loaded, name: mount})
            return mount.info()

    def unload(self, name: str) -> AdapterInfo:
        """Remove a loaded adapter from the session and return its previous settings."""
        with self._exclusive(_BUSY, phase_msg=_BUSY):
            mount = self.get(name)
            self._commit({k: v for k, v in self._loaded.items() if k != name})
            return mount.info()

    def close(self) -> None:
        # Teardown must also work while unwinding a temporary selection.
        self._temporary = False
        self._handles.close()
        self._live = ()
        self._loaded.clear()
        self._resident.clear()

    def _commit(self, loaded: dict[str, Mount]) -> None:
        if self._temporary:
            raise AdapterError("Cannot edit the mounted set during an adapter comparison")
        live = tuple(m for m in loaded.values() if m.enabled and m.scale != 0)
        self._install(live)
        self._loaded = loaded

    def _stage(self, module: torch.nn.Module, pair: Factors) -> Factors:
        resident = self._resident.get(pair)
        if resident is None:
            weight: torch.Tensor = getattr(module, "weight")
            dtype = weight.dtype if weight.is_floating_point() else getattr(module, "compute_dtype", None)
            dtype = dtype or torch.float32

            # Do this once at mount, before entering the decode loop. A temporary
            # projection can be fp64 even when the device has no double support.
            def upload(t: torch.Tensor) -> torch.Tensor:
                return t.to(dtype=dtype).to(device=weight.device, non_blocking=True)

            resident = Factors(upload(pair.a), upload(pair.b), pair.scale)
            self._resident[pair] = resident
        return resident

    def _install(self, live: tuple[Mount, ...]) -> None:
        if live == self._live:
            return
        with ExitStack() as stack:
            gated: list[LoRAHook] = []
            for mount in live:
                for key, factors in mount.selected().items():
                    module = mount.targets[key]
                    hook = LoRAHook(self._stage(module, factors), mount)
                    stack.callback(module.register_forward_hook(hook).remove)
                    if mount.positions is not None or mount.excluded:
                        gated.append(hook)
            if gated:

                def locate(module: Any, args: Any, kwargs: dict[str, Any]) -> None:
                    # DynamicCache exposes the prefix length before this forward appends to it.
                    ids = kwargs.get("position_ids")
                    past = kwargs.get("cache", kwargs.get("past_key_values"))
                    offset = 0
                    if ids is None and past:
                        offset = past.get_seq_length() if hasattr(past, "get_seq_length") else past[0][0].shape[-2]
                    for hook in gated:
                        hook.offset = offset
                        hook.ids = ids

                stack.callback(self.model.register_forward_pre_hook(locate, with_kwargs=True).remove)
            self._handles.close()
            self._handles = stack.pop_all()
            self._live = live
            self._invalidate()

    @contextmanager
    def use(self, selection: Sequence[str | Mount]) -> Iterator[None]:
        """Run only the selected mounts, temporarily enabling even disabled adapters.

        An empty selection runs the base model. Persistent edits are blocked
        until the previous selection is restored on exit.
        """
        with self._exclusive(_BUSY, phase_msg=_BUSY):
            previous, outer = self._live, self._temporary
            live = tuple(self.get(m) if isinstance(m, str) else m for m in selection)
            if len({m.adapter.name for m in live}) != len(live):
                raise AdapterError("Select distinct adapters")
            self._install(tuple(m if m.enabled else replace(m, enabled=True) for m in live))
            self._temporary = True
            try:
                yield
            finally:
                if self._temporary:  # close() discards the entire stack of selections.
                    self._temporary = outer
                    self._install(previous)
