"""Load CPU factors in [rank, input], [output, rank] convention."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError, safe_open

from drowse.adapters.errors import AdapterError, AdapterIncompatibleError, AdapterNotFoundError, AdapterPathError
from drowse.base.integrity import canonical_json
from drowse.model.anatomy import proj_in, proj_out
from drowse.model.arch import get_layers

_TARGET = re.compile(r"(?:^|\.)(?:layers|h)\.(\d+)\.([\w.]+)$")
_FACTOR = re.compile(r"(.+)\.lora_(?:([AB])(?:\.\w+)?\.weight|([ab]))$")
Site = tuple[int, str]


@dataclass(frozen=True, eq=False)
class Factors:
    """LoRA update ``scale * (b @ a)`` with a [rank, d_in] and b [d_out, rank].

    The loader transposes both MLX matrices with ``.T`` to match PEFT layout.
    """

    a: torch.Tensor
    b: torch.Tensor
    scale: float


@dataclass(frozen=True, eq=False)
class Adapter:
    """Normalized factors and decoder-relative paths indexed by (layer, site).

    Sites usually use the projection's leaf name. GPT-2 keeps the local path
    to distinguish attn.c_proj from mlp.c_proj within the same layer.
    """

    name: str
    sha256: str
    format: str
    factors: dict[Site, Factors]
    paths: dict[Site, str]


def _pattern(config: dict[str, Any], field: str, module: str, default: Any) -> Any:
    for pattern, value in (config.get(field) or {}).items():
        if re.search(rf"(?:^|\.){pattern}$", module):
            return value
    return default


def _scale(config: dict[str, Any], module: str, rank: int, mlx: bool) -> float:
    if mlx:
        params = config.get("lora_parameters", config)
        scale = float(params["scale"])
    else:
        r = _pattern(config, "rank_pattern", module, config["r"])
        if r != rank:
            raise AdapterIncompatibleError(f"{module} has rank {rank}, expected {r}")
        alpha = float(_pattern(config, "alpha_pattern", module, config["lora_alpha"]))
        rs = config.get("use_rslora", config.get("rslora", False))
        scale = alpha / (math.sqrt(rank) if rs else rank)
    if not math.isfinite(scale):
        raise AdapterError("Adapter scale must be finite")
    return scale


def _adapter_files(path: str | Path, root: str | Path | None) -> tuple[Path, Path, Path]:
    def contained(candidate: Path) -> Path:
        if boundary is None:
            return candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(boundary):
            raise AdapterPathError("Adapter path outside DROWSE_ADAPTER_ROOT")
        return resolved

    try:
        boundary = Path(root).expanduser().resolve(strict=True) if root is not None else None
        if boundary is not None and (not root or not boundary.is_dir()):
            raise AdapterPathError("Invalid DROWSE_ADAPTER_ROOT")
        source = contained(Path(path).expanduser())
        if source.is_dir():
            folder = source
            file = contained(source / "adapter_model.safetensors")
            if not file.exists():
                file = contained(source / "adapters.safetensors")
        else:
            folder, file = source.parent, source
        return source, file, contained(folder / "adapter_config.json")
    except AdapterPathError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise AdapterPathError("Cannot resolve adapter path") from exc


def load_adapter(
    path: str | Path, *, name: str | None = None, mlx_scale: float | None = None, root: str | Path | None = None
) -> Adapter:
    """Read a PEFT directory or MLX file. Hash sorted, framed tensor records and canonical config."""
    source, file, sidecar = _adapter_files(path, root)
    if file.suffix != ".safetensors" or not file.is_file():
        raise AdapterNotFoundError("Adapter safetensors file not found")
    try:
        cfg = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
        if not isinstance(cfg, dict) or cfg.get("use_dora") or cfg.get("peft_type", "LORA") != "LORA":
            raise AdapterError("Expected a LoRA configuration")
        factors: dict[Site, Factors] = {}
        paths: dict[Site, str] = {}
        digest = hashlib.sha256()
        with safe_open(str(file), framework="pt", device="cpu") as tensors:
            keys = sorted(tensors.keys())
            if not keys:
                raise AdapterError("Empty adapter")
            mlx = keys[0].endswith((".lora_a", ".lora_b"))
            if mlx:
                metadata = tensors.metadata() or {}
                if mlx_scale is not None:
                    cfg = {**cfg, "lora_parameters": {**cfg.get("lora_parameters", {}), "scale": mlx_scale}}
                elif "scale" in metadata and "lora_parameters" not in cfg:
                    cfg.setdefault("scale", metadata["scale"])
                if "scale" not in cfg.get("lora_parameters", cfg):
                    raise AdapterError("MLX requires a direct scale in metadata, adapter_config.json or mlx_scale")
            elif mlx_scale is not None:
                raise AdapterError("mlx_scale applies only to MLX adapters")
            digest.update(canonical_json(cfg))
            pairs: dict[str, dict[str, torch.Tensor]] = {}
            for key in keys:
                match = _FACTOR.fullmatch(key)
                if match is None or bool(match[3]) != mlx:
                    raise AdapterIncompatibleError(f"Unsupported adapter tensor {key}")
                pair = pairs.setdefault(match[1], {})
                part = (match[2] or match[3]).lower()
                tensor = tensors.get_tensor(key)
                if (
                    part in pair
                    or tensor.ndim != 2
                    or tensor.numel() == 0
                    or not tensor.is_floating_point()
                    or not torch.isfinite(tensor).all()
                ):
                    raise AdapterIncompatibleError(f"Expected one finite floating matrix for {key}")
                digest.update(canonical_json([key, str(tensor.dtype), list(tensor.shape)]))
                digest.update(tensor.contiguous().view(torch.uint8).numpy())
                pair[part] = tensor.T if mlx else tensor
            for module, pair in pairs.items():
                target = _TARGET.search(module)
                if target is None or set(pair) != {"a", "b"}:
                    raise AdapterIncompatibleError(f"Expected paired decoder projections at {module}")
                layer, local = int(target[1]), target[2]
                # Both the attention and MLP outputs in GPT-2 are called c_proj.
                leaf = local.split(".")[-1]
                site = (layer, local if leaf == "c_proj" else leaf)
                a, b = pair["a"], pair["b"]
                if site in factors or a.shape[0] != b.shape[1]:
                    raise AdapterIncompatibleError(f"Ambiguous site or incompatible factors at {module}")
                factors[site] = Factors(a, b, _scale(cfg, module, a.shape[0], mlx))
                paths[site] = local
        return Adapter(
            name or (source.name if source.is_dir() else source.stem),
            digest.hexdigest(),
            "mlx" if mlx else "peft",
            factors,
            paths,
        )
    except AdapterError:
        raise
    except (OSError, SafetensorError, KeyError, TypeError, ValueError, AttributeError, OverflowError, re.error) as exc:
        raise AdapterError("Invalid adapter tensors or LoRA configuration") from exc


def bind_targets(model: Any, adapter: Adapter) -> dict[Site, torch.nn.Module]:
    """Resolve exact decoder-relative paths. Packed Linear layers expose logical widths."""
    layers = get_layers(model)
    targets: dict[Site, torch.nn.Module] = {}
    for key, pair in adapter.factors.items():
        layer, site = key
        path = adapter.paths[key]
        try:
            module = layers[layer].get_submodule(path)
        except (IndexError, AttributeError) as exc:
            raise AdapterIncompatibleError(f"Missing projection L{layer}.{path}") from exc
        if isinstance(module, torch.nn.Linear) and not module.weight.is_floating_point():
            widths = module.in_features, module.out_features
        elif isinstance(module, torch.nn.Linear) or type(module).__name__ == "Conv1D":
            widths = proj_in(module), proj_out(module)
        else:
            raise AdapterIncompatibleError(f"Unsupported projection L{layer}.{site}")
        if widths != (pair.a.shape[1], pair.b.shape[0]):
            raise AdapterIncompatibleError(f"L{layer}.{site} expects input/output widths {widths}")
        targets[key] = module
    return targets
