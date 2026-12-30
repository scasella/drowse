import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file


def write_adapter(
    root: Path,
    *,
    mlx: bool = False,
    rank: int = 4,
    layers: tuple[int, ...] = (3,),
    seed: int = 42,
    width: int = 32,
    tail: bool = False,
    rslora: bool = False,
) -> Path:
    root.mkdir()
    gen = torch.Generator().manual_seed(seed)
    weights = {}
    for layer in layers:
        a = torch.randn(rank, width, generator=gen) * 0.1
        b = torch.randn(32, rank, generator=gen) * 0.1
        if tail:
            a = torch.eye(width)[1 : 1 + rank].clone()
        prefix = f"model.layers.{layer}.self_attn.o_proj"
        if mlx:
            weights[prefix + ".lora_a"] = a.T.contiguous()
            weights[prefix + ".lora_b"] = b.T.contiguous()
        else:
            prefix = "base_model.model." + prefix
            weights[prefix + ".lora_A.weight"] = a
            weights[prefix + ".lora_B.weight"] = b
    cfg = {"lora_parameters": {"scale": 1.5}} if mlx else {"r": rank, "lora_alpha": 6, "use_rslora": rslora}
    (root / "adapter_config.json").write_text(json.dumps(cfg))
    path = root / ("adapters.safetensors" if mlx else "adapter_model.safetensors")
    save_file(weights, str(path))
    return path if mlx else root


@pytest.fixture
def cartridge(tmp_path: Path) -> Path:
    return write_adapter(tmp_path / "alpha")
