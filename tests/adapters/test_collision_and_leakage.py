from pathlib import Path
from typing import Any

import pytest
import torch

from drowse.adapters import AdapterError, measure_nullspace_leakage, preview_collision_repair, scan_token_collisions
from tests.adapters.conftest import write_adapter
from tests.support.sessions import forward_logits


def test_wave24_unprojected_tail(tiny_session: Any, tmp_path: Path) -> None:
    host = tiny_session
    host.adapters.load(write_adapter(tmp_path / "tail", rank=1, tail=True, layers=(1, 3)))
    v = torch.eye(32)[:, :1]
    x = torch.eye(32)[:2]
    report = measure_nullspace_leakage(host, "tail", protected_basis_V=v, heldout_activations_X=x)
    for row in report["sites"]:
        assert row["eps_basis"] < 1e-7
        assert row["eps_sample"] > 0.25
        assert row["eps_sample"] == pytest.approx(2**-0.5)
        assert row["eps_functional"] > 0
    assert report["layer_kl"].keys() == {"1", "3"}
    assert report["cascade_amplification"] == pytest.approx(report["output_kl"] / sum(report["layer_kl"].values()))


def test_localized_flip_and_repair(tiny_session: Any, cartridge: Path) -> None:
    host = tiny_session
    host.adapters.load(cartridge, scale=250.0, positions=(4,))
    original = forward_logits(host, "alpha")
    report = scan_token_collisions(host, "1 + 2 = ?", adapter_new="alpha", top_k=1)
    assert report["top"][0]["position"] == 4
    assert report["flips"] == 1
    assert report["concentration"] == {"top_1pct": 1, "top_5pct": 1, "top_k": 1}
    assert report["top"][0]["js"] > 0
    preview = preview_collision_repair(
        host, "1 + 2 = ?", adapter_new="alpha", mode="mask_positions", collision_positions=[4]
    )
    assert preview.get("rescued") == 1 and preview.get("regressed") == 0
    assert preview.get("after_kl") == 0 and preview.get("kl_reduction") == report["total_kl"]
    for mode in ("input_nullspace", "shift_centroid"):
        repair = preview_collision_repair(
            host, "1 + 2 = ?", adapter_new="alpha", mode=mode, collision_positions=[4], protected_basis_V=torch.eye(32)
        )
        assert repair.get("after_kl", 1.0) < 1e-8
    with pytest.raises(AdapterError):
        preview_collision_repair(host, "alpha", adapter_new="alpha", mode="site_filter", sites=["bad"])
    assert torch.equal(original, forward_logits(host, "alpha"))


def test_composition(tiny_session: Any, cartridge: Path) -> None:
    m = tiny_session.adapters
    m.load(cartridge)
    m.load(cartridge, name="beta", enabled=False)
    scan = scan_token_collisions(tiny_session, ["a", "bc"], adapter_old="alpha", adapter_new="beta")
    assert scan["total_kl"] > 0
    assert [t["text_index"] for t in scan["tokens"]] == [0, 1, 1]
    direct = scan_token_collisions(tiny_session, "abc", adapter_old="alpha", adapter_new="beta", stack=False)
    assert direct["total_kl"] == 0
    assert [r["name"] for r in m.receipt()] == ["alpha"]


@torch.inference_mode()
def test_shift_centroid_uses_one_pooled_direction(tiny_session: Any, cartridge: Path) -> None:
    host = tiny_session
    host.adapters.load(cartridge, scale=25.0, positions=(0,), enabled=False)
    mount = host.adapters.get("alpha")
    pair = mount.adapter.factors[3, "o_proj"]
    target = mount.targets[3, "o_proj"]
    texts = ["a", "Zebra"]
    ids = [host.tokenizer(t, add_special_tokens=False, return_tensors="pt").input_ids for t in texts]
    writes = []

    # This fixture adapts just the last attention output. Its input is the
    # same with or without LoRA, so we can measure each write independently.
    def collect(module: Any, args: Any) -> None:
        writes.append(pair.b.double() @ (pair.a.double() @ args[0][0, 0].double()))

    with target.register_forward_pre_hook(collect):
        base = [host.model(input_ids=i, use_cache=False).logits[0, 0].double() for i in ids]
    direction = torch.stack(writes).mean(0)
    direction /= direction.norm()
    expected = []
    for i, logits, write in zip(ids, base, writes, strict=True):
        residual = write - direction * direction.dot(write)

        def inject(module: Any, args: Any, output: torch.Tensor) -> None:
            output[0, 0] += (residual * pair.scale * mount.scale).to(output)

        with target.register_forward_hook(inject):
            repaired = host.model(input_ids=i, use_cache=False).logits[0, 0].double()
        expected.append(float(logits.softmax(-1) @ (logits.log_softmax(-1) - repaired.log_softmax(-1))))

    report = preview_collision_repair(
        host, texts, adapter_new="alpha", mode="shift_centroid", collision_positions=[0]
    )
    # A separate rank-one projection for each lone flagged row would give zero KL on both.
    assert min(expected) > 1e-8
    assert [r["kl"] for r in report.get("after_tokens", []) if r["position"] == 0] == pytest.approx(
        expected, rel=1e-4, abs=1e-10
    )
    assert not host.adapters.active


def test_leakage_chunks_and_checks_last_slice(
    tiny_session: Any, cartridge: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drowse.adapters import collision

    tiny_session.adapters.load(cartridge)
    kl = collision._kl
    sizes = []

    def checked_kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        sizes.append(len(p))
        assert p.dtype == q.dtype == torch.float64
        return kl(p, q)

    def measure() -> Any:
        return measure_nullspace_leakage(
            tiny_session, "alpha", protected_basis_V=torch.eye(32)[:, :1],
            heldout_activations_X=torch.eye(32)[:2], texts="a" * 65,
        )

    monkeypatch.setattr(collision, "_kl", checked_kl)
    assert measure()["output_kl"] > 0
    assert sizes == [32, 32, 1] * 2

    def corrupt_last(module: Any, args: Any, output: Any) -> None:
        output.logits[0, -1, 0] = torch.nan

    with tiny_session.model.register_forward_hook(corrupt_last), pytest.raises(AdapterError, match="Non-finite"):
        measure()
