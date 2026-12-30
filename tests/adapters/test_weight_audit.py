import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from drowse.adapters import Factors, audit_adapters, load_adapter
from drowse.cli.main import main
from tests.adapters.conftest import write_adapter


def test_spectra_and_unequal_rank_cosines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = [write_adapter(tmp_path / str(r), rank=r, seed=r) for r in (4, 16)]
    loaded = [load_adapter(path) for path in paths]
    report = audit_adapters(loaded)
    dense = []
    for cartridge, item in zip(loaded, report["adapters"], strict=True):
        pair = cartridge.factors[3, "o_proj"]
        weight = pair.scale * pair.b.double() @ pair.a.double()
        dense.append(weight.flatten())
        s = torch.linalg.svdvals(weight)
        p = s.square() / s.square().sum()
        row = item["spectra"][0]
        assert abs(row["frobenius"] - float(weight.norm())) < 1e-6
        assert abs(row["effective_rank"] - math.exp(-float(torch.special.xlogy(p, p).sum()))) < 1e-6
        assert abs(row["top1_energy"] - float(p[0])) < 1e-6
        assert row["singular_values"] == pytest.approx(s[: pair.a.shape[0]].tolist(), abs=1e-6)
    expected = float(torch.cosine_similarity(*dense, dim=0))
    assert report["pairwise"][0]["cosine"] == pytest.approx(expected, abs=1e-6)
    assert report["pairwise"][0]["sites"][0]["cosine"] == pytest.approx(expected, abs=1e-6)
    main(["adapter", "audit", *map(str, paths), "-j"])
    assert json.loads(capsys.readouterr().out) == report


@pytest.mark.parametrize(("scale", "expected"), [(1.0, 1.0), (-1.0, -1.0), (0.0, None)])
def test_scaled_pair_cosines(cartridge: Path, scale: float, expected: float | None) -> None:
    left = load_adapter(cartridge)
    right = replace(left, name="scaled", factors={k: replace(v, scale=scale) for k, v in left.factors.items()})
    report = audit_adapters([left, right])
    pair = report["pairwise"][0]
    if expected is None:
        assert pair["cosine"] is None and pair["sites"][0]["cosine"] is None
        row = report["adapters"][1]["spectra"][0]
        assert row["frobenius"] == row["effective_rank"] == row["top1_energy"] == 0.0
    else:
        assert pair["cosine"] == pytest.approx(expected)
        assert pair["sites"][0]["cosine"] == pytest.approx(expected)


def test_disjoint_sites(cartridge: Path, tmp_path: Path) -> None:
    other = write_adapter(tmp_path / "other", layers=(1,))
    pair = audit_adapters([cartridge, other])["pairwise"][0]
    assert pair["sites"] == [] and pair["cosine"] == 0.0


def test_subnormal_energy_uses_singular_values(cartridge: Path) -> None:
    adapter = load_adapter(cartridge)
    # Individual squared singular values round differently from a scaled Gram product.
    factors = Factors(torch.eye(2), torch.diag(torch.tensor([2.0, 1.0])), 1e-161)
    report = audit_adapters([replace(adapter, factors={(3, "o_proj"): factors})])
    row = report["adapters"][0]["spectra"][0]
    sigma = torch.tensor(row["singular_values"], dtype=torch.float64)
    assert row["frobenius"] == float(torch.linalg.vector_norm(sigma)) > 0
    energy = sigma.square()
    assert row["top1_energy"] == float(energy[0] / energy.sum())
    assert math.isfinite(row["effective_rank"])

    # A nonzero singular value can also have zero representable energy.
    tiny = replace(factors, scale=1e-200)
    row = audit_adapters([replace(adapter, factors={(3, "o_proj"): tiny})])["adapters"][0]["spectra"][0]
    assert row["effective_rank"] == row["top1_energy"] == 0.0
