from __future__ import annotations

import json
import zipfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
import torch

from drowse.errors import WhitenerError
from drowse.fit.platonic import export_anchored_pack, transfer_pack
from drowse.geometry.platonic import PortableAnchorBundle, extract_portable_anchors, transport_portable_pack
from drowse.geometry.procrustes import AlignmentError
from drowse.geometry.whitener import LayerWhitener
from drowse.session.session import DrowseSession
from drowse.store.archive import DrowseArchiveError, export_drowse_archive, extract_drowse_archive, load_portable_anchors
from drowse.store.manifold_authoring import create_discover_manifold_folder
from tests.support.sessions import baseline_corpus, drowse_home
from tests.support.tiny_models import byte_tokenizer, tiny_model

pytestmark = pytest.mark.usefixtures("isolated_home")


def author_mood(namespace: str = "local", calm: str = "A quiet afternoon.") -> Path:
    return create_discover_manifold_folder(
        namespace,
        "mood",
        "test",
        fit_mode="pca",
        node_corpora={"calm": baseline_corpus(calm), "angry": baseline_corpus("I'm furious!")},
        hyperparams={"max_dim": 1},
    )


def fit_mood(host: Any) -> None:
    host.fit(author_mood())


def test_archive_round_trip(tiny_session: Any, tmp_path: Path) -> None:
    fit_mood(tiny_session)
    plain = export_drowse_archive("local", "mood", output=tmp_path / "plain.drowse")
    with zipfile.ZipFile(plain) as z:
        assert json.loads(z.read("pack.json"))["format_version"] == 1
    assert extract_drowse_archive(plain, tmp_path / "plain").portable_anchors is None
    bundle = extract_portable_anchors(tiny_session, "local/mood")
    path = export_drowse_archive("local", "mood", output=tmp_path, portable_anchors=bundle)
    with zipfile.ZipFile(path) as z:
        assert json.loads(z.read("pack.json"))["format_version"] == 2
        assert z.getinfo("anchors/projections.safetensors").file_size < 250_000
    loaded = extract_drowse_archive(path, tmp_path / "portable").portable_anchors
    assert loaded is not None and loaded.prompt_ids == bundle.prompt_ids
    assert loaded.cross_covariance_spectra == bundle.cross_covariance_spectra
    for i, rows in loaded.projections.items():
        assert torch.equal(rows, bundle.projections[i])
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("anchors/../escape", b"bad")
    with pytest.raises(DrowseArchiveError, match="canonical"):
        extract_drowse_archive(path, tmp_path / "unsafe")


@pytest.mark.parametrize("version", [1, 2])
def test_rejects_nested_anchors(tmp_path: Path, version: int) -> None:
    author_mood()
    bundle = _small_bundle() if version == 2 else None
    path = export_drowse_archive("local", "mood", output=tmp_path, portable_anchors=bundle)
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("manifolds/local/mood/anchors/manifest.json", "{}")
    with pytest.raises(DrowseArchiveError, match="top-level"):
        extract_drowse_archive(path, tmp_path / "nested")


def _small_bundle() -> PortableAnchorBundle:
    return PortableAnchorBundle(
        "source", 1, tuple(f"prompt {i}" for i in range(8)), {0: torch.ones(8, 1)},
        cross_covariance_spectra={0: [1.0]},
    )


@pytest.mark.parametrize(("member", "limit"), [("manifest.json", 1024 * 1024), ("projections.safetensors", 249_999)])
def test_anchor_size_limits(tmp_path: Path, member: str, limit: int) -> None:
    author_mood()
    path = export_drowse_archive("local", "mood", output=tmp_path, portable_anchors=_small_bundle())
    with zipfile.ZipFile(path) as z:
        files = {name: z.read(name) for name in z.namelist()}
    name = f"anchors/{member}"
    files[name] = b" " * (limit + 1)
    for spoof in (False, True):
        with zipfile.ZipFile(path, "w") as z:
            for filename, data in files.items():
                z.writestr(filename, data)
            if spoof:
                # Understate the stored size in the central directory.
                z.getinfo(name).file_size = limit
        with pytest.raises(DrowseArchiveError, match="inconsistent sizes" if spoof else "oversized"):
            extract_drowse_archive(path, tmp_path / f"oversized-{spoof}")


@pytest.mark.parametrize("spectra", [{"00": [1.0]}, {"0": [True]}])
def test_rejects_invalid_spectra(tmp_path: Path, spectra: dict[str, list[float]]) -> None:
    author_mood()
    path = export_drowse_archive("local", "mood", output=tmp_path, portable_anchors=_small_bundle())
    folder = extract_drowse_archive(path, tmp_path / "pack").manifold
    manifest = folder / "anchors/manifest.json"
    meta = json.loads(manifest.read_bytes())
    meta["cross_covariance"]["source_singular_values"] = spectra
    manifest.write_text(json.dumps(meta))
    with pytest.raises(DrowseArchiveError, match="invalid portable anchors"):
        load_portable_anchors(folder)


@pytest.mark.parametrize("fault", ["feature_space", "empty", "width", "nonfinite"])
def test_bad_anchor_source(tiny_session: Any, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    manifold = tiny_session.fit(author_mood())
    monkeypatch.setattr(tiny_session, "portable_manifold", lambda key: manifold)
    if fault == "feature_space":
        manifold.feature_space = "sae-test"
    elif fault == "empty":
        manifold.layers = {}
    elif fault == "width":
        sub = manifold.layers[manifold.layer_indices[0]]
        sub.read = sub.read[:, :-1]
    else:
        capture = tiny_session.anchor_rows

        def nonfinite(prompts: list[str], layers: list[int]) -> dict[int, torch.Tensor]:
            return {i: rows * torch.nan for i, rows in capture(prompts, layers).items()}

        monkeypatch.setattr(tiny_session, "anchor_rows", nonfinite)
    with pytest.raises(AlignmentError) as exc:
        extract_portable_anchors(tiny_session, "local/mood")
    assert exc.value.user_message()[0] == 422


def test_single_layer_anchors() -> None:
    with DrowseSession(tiny_model(num_layers=1), byte_tokenizer(), probes=[]) as session:
        session.fit(author_mood(), layers=[0])
        bundle = extract_portable_anchors(session, "local/mood")
        assert bundle.depths == {0: 0.0}
        report = transport_portable_pack(session, bundle, n_nulls=2)
        assert list(report.frames) == [0] and report.frames[0].source_layer == 0


def test_rotation_and_holdout() -> None:
    g = torch.Generator().manual_seed(5)
    x = torch.randn(240, 12, generator=g)
    q = torch.linalg.qr(torch.randn(12, 12, generator=g)).Q
    # Include scale anisotropy, so an ordinary orthogonal basis cannot pass.
    scale = torch.linspace(0.3, 3, 12)
    rows = (x @ q + 0.01 * torch.randn(x.shape, generator=g)) * scale
    neutral = torch.randn(1200, 12, generator=g) * scale
    metric = LayerWhitener.from_neutral_activations({3: neutral}, {3: torch.zeros(12)})
    prompts = tuple(f"prompt {i}" for i in range(len(x)))
    bundle = PortableAnchorBundle("source", 2, prompts, {1: x[:, :3].contiguous()})

    class Host:
        model_id = "target"
        layers = range(4)
        whitener: LayerWhitener | None = metric

        def verification_scope(self) -> Any:
            return nullcontext()

        def anchor_rows(self, prompts: Any, layers: Any) -> dict[int, torch.Tensor]:
            assert tuple(prompts) == bundle.prompts and list(layers) == [3]
            return {3: rows}

    host = Host()
    report = transport_portable_pack(host, bundle)
    assert report.reality_score > 0.85 and report.spearman > 0.85 and report.sign_agreement > 0.85
    assert report.p_value == 0.01 and report.verdict == "UNIVERSAL_CONCEPT"
    frame = report.frames[3]
    torch.testing.assert_close(metric.subspace_gram(3, frame.basis), torch.eye(3), atol=1e-4, rtol=0)
    torch.testing.assert_close(frame.read @ frame.basis.T, torch.eye(3), atol=1e-4, rtol=0)
    assert not set(report.train_indices) & set(report.held_out_indices)
    assert sorted(report.train_indices + report.held_out_indices) == list(range(len(x)))
    # Only touch the held-out rows. The fit must be identical and the score must flip.
    rows[report.held_out_indices] *= -1
    inverted = transport_portable_pack(host, bundle)
    assert torch.equal(frame.basis, inverted.frames[3].basis)
    assert inverted.reality_score == pytest.approx(-report.reality_score)
    rows = rows[torch.randperm(len(rows), generator=g)]
    shuffled = transport_portable_pack(host, bundle)
    assert shuffled.p_value > 0.05 and shuffled.verdict == "MODEL_SPECIFIC_QUIRK"
    host.whitener = None
    with pytest.raises(WhitenerError):
        transport_portable_pack(host, bundle)


def test_two_sessions(tmp_path: Path) -> None:
    with DrowseSession(tiny_model(model_id="test/source"), byte_tokenizer(), probes=[]) as source:
        fit_mood(source)
        path = export_anchored_pack(source, "mood", tmp_path)
    model = tiny_model(num_layers=2, hidden_size=48, model_id="test/target")
    with drowse_home(tmp_path / "fresh"), DrowseSession(model, byte_tokenizer(), probes=[]) as target:
        report = transfer_pack(target, path, n_nulls=9, save=True)
        installed = transfer_pack(target, "local/mood", n_nulls=9)
        assert installed["reality_score"] == report["reality_score"]
        moved = target.registry.ensure_manifold_loaded(report["saved_variant"])
        assert set(moved.layers) <= {0, 1}
        assert all(sub.basis.shape[1] == 48 for sub in moved.layers.values())
        assert 0 < report["p_value"] <= 1
