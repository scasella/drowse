from __future__ import annotations

import json
import zipfile
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from drowse.errors import ManifoldExistsError, RequestError, WhitenerError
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
    assert bundle.n_direction_nulls == 24
    path = export_drowse_archive("local", "mood", output=tmp_path, portable_anchors=bundle)
    with zipfile.ZipFile(path) as z:
        assert json.loads(z.read("pack.json"))["format_version"] == 2
        assert z.getinfo("anchors/projections.safetensors").file_size < 250_000
    loaded = extract_drowse_archive(path, tmp_path / "portable").portable_anchors
    assert loaded is not None and loaded.prompt_ids == bundle.prompt_ids
    assert loaded.cross_covariance_spectra == bundle.cross_covariance_spectra
    for i, rows in loaded.projections.items():
        assert torch.equal(rows, bundle.projections[i])
        assert torch.equal(loaded.direction_null_projections[i], bundle.direction_null_projections[i])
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
    assert report.direction_null_scores == [] and report.direction_p_value is report.excess_reality_score is None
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
        with pytest.raises(ManifoldExistsError):
            transfer_pack(target, path, n_nulls=9, save=True)
        replaced = transfer_pack(target, path, n_nulls=9, save=True, force=True)
        assert replaced["saved_variant"] == report["saved_variant"]
        installed = transfer_pack(target, "local/mood", n_nulls=9)
        assert installed["reality_score"] == report["reality_score"]
        moved = target.registry.ensure_manifold_loaded(report["saved_variant"])
        assert set(moved.layers) <= {0, 1}
        assert all(sub.basis.shape[1] == 48 for sub in moved.layers.values())
        assert 0 < report["p_value"] <= 1


def test_null_archive_validation_and_legacy(tmp_path: Path) -> None:
    from safetensors.torch import save

    author_mood()
    path = export_drowse_archive("local", "mood", output=tmp_path, portable_anchors=_small_bundle())
    folder = extract_drowse_archive(path, tmp_path / "pack").manifold
    manifest = folder / "anchors/manifest.json"
    payload = folder / "anchors/projections.safetensors"
    meta = json.loads(manifest.read_bytes())
    assert meta.pop("n_direction_nulls") == 0
    manifest.write_text(json.dumps(meta))
    assert not load_portable_anchors(folder).direction_null_projections
    nulls = torch.ones(2, 8, 1)
    for count, tensors in [
        (2, {}), (0, {"null:0": nulls}), (1, {"null:0": nulls}), (True, {"null:0": nulls[:1]}),
        (2, {"null:00": nulls}), (2, {"null:-0": nulls}), (2, {"null:1": nulls}),
        (2, {"null:0": nulls, "null:1": nulls.clone()}), (2, {"null:0": nulls.double()}),
        (2, {"null:0": nulls * torch.inf}), (2, {"null:0": nulls[:, :, 0]}),
        (2, {"null:0": torch.ones(2, 8, 2)}), (2, {"null:0": torch.ones(2, 9, 1)}),
        (0, {"null:0": torch.empty(0, 8, 1)}),
    ]:
        manifest.write_text(json.dumps({**meta, "n_direction_nulls": count}))
        payload.write_bytes(save({"0": torch.ones(8, 1), **tensors}))
        with pytest.raises(DrowseArchiveError):
            load_portable_anchors(folder)


def test_null_budget_and_degenerate_span(monkeypatch: pytest.MonkeyPatch) -> None:
    from drowse.geometry import platonic
    from drowse.store.archive import _anchor_payloads

    g = torch.Generator().manual_seed(9)
    prompts = [f"anchor {i}" for i in range(512)]
    rows = {i: torch.randn(512, 8, generator=g) for i in range(4)}
    neutral = {i: values[:32] for i, values in rows.items()}
    metric = LayerWhitener.from_neutral_activations(neutral, {i: torch.zeros(8) for i in rows})
    sub = SimpleNamespace(basis=torch.eye(8), read=metric.apply_inv(0, torch.eye(8)))
    manifold = SimpleNamespace(layer_indices=list(rows), layers=dict.fromkeys(rows, sub), metadata={},
                               feature_space="raw", mahalanobis_share=dict.fromkeys(rows, 1.0))
    host: Any = SimpleNamespace(model_id="src", layers=range(4), whitener=metric, verification_scope=nullcontext,
                                portable_manifold=lambda _: manifold, anchor_rows=lambda *_: rows)

    def extract(**kwargs: Any) -> PortableAnchorBundle:
        return extract_portable_anchors(host, "probe", anchor_prompts=prompts, **kwargs)

    for kwargs in ({"null_seed": True}, {"null_seed": 2**63}, {"n_direction_nulls": -1}, {"n_direction_nulls": False}):
        with pytest.raises(RequestError):
            extract(**kwargs)
    bundle = extract()
    assert bundle.n_direction_nulls == 2
    assert len(_anchor_payloads(bundle)["projections"]) < 249_000
    assert bundle.projections.keys() == extract(n_direction_nulls=0).projections.keys() == rows.keys()
    assert torch.equal(bundle.direction_null_projections[1], extract().direction_null_projections[1])
    assert not torch.equal(bundle.direction_null_projections[1], extract(null_seed=2).direction_null_projections[1])
    broken = dict(bundle.direction_null_projections)
    broken[1] = broken[1][:1]
    with pytest.raises(AlignmentError):
        replace(bundle, direction_null_projections=broken).validate()
    monkeypatch.setattr(platonic, "_neutral_frame", lambda _, i: torch.eye(8, dtype=torch.double)[:7 if i == 2 else 8])
    assert extract().direction_null_projections == {}


def test_deep_model_keeps_highest_share_layers_with_resolvable_direction_test() -> None:
    from drowse.store.archive import _anchor_payloads

    g = torch.Generator().manual_seed(15)
    layers = range(72)
    prompts = [f"anchor {i}" for i in range(48)]
    rows = {i: torch.randn(48, 4, generator=g) for i in layers}
    metric = LayerWhitener.from_neutral_activations(rows, {i: torch.zeros(4) for i in layers})
    basis = torch.eye(4)[:1]
    manifold = SimpleNamespace(
        layer_indices=list(layers), feature_space="raw", metadata={},
        layers={i: SimpleNamespace(basis=basis, read=metric.apply_inv(i, basis)) for i in layers},
        mahalanobis_share={i: i / sum(layers) for i in layers},
    )
    host: Any = SimpleNamespace(model_id="src", layers=layers, whitener=metric, verification_scope=nullcontext,
                                portable_manifold=lambda _: manifold, anchor_rows=lambda *_: rows)
    bundle = extract_portable_anchors(host, "probe", anchor_prompts=prompts)
    assert bundle.n_direction_nulls >= 19
    assert len(_anchor_payloads(bundle)["projections"]) < 250_000
    assert set(bundle.projections) == set(range(12, 72))
    smaller = extract_portable_anchors(host, "probe", anchor_prompts=prompts, n_direction_nulls=8)
    assert smaller.n_direction_nulls == 8 and set(smaller.projections) == set(layers)


@pytest.mark.parametrize("seed", [1, 12])
def test_near_collinear_control_does_not_abort_transfer(seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    rows = torch.randn(96, 8, generator=g)
    metric = LayerWhitener.from_neutral_activations({0: rows}, {0: torch.zeros(8)})
    host: Any = SimpleNamespace(model_id="target", layers=[0], whitener=metric, verification_scope=nullcontext,
                                anchor_rows=lambda *_: {0: rows})
    eps = 1e-6
    unstable = torch.stack((rows[:, 0], rows[:, 0] + eps * rows[:, 1]), dim=1)
    stable = rows[:, 2:4]
    bundle = PortableAnchorBundle("src", 1, tuple(map(str, range(len(rows)))), {0: rows[:, :2]},
                                  direction_null_projections={0: torch.stack((unstable, stable))})
    report = transport_portable_pack(host, bundle)
    standalone = replace(bundle, projections={0: stable}, direction_null_projections={})
    assert report.direction_null_scores == [transport_portable_pack(host, standalone).pearson]
    with pytest.raises(AlignmentError) as exc:
        transport_portable_pack(host, replace(bundle, projections={0: unstable}))
    # Rounding the nearly singular Gram matrix to fp32 can trip Cholesky
    # or the subsequent orthonormality check, depending on the CPU.
    assert exc.value.user_message() in {
        (422, "Training anchors collapse at target L0"),
        (422, "Unstable target frame at L0"),
    }


def test_shared_prompt_geometry_is_insufficient() -> None:
    g = torch.Generator().manual_seed(37)
    x = torch.randn(384, 16, generator=g)
    rotation = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q
    # Both models share the prompt geometry, but only coordinate zero is nearly noiseless.
    noise = torch.randn(x.shape, generator=g) * 0.65
    noise[:, 0] *= 0.01
    target = (x + noise) @ rotation
    neutral = torch.randn(160, 16, generator=g)
    metric = LayerWhitener.from_neutral_activations({0: neutral}, {0: torch.zeros(16)})
    host: Any = SimpleNamespace(model_id="target", layers=[0], whitener=metric, verification_scope=nullcontext,
                                anchor_rows=lambda *_: {0: target})
    random = torch.nn.functional.normalize(torch.randn(25, 16, generator=g), dim=1)
    projections = (random @ x.T).unsqueeze(-1)
    bundle = PortableAnchorBundle("source", 1, tuple(map(str, range(len(x)))), {0: projections[0]},
                                  direction_null_projections={0: projections[1:]})
    arbitrary = transport_portable_pack(host, bundle)
    assert arbitrary.reality_score > 0.5 and arbitrary.p_value == 0.01
    assert arbitrary.direction_p_value is not None and arbitrary.direction_p_value > 0.05
    assert arbitrary.verdict == "MODEL_SPECIFIC_QUIRK"
    concept = transport_portable_pack(host, replace(bundle, projections={0: x[:, :1]}))
    assert concept.direction_null_scores == arbitrary.direction_null_scores
    assert len(concept.direction_null_scores) == 24
    assert concept.verdict == "UNIVERSAL_CONCEPT" and concept.p_value == 0.01
    assert concept.direction_p_value == 0.04
    assert concept.excess_reality_score == concept.reality_score - sum(concept.direction_null_scores) / 24 > 0
    json.dumps(concept.to_dict(), allow_nan=False)
    # Each control must reproduce a separate train-only fit on the same split.
    standalone = replace(bundle, projections={0: projections[1]}, direction_null_projections={})
    assert transport_portable_pack(host, standalone).pearson == concept.direction_null_scores[0]
    projections[1].zero_()
    assert transport_portable_pack(host, bundle).direction_null_scores == concept.direction_null_scores[1:]
    projections[2:].zero_()
    with pytest.raises(AlignmentError, match="controls collapsed"):
        transport_portable_pack(host, bundle)
