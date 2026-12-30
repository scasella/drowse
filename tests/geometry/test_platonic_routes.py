from pathlib import Path
from typing import Any

import pytest

from drowse import SamplingConfig
from drowse.base.paths import manifold_dir, tensor_filename
from drowse.server.platonic_routes import CircuitTransferRequest
from drowse.session.session import DrowseSession
from tests.geometry.test_platonic import author_mood, fit_mood
from tests.support.sessions import drowse_home
from tests.support.tiny_models import byte_tokenizer, tiny_model
from tests.units.test_circuit_transfer import ITEMS, PROBES

pytestmark = pytest.mark.usefixtures("isolated_home")


def test_audit_ticket_cannot_transfer(tiny_session: Any, app_client: Any) -> None:
    tiny_session.generate("Hi", sampling=SamplingConfig(max_tokens=1, seed=1))
    client = app_client(tiny_session, api_key="proposer")
    client.headers["authorization"] = "Bearer proposer"
    root = "/drowse/v1/"
    ticket = client.post(root + "witness/audit/open", json={"workspace_revision": tiny_session.tree.rev}).json()
    assert ticket["audit_id"].startswith("drowse_audit_v1")
    client.headers["authorization"] = "Bearer " + ticket["audit_id"]
    assert client.post(root + "witness/verify", json={}).status_code == 200
    for route in ("platonic/export-anchors", "platonic/transfer", "units/export-circuit", "units/transfer-circuit"):
        assert client.post(root + route, json={}).status_code == 403, route


def test_anchor_routes(tiny_session: Any, app_client: Any) -> None:
    fit_mood(tiny_session)
    client = app_client(tiny_session)
    root = "/drowse/v1/platonic/"
    output = client.post(root + "export-anchors", json={"name": "local/mood"})
    assert output.status_code == 200, output.text
    result = client.post(root + "transfer", json={"archive_base64": output.json()["archive_base64"], "n_nulls": 4})
    assert result.status_code == 200, result.text
    assert len(result.json()["null_scores"]) == 4
    assert client.post(root + "transfer", json={"archive_base64": "bad"}).status_code == 400
    for body in (
        {},
        {"name": "local/mood", "archive_base64": output.json()["archive_base64"]},
        {"name": "/tmp/mood.drowse"},
        {"name": "../mood.drowse"},
    ):
        assert client.post(root + "transfer", json=body).status_code == 400


@pytest.mark.parametrize(("namespace", "existing"), [
    ("default", "absent"), ("custom", "absent"), ("default", "matching"), ("custom", "conflict"),
    ("local", "matching"), ("local", "conflict"),
])
def test_save_archive(namespace: str, existing: str, app_client: Any, isolated_home: Path, tmp_path: Path) -> None:
    root = "/drowse/v1/platonic/"
    # Keep default/custom originals installed on the target. A local archive
    # comes from a different home so its source fit exists only in the upload.
    source_home = tmp_path / "source" if namespace == "local" else isolated_home
    with (
        drowse_home(source_home),
        DrowseSession(tiny_model(model_id="test/source"), byte_tokenizer(), probes=[]) as source,
    ):
        original = author_mood(namespace)
        source.fit(original)
        output = app_client(source).post(root + "export-anchors", json={"name": f"{namespace}/mood"})
        assert output.status_code == 200, output.text
        archive = output.json()["archive_base64"]
        source_fit = tensor_filename(source.model_id)

    def contents(folder: Path) -> dict[Path, bytes]:
        return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    before = contents(original)
    local = manifold_dir("local", "mood")
    if existing == "matching":
        author_mood()
    elif existing == "conflict":
        author_mood(calm="Unrelated corpus.")
    prior = contents(local)
    assert not (local / source_fit).exists()
    with DrowseSession(tiny_model(model_id="test/target", seed=1), byte_tokenizer(), probes=[]) as target:
        client = app_client(target)
        if namespace == "default":
            direct = client.post(root + "transfer", json={"name": "default/mood", "save": True})
            assert direct.status_code == 400 and "bundled" in direct.json()["detail"]
        result = client.post(root + "transfer", json={"archive_base64": archive, "n_nulls": 2, "save": True})
        assert contents(original) == before
        if existing == "conflict":
            assert result.status_code == 409, result.text
            assert "local/mood" in result.json()["detail"]
            assert contents(local) == prior
            return
        assert result.status_code == 200, result.text
        variant = result.json()["saved_variant"]
        assert variant.startswith("local/mood:from-")
        assert target.registry.ensure_manifold_loaded(variant).metadata["source_model_id"] == "test/source"
        if existing == "matching":
            assert not (local / source_fit).exists()
            assert all((local / p).read_bytes() == data for p, data in prior.items())
        else:
            assert (local / source_fit).exists()
            assert (local / "anchors/manifest.json").exists()


def test_circuit_routes(tiny_session: Any, app_client: Any) -> None:
    client = app_client(tiny_session)
    root = "/drowse/v1/units/"
    bad = client.post(root + "export-circuit", json={"units": ["L1/mlp1"], "probe_prompts": PROBES})
    assert bad.status_code == 422
    sig = client.post(root + "export-circuit", json={"units": ["L1/Q2", "L1/Q3"], "probe_prompts": PROBES})
    assert sig.status_code == 200, sig.text
    result = client.post(
        root + "transfer-circuit",
        json={
            "signature": sig.json(),
            "contrast_items": ITEMS,
            "n_null_circuits": 3,
        },
    )
    assert result.status_code == 200, result.text
    assert result.json()["matches"] == {"L1/Q2": "L1/Q2", "L1/Q3": "L1/Q3"}


def test_circuit_request_limits(tiny_session: Any, app_client: Any) -> None:
    client = app_client(tiny_session)
    root = "/drowse/v1/units/"
    sig = client.post(root + "export-circuit", json={"units": ["L0/Q0"], "probe_prompts": PROBES}).json()
    body = {"signature": sig, "contrast_items": ITEMS, "n_null_circuits": 1}
    # Check the exact budget without running thousands of forwards.
    CircuitTransferRequest.model_validate({**body, "n_null_circuits": 15, "contrast_items": ITEMS * 64})
    CircuitTransferRequest.model_validate({**body, "n_null_circuits": 99})
    for overrides in (
        {"n_null_circuits": 100},
        {"n_null_circuits": 16, "contrast_items": ITEMS * 64},
        {"signature": {**sig, "extra": 1}},
        {"signature": {**sig, "units": [{**sig["units"][0], "extra": 1}]}},
    ):
        response = client.post(root + "transfer-circuit", json={**body, **overrides})
        assert response.status_code == 400, response.text
