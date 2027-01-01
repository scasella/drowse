import math
from pathlib import Path
from typing import Any

import pytest
import torch

from drowse import SamplingConfig
from tests.adapters.conftest import write_adapter

ROOT = "/drowse/v1/adapters"


def test_text_diagnostics(tiny_session: Any, cartridge: Path, app_client: Any) -> None:
    client = app_client(tiny_session)
    tiny_session.adapters.load(cartridge)
    probes = {"protected_texts": ["abc", "def"], "texts": ["xyz"], "basis_rank": 2}
    body = {"adapter_name": "alpha", **probes}
    response = client.post(ROOT + "/leakage", json={**body, "heldout_texts": ["other"]})
    assert response.status_code == 200, response.text
    result = response.json()
    assert math.isfinite(result["output_kl"]) and math.isfinite(result["cascade_amplification"])
    assert result["sites"]
    for row in result["sites"]:
        assert all(math.isfinite(row[field]) for field in ("eps_basis", "eps_sample", "eps_functional"))
    fallback = client.post(ROOT + "/leakage", json=body).json()
    assert fallback == client.post(ROOT + "/leakage", json={**body, "heldout_texts": probes["texts"]}).json()
    assert fallback["sites"][0]["eps_sample"] != result["sites"][0]["eps_sample"]

    repair = {"adapter_new": "alpha", "mode": "input_nullspace", **probes}
    response = client.post(ROOT + "/collide", json=repair)
    assert response.status_code == 200, response.text
    preview = response.json()
    assert math.isfinite(preview["after_kl"]) and preview["after_kl"] >= 0
    assert preview["kl_reduction"] == pytest.approx(preview["total_kl"] - preview["after_kl"])
    assert -1 <= preview["retention_delta"] <= 1

    # Explicit matrices take precedence even when capture would reject the prompts.
    explicit = {"protected_basis_V": torch.eye(32).tolist(), "protected_texts": [""]}
    assert client.post(ROOT + "/collide", json={**repair, **explicit}).json()["after_kl"] < 1e-8
    matrices = {**body, **explicit, "heldout_activations_X": torch.eye(32).tolist()}
    assert client.post(ROOT + "/leakage", json=matrices).status_code == 200


def test_text_diagnostic_errors(
    tiny_session: Any, cartridge: Path, app_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = app_client(tiny_session)
    tiny_session.adapters.load(cartridge, enabled=False)
    body = {"adapter_name": "alpha"}
    missing = client.post(ROOT + "/leakage", json=body)
    assert missing.status_code == 400 and "Provide protected_basis_V" in missing.text
    monkeypatch.setitem(tiny_session.adapters.get("alpha").targets, (3, "o_proj"), torch.nn.Identity())
    unsupported = client.post(ROOT + "/leakage", json={**body, "protected_texts": ["abc"]})
    assert unsupported.status_code == 422 and "floating PyTorch" in unsupported.text


def test_routes(tiny_session: Any, cartridge: Path, app_client: Any, tmp_path: Path) -> None:
    client = app_client(tiny_session)
    assert client.get(ROOT).json() == {"adapters": []}
    bad = write_adapter(tmp_path / "bad", width=33)
    assert client.post(ROOT + "/load", json={"path": str(bad)}).status_code == 422
    info = client.post(ROOT + "/load", json={"path": str(cartridge)}).json()
    assert client.get(ROOT).json()["adapters"] == [info]
    assert client.patch(ROOT + "/alpha", json={"sites": ["bad"]}).status_code == 422
    assert client.patch(ROOT + "/alpha", json={"scale": 0.5, "enabled": False}).json()["scale"] == 0.5
    assert client.post(ROOT + "/audit", json={}).json()["adapters"][0]["sha256"] == info["sha256"]
    body = {"texts": ["Hello"], "adapter_new": "alpha"}
    assert client.post(ROOT + "/collide", json=body).json()["total_kl"] > 0
    assert (
        client.post(ROOT + "/collide", json={**body, "mode": "site_filter", "sites": ["o_proj"]}).json()["rescued"] == 0
    )
    leakage = {
        "adapter_name": "alpha",
        "protected_basis_V": torch.eye(32)[:, :1].tolist(),
        "heldout_activations_X": torch.eye(32)[:2].tolist(),
    }
    assert client.post(ROOT + "/leakage", json=leakage).json()["cascade_amplification"] == 1.0
    rev = tiny_session.tree.rev
    response = client.post(ROOT + "/compare", json={"prompt": "Hello", "adapter_new": "alpha", "max_tokens": 2})
    assert response.status_code == 200 and set(response.json()) == {"left", "right"}
    assert tiny_session.tree.rev == rev and not tiny_session.adapters.active
    assert client.delete(ROOT + "/alpha").status_code == 200
    assert client.delete(ROOT + "/alpha").status_code == 404
    assert client.post(ROOT + "/collide", json=body).status_code == 404


def test_audit_uses_locked_mounted_snapshot(
    tiny_session: Any, cartridge: Path, app_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = app_client(tiny_session)
    manager = tiny_session.adapters
    manager.load(cartridge)
    manager.load(cartridge, name="beta")
    get = manager.get

    def locked_get(name: str) -> Any:
        assert client.app.state.session_lock.locked()
        return get(name)

    monkeypatch.setattr(manager, "get", locked_get)
    audit = ROOT + "/audit"
    assert client.post(audit, json={"paths": [str(cartridge)]}).status_code == 400
    assert client.post(audit, json={"names": [str(cartridge)]}).status_code == 404
    result = client.post(audit, json={"names": ["beta"]}).json()
    assert [item["name"] for item in result["adapters"]] == ["beta"]


def test_http_load_root(
    tiny_session: Any, cartridge: Path, app_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    monkeypatch.setenv("DROWSE_ADAPTER_ROOT", str(root))
    client = app_client(tiny_session)
    link = root / "link"
    link.symlink_to(cartridge, target_is_directory=True)
    for path in (cartridge, root / ".." / "alpha", link):
        assert client.post(ROOT + "/load", json={"path": str(path)}).status_code == 403
    for filename in ("adapter_model.safetensors", "adapter_config.json"):
        folder = write_adapter(root / filename.split(".")[0])
        (folder / filename).unlink()
        (folder / filename).symlink_to(cartridge / filename)
        assert client.post(ROOT + "/load", json={"path": str(folder)}).status_code == 403
    assert tiny_session.adapters.list() == []
    allowed = write_adapter(root / "inside")
    assert client.post(ROOT + "/load", json={"path": str(allowed)}).status_code == 200


def test_audit_ticket_cannot_access_adapters(tiny_session: Any, cartridge: Path, app_client: Any) -> None:
    tiny_session.generate("Hi", sampling=SamplingConfig(max_tokens=1, seed=1))
    info = tiny_session.adapters.load(cartridge)
    client = app_client(tiny_session, api_key="proposer")
    client.headers["authorization"] = "Bearer proposer"
    base = "/drowse/v1/witness/"
    ticket = client.post(base + "audit/open", json={"workspace_revision": tiny_session.tree.rev}).json()
    assert ticket["audit_id"].startswith("drowse_audit_v1")
    client.headers["authorization"] = "Bearer " + ticket["audit_id"]
    assert client.post(base + "verify", json={}).status_code == 200
    assert client.get(ROOT).status_code == 403
    assert client.post(ROOT + "/load", json={"path": str(cartridge), "name": "beta"}).status_code == 403
    assert client.patch(ROOT + "/alpha", json={"scale": 2.0}).status_code == 403
    assert client.delete(ROOT + "/alpha").status_code == 403
    assert tiny_session.adapters.list() == [info]


def test_witness_keeps_adapter_identity(
    tiny_session: Any, cartridge: Path, app_client: Any, isolated_home: Path
) -> None:
    host = tiny_session
    host.adapters.load(cartridge, scale=4.0)
    host.generate("Hello", sampling=SamplingConfig(max_tokens=4, seed=101, logprobs=0))
    client = app_client(host)
    base = "/drowse/v1/witness/"
    seal = client.post(base + "seal", json={}).json()
    ticket = client.post(base + "audit/open", json={"bundle_sha256": seal["bundle_sha256"]}).json()
    request = {"audit_id": ticket["audit_id"]}
    host.adapters.update("alpha", enabled=False)
    replay = client.post(base + "replay", json=request)
    assert replay.json()["exact_match_rate"] == 1.0, replay.text
    assert not host.adapters.active
    host.adapters.update("alpha", scale=2.0)
    assert client.post(base + "replay", json=request).status_code == 409
    host.adapters.unload("alpha")
    assert client.post(base + "replay", json=request).status_code == 409


@pytest.mark.parametrize("adapters", [None, {}, "alpha", [1], [{}], [{"name": []}]])
def test_malformed_witness_adapters(tiny_session: Any, tmp_path: Path, adapters: Any) -> None:
    from drowse.witness import replay_witness_bundle, seal_witness_bundle
    from drowse.witness.errors import WitnessConflict

    path = seal_witness_bundle(
        tmp_path / "bad.zip", protocol="custom", receipts=[dict(item_id=1, score=2, adapters=adapters)]
    )
    with pytest.raises(WitnessConflict, match="adapter receipts"):
        replay_witness_bundle(tiny_session, path)
