import base64
import json
from pathlib import Path
from typing import Any

from drowse import SamplingConfig
from drowse.witness.bundle import sha256
from tests.support.sessions import register_vectors

BASE = "/drowse/v1/witness/"


def test_ticket_and_replay(tiny_session: Any, app_client: Any, isolated_home: Path) -> None:
    session = tiny_session
    register_vectors(session, "signal")
    session.generate("hi", sampling=SamplingConfig(max_tokens=3, seed=22, logprobs=0), steering=".1 signal")
    before = session.tree.to_dict(include_tokens=True)
    client = app_client(session, api_key="proposer")
    client.headers["authorization"] = "Bearer proposer"
    assert client.post(BASE + "seal", json={"expected_revision": -1}).status_code == 409
    seal = client.post(BASE + "seal", json={})
    assert seal.status_code == 200, seal.text
    digest = seal.json()["bundle_sha256"]
    path = isolated_home / "witness" / seal.json()["filename"]
    assert sha256(path.read_bytes()) == digest
    ticket = client.post(BASE + "audit/open", json=dict(bundle_sha256=digest)).json()
    assert ticket["read_only"]
    assert client.post(BASE + "verify", json={"audit_id": "invalid"}).status_code == 403
    client.headers["authorization"] = "Bearer " + ticket["audit_id"]
    assert client.post(BASE + "seal", json={}).status_code == 403
    assert client.post(BASE + "xray", json={}).status_code == 403
    assert client.put("/drowse/v1/sessions/default/tree", json={}).status_code == 403
    assert client.post(BASE + "verify", json={}).json()["status"] == "PASS"
    replay = client.post(BASE + "replay", json={})
    assert replay.json()["exact_match_rate"] == 1, replay.text
    assert session.tree.to_dict(include_tokens=True) == before
    for verdict in ("VETOED", "APPROVED"):
        signature = client.post(
            BASE + "sign", json=dict(auditor_id="peer", model="reviewer", verdict=verdict, findings=[])
        )
        assert signature.status_code == 200, signature.text
        assert client.app.state.witness.authentic(signature.json())
    lines = path.with_name(digest + ".attestations.jsonl").read_text().splitlines()
    assert [json.loads(line)["verdict"] for line in lines] == ["VETOED", "APPROVED"]
    assert sha256(path.read_bytes()) == digest
    path.write_bytes(b"changed")
    assert client.post(BASE + "verify", json={}).status_code == 409


def test_download_and_uploaded_replay(tiny_session: Any, app_client: Any, isolated_home: Path) -> None:
    tiny_session.generate("Hi", sampling=SamplingConfig(max_tokens=2, seed=1))
    client = app_client(tiny_session, api_key="proposer")
    client.headers["authorization"] = "Bearer proposer"
    seal = client.post(BASE + "seal", json={}).json()
    digest = seal["bundle_sha256"]
    url = BASE + "bundles/" + digest
    download = client.get(url)
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/zip"
    assert download.headers["content-disposition"] == f'attachment; filename="{digest}.drowse-witness.zip"'
    assert download.headers["x-content-type-options"] == "nosniff"
    raw = download.content
    assert sha256(raw) == digest
    assert client.get(BASE + "bundles/bad").status_code == 400
    assert client.get(BASE + "bundles/" + "0" * 64).status_code == 400

    path = isolated_home / "witness" / seal["filename"]
    path.unlink()
    upload = BASE + "audit/upload"
    body = {"bundle_base64": base64.b64encode(raw).decode()}
    assert client.post(upload, json={"bundle_base64": "!"}).status_code == 400
    tampered = raw.replace(b'"format_version":1', b'"format_version":2')
    assert client.post(upload, json={"bundle_base64": base64.b64encode(tampered).decode()}).status_code == 400
    assert not client.app.state.witness._snapshots
    response = client.post(upload, json=body)
    assert response.status_code == 200, response.text
    ticket = response.json()
    assert ticket == dict(audit_id=ticket["audit_id"], bundle_sha256=digest, workspace_revision=None, read_only=True)
    assert not path.exists()
    assert client.get(url).status_code == 400
    client.headers["authorization"] = "Bearer " + ticket["audit_id"]
    assert client.get(url).status_code == 403
    assert client.post(upload, json=body).status_code == 403
    assert client.post(BASE + "verify", json={}).json()["status"] == "PASS"
    assert client.post(BASE + "replay", json={}).json()["exact_match_rate"] == 1


def test_xray_upload_with_failed_claim(tiny_session: Any, app_client: Any, isolated_home: Path) -> None:
    client = app_client(tiny_session)
    result = client.post(BASE + "xray", json={"max_tokens": 2}).json()
    claim = dict(id="count", metric="n_checks", op=">", threshold=7, claimed_value=7)
    seal = client.post(BASE + "seal", json={"result_id": result["result_id"], "claims": [claim]}).json()
    digest = seal["bundle_sha256"]
    ticket = client.post(BASE + "audit/open", json={"bundle_sha256": digest}).json()
    original = client.post(BASE + "replay", json={"audit_id": ticket["audit_id"]}).json()
    assert original["exact_match_rate"] == 1
    raw = client.get(BASE + "bundles/" + digest).content
    (isolated_home / "witness" / seal["filename"]).unlink()
    assert not client.app.state.witness.has_ticket(ticket["audit_id"])
    uploaded = client.post(BASE + "audit/upload", json={"bundle_base64": base64.b64encode(raw).decode()}).json()
    body = {"audit_id": uploaded["audit_id"]}
    assert client.post(BASE + "verify", json=body).json()["status"] == "FAIL_CLAIM"
    assert client.post(BASE + "replay", json=body).json() == original


def test_revision(tiny_session: Any, app_client: Any) -> None:
    client = app_client(tiny_session)
    assert client.post(BASE + "audit/open", json={}).status_code == 400
    assert client.post(BASE + "xray", json={"checks": ["unknown"]}).status_code == 400
    tiny_session.generate("Hi", sampling=SamplingConfig(max_tokens=1, seed=1))
    ticket = client.post(BASE + "audit/open", json={"workspace_revision": tiny_session.tree.rev}).json()
    body = {"audit_id": ticket["audit_id"]}
    assert client.post(BASE + "verify", json=body).status_code == 200
    tiny_session.tree.reset()
    assert client.post(BASE + "verify", json=body).status_code == 409


def test_experiment_seal(tiny_session: Any, app_client: Any, isolated_home: Path) -> None:
    register_vectors(tiny_session, "signal")
    client = app_client(tiny_session)
    for url, body in [
        (BASE + "xray", dict(checks=["numeric_canaries"])),
        (
            "/drowse/v1/verify/envelope",
            dict(selector="signal", alphas=[0.1], prompts=["Hi"], max_tokens=2, capture=True),
        ),
        (
            "/drowse/v1/verify/null-test",
            dict(selector="signal", n_nulls=1, positive="a", negative="b", prompts=["Hi"], capture=True),
        ),
        (
            "/drowse/v1/verify/counterbalanced",
            dict(items=[dict(authoritative_value="a", foil_value="b", dest_x="x", dest_y="y")], capture=True),
        ),
    ]:
        run = client.post(url, json=body)
        assert run.status_code == 200, run.text
        seal = client.post(BASE + "seal", json={"result_id": run.json()["result_id"]}).json()
        ticket = client.post(BASE + "audit/open", json={"bundle_sha256": seal["bundle_sha256"]}).json()
        assert client.post(BASE + "verify", json={"audit_id": ticket["audit_id"]}).json()["status"] == "PASS"


def test_unknown_bearer_precedes_validation_and_lock(tiny_session: Any, app_client: Any, monkeypatch: Any) -> None:
    from drowse.server import witness_routes

    def unexpected_lock(app: Any) -> None:
        raise AssertionError("Unknown ticket reached the session lock")

    monkeypatch.setattr(witness_routes, "session_lock", unexpected_lock)
    client = app_client(tiny_session, api_key="proposer")
    client.headers["authorization"] = "Bearer drowse_audit_v1fake"
    for action in ("sign", "verify", "replay"):
        for payload in ({"unknown": True}, {}):
            response = client.post(BASE + action, json=payload)
            assert response.status_code == 403
            assert response.json()["detail"] == "Unknown or expired audit ticket"


def test_invalid_signature_and_nonfinite_capture(tmp_path: Path) -> None:
    import pytest

    from drowse.witness import Evidence, WitnessError
    from drowse.witness.audit import AuditStore

    store = AuditStore(tmp_path)
    assert not store.authentic({"signature": 1})
    assert not store.authentic({"signature": "Ω"})
    with pytest.raises(WitnessError):
        store.retain(Evidence("custom", [dict(item_id="item", score=float("nan"))]))
