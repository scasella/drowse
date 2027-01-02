import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from drowse import SamplingConfig
from drowse.cli.main import parse_args
from drowse.cli.verbs import memory
from tests.memory.test_register_sidecar import portable_state, trained_checkpoint


def test_memory_routes(tiny_session: Any, app_client: Any) -> None:
    client = app_client(tiny_session)
    root = "/drowse/v1/memory"
    baseline = client.get(root + "/status").json()
    assert len(baseline["lineage_key"]) == 64 and baseline["sidecar"] is None
    assert client.post(root + "/parity", json={"prompt_prefix": "hello", "suffix": " world"}).json()["top1_match"]
    data = dict(donor_input=[1, 2], recipient_input=[3, 4], decision_cue_token=5, max_new_tokens=2)
    result = client.post(root + "/transplant", json=data).json()
    assert result["query_position"] == 2 and result["arms"]["full_KV"]["max_abs_logit_diff"] <= 1e-4
    for opts in ({"component": "factorial"}, {"kv_heads": [99]}, {"layers": [-1]}, {"span": [0, 3]}):
        assert client.post(root + "/transplant", json=data | opts).status_code == 422
    sidecar = root + "/sidecar/"
    assert client.post(sidecar + "reset").status_code == 422
    attached = client.post(sidecar + "attach").json()
    assert attached["lineage_key"] != baseline["lineage_key"]
    empty = attached["sidecar"]
    assert empty["state_bytes"] == 16424
    tiny_session.sidecar.slots.fill_(1)
    export = client.post(sidecar + "export").json()
    assert len(base64.b64decode(export["safetensors_base64"])) > 16424
    assert client.post(sidecar + "reset").json()["sidecar"] == empty
    assert client.post(sidecar + "attach", json={"safetensors_base64": export["safetensors_base64"]}).json()[
        "sidecar"]["sha256"] == export["sha256"]
    assert client.post(sidecar + "attach", json={"safetensors_base64": "bad!"}).status_code == 422
    assert client.get(root + "/status").json()["sidecar"]["sha256"] == export["sha256"]


@pytest.mark.parametrize(("endpoint", "body"), [
    ("sidecar/attach", {"safetensors_base64": "🚀"}),
    ("parity", {"prompt_prefix": [10**30], "suffix": [2]}),
    ("transplant", {"donor_input": [1, 2], "recipient_input": [3, 10**30]}),
    ("transplant", {"donor_input": [1, 2], "recipient_input": [3, 4], "max_new_tokens": True}),
    ("transplant", {"donor_input": [1, 2], "recipient_input": [3, 4], "max_new_tokens": "1"}),
])
def test_invalid_memory_inputs(tiny_session: Any, app_client: Any, endpoint: str, body: dict[str, Any]) -> None:
    client = app_client(tiny_session)
    response = client.post("/drowse/v1/memory/" + endpoint, json=body)
    assert response.status_code in (400, 422), response.text


def test_valid_audit_ticket_is_denied_memory_access(tiny_session: Any, app_client: Any) -> None:
    tiny_session.generate("Hi", sampling=SamplingConfig(max_tokens=1, seed=1))
    client = app_client(tiny_session, api_key="proposer")
    client.headers["authorization"] = "Bearer proposer"
    witness = "/drowse/v1/witness/"
    ticket = client.post(witness + "audit/open", json={"workspace_revision": tiny_session.tree.rev}).json()
    assert ticket["audit_id"].startswith("drowse_audit_v1")
    client.headers["authorization"] = "Bearer " + ticket["audit_id"]
    assert client.post(witness + "verify", json={}).status_code == 200
    root = "/drowse/v1/memory/"
    assert client.get(root + "status").status_code == 403
    for endpoint in ("parity", "transplant", "sidecar/attach", "sidecar/import", "sidecar/detach", "sidecar/reset", "sidecar/export"):
        assert client.post(root + endpoint, json={}).status_code == 403
    assert tiny_session.sidecar is None


def test_memory_cli() -> None:
    assert parse_args(["memory", "sidecar", "load", "demo.safetensors"]).path == "demo.safetensors"
    assert parse_args(["memory", "transplant", "a", "b", "--kv-heads", "0", "2"]).kv_heads == [0, 2]


def test_checkpoint_attach_import_detach(tiny_session: Any, app_client: Any, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    client = app_client(tiny_session)
    root = "/drowse/v1/memory/sidecar/"
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    checkpoint = allowed / "trained.safetensors"
    data = trained_checkpoint()
    checkpoint.write_bytes(data)
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(data)
    link = allowed / "link.safetensors"
    link.symlink_to(outside)
    monkeypatch.setenv("DROWSE_SIDECAR_ROOT", str(allowed))
    monkeypatch.setenv("DROWSE_ADAPTER_ROOT", str(tmp_path))

    def post(action: str, **body: str) -> Any:
        return client.post(root + action, json=body)

    def encode(payload: bytes) -> str:
        return base64.b64encode(payload).decode()

    assert post("import", safetensors_base64="AQID").status_code == 422
    for path in (link, outside, allowed, allowed / "missing"):
        assert post("attach", checkpoint_path=str(path)).status_code == 422
    assert post("attach", checkpoint_path=str(checkpoint), checkpoint_base64=encode(data)).status_code == 422
    assert post("attach", checkpoint_base64="bad!").status_code == 422
    response = post("attach", checkpoint_path=str(checkpoint))
    assert response.status_code == 200, response.text
    empty = response.json()["sidecar"]
    assert empty["mode"] == "v41" and empty["state_bytes"] == 16428
    tiny_session.sidecar.ingest_tokens(tiny_session.model, torch.tensor([[1, 2, 3]]))
    exported = post("export").json()
    payload = base64.b64decode(exported["safetensors_base64"])
    tampered = bytearray(payload)
    tampered[-1] ^= 1
    assert post("detach").json()["sidecar"] is None
    assert post("attach", checkpoint_base64=encode(data)).json()["sidecar"] == empty
    for state in (payload, portable_state(payload)):
        assert post("reset").json()["sidecar"] == empty
        restored = post("import", safetensors_base64=encode(state)).json()["sidecar"]
        assert restored["sha256"] == exported["sha256"] and restored["n_chunks"] == 1
    previous = tiny_session.sidecar
    assert post("import", safetensors_base64=encode(bytes(tampered))).status_code == 422
    assert post("attach", checkpoint_base64=encode(trained_checkpoint(5)),
                safetensors_base64=encode(payload)).status_code == 422
    assert tiny_session.sidecar is previous and previous.telemetry() == restored
    assert post("attach", checkpoint_base64=encode(data), safetensors_base64=encode(payload)).json()["sidecar"] == restored
    monkeypatch.delenv("DROWSE_SIDECAR_ROOT")
    monkeypatch.setenv("DROWSE_ADAPTER_ROOT", str(allowed))
    assert post("attach", checkpoint_path=str(link)).status_code == 422
    monkeypatch.setenv("DROWSE_ADAPTER_ROOT", str(checkpoint))
    assert post("attach", checkpoint_path=str(checkpoint)).status_code == 422


def test_sidecar_http_refuses_mlx(tiny_session: Any, app_client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client = app_client(tiny_session)
    monkeypatch.setattr(tiny_session, "_forward_model", lambda: SimpleNamespace(backend="mlx", config=tiny_session.model.config))
    assert "PyTorch" in client.get("/drowse/v1/memory/status").json()["sidecar_unavailable"]
    for body in ({}, {"checkpoint_base64": base64.b64encode(trained_checkpoint()).decode()}):
        response = client.post("/drowse/v1/memory/sidecar/attach", json=body)
        assert response.status_code == 422 and "PyTorch" in response.json()["detail"]
    assert tiny_session.sidecar is None


@pytest.mark.parametrize("slots", [16, 32])
def test_open_saved_prototype_from_picker_or_path(
    tiny_session: Any, app_client: Any, slots: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DROWSE_SIDECAR_ROOT", str(tmp_path))
    sidecar = tiny_session.attach_sidecar(n_slots=slots)
    sidecar.slots[0, 0] = 0.5
    state = sidecar.export_state()
    encoded = base64.b64encode(state).decode()
    path = tmp_path / "memory.safetensors"
    path.write_bytes(state)
    tiny_session.detach_sidecar()
    client = app_client(tiny_session)
    prefix = "/drowse/v1/memory/sidecar/"
    for field, value in [("checkpoint_path", str(path)), ("checkpoint_base64", encoded),
                         ("safetensors_base64", encoded)]:
        response = client.post(prefix + "attach", json={field: value})
        assert response.status_code == 200, response.text
        assert response.json()["sidecar"] == sidecar.telemetry()
        assert response.json()["sidecar_unavailable"] is None
        assert client.post(prefix + "detach").status_code == 200
    previous = tiny_session.attach_sidecar()
    damaged = base64.b64encode(state[:-1] + bytes([state[-1] ^ 1])).decode()
    for invalid in ({"checkpoint_base64": damaged},
                    {"checkpoint_base64": encoded, "safetensors_base64": encoded},
                    {"n_slots": 48 - slots, "safetensors_base64": encoded}):
        assert client.post(prefix + "attach", json=invalid).status_code == 422
        assert tiny_session.sidecar is previous


def test_trained_state_requires_its_checkpoint(tiny_session: Any, app_client: Any) -> None:
    raw = tiny_session.attach_sidecar(checkpoint_bytes=trained_checkpoint()).export_state()
    tiny_session.detach_sidecar()
    client = app_client(tiny_session)
    response = client.post("/drowse/v1/memory/sidecar/attach",
                           json={"checkpoint_base64": base64.b64encode(raw).decode()})
    assert response.status_code == 422 and "checkpoint first" in response.json()["detail"]
    assert tiny_session.sidecar is None


def test_sidecar_cli_dispatch(tiny_session: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "local.safetensors"
    calls = []

    def request(port: int, method: str, url: str, body: dict[str, Any]) -> dict[str, Any]:
        calls.append((method, url, body))
        return {}

    monkeypatch.setattr(memory, "local_request", request)
    checkpoint = trained_checkpoint()
    state = tiny_session.attach_sidecar(checkpoint_bytes=checkpoint).export_state()
    prototype = tiny_session.attach_sidecar(n_slots=32).export_state()
    for args, data, route, field in (
        (["attach", "--checkpoint"], checkpoint, "attach", "checkpoint_base64"),
        (["load"], checkpoint, "attach", "checkpoint_base64"),
        (["load"], state, "import", "safetensors_base64"),
        (["load"], prototype, "attach", "safetensors_base64"),
    ):
        path.write_bytes(data)
        memory.run(parse_args(["memory", "sidecar", *args, str(path)]))
        expected: dict[str, Any] = {field: base64.b64encode(data).decode()}
        if data == prototype:
            expected["n_slots"] = 32
        assert calls[-1] == ("POST", "/drowse/v1/memory/sidecar/" + route, expected)
    memory.run(parse_args(["memory", "sidecar", "detach"]))
    assert calls[-1] == ("POST", "/drowse/v1/memory/sidecar/detach", {})
