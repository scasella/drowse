import base64
from typing import Any

import pytest

from drowse import SamplingConfig
from drowse.cli.main import parse_args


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
    for endpoint in ("parity", "transplant", "sidecar/attach", "sidecar/reset", "sidecar/export"):
        assert client.post(root + endpoint, json={}).status_code == 403
    assert tiny_session.sidecar is None


def test_memory_cli() -> None:
    assert parse_args(["memory", "sidecar", "load", "demo.safetensors"]).path == "demo.safetensors"
    assert parse_args(["memory", "transplant", "a", "b", "--kv-heads", "0", "2"]).kv_heads == [0, 2]
