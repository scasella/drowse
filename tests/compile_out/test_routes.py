from typing import Any

from drowse.generation.sampling import SamplingConfig
from tests.support.sessions import register_vectors


def test_routes(tiny_session: Any, app_client: Any):
    s = tiny_session
    register_vectors(s, "truth")
    s.generate("hello", sampling=SamplingConfig(max_tokens=6, seed=42, logprobs=0))
    s.add_probe("truth")
    client = app_client(s)
    base = "/drowse/v1/"
    report = client.post(base + "compile/distill", json={"selector": "truth", "texts": [f"doc {i}" for i in range(10)]})
    assert report.status_code == 200, report.text
    assert set(report.json()["sources"]) == {"scanner.py", "scanner.mjs"}
    assert len(report.json()["sha256"]) == 64
    node_id = s.tree.active_node_id
    result = client.post(base + "probes/truth/backfill", json={"leaf_node_id": node_id})
    assert result.status_code == 200, result.text
    assert result.json()["tokens_updated"]
    div = client.post(base + "reflex/divergence", json={"node_id": node_id, "probe_name": "truth"})
    assert div.status_code == 200 and div.json()["scored_tokens"] > 0
    with client.websocket_connect(base + "sessions/default/stream") as ws:
        ws.send_json(
            {
                "type": "generate",
                "request_id": "verify",
                "input": "Hi",
                "sampling": {"max_tokens": 5, "seed": 42},
                "reflexes": [{"kind": "verify_pause", "probe": "truth", "threshold": 1e6}],
            }
        )
        frames = []
        while not frames or frames[-1]["type"] not in ("done", "error"):
            frames.append(ws.receive_json())
        assert frames[-1]["type"] == "done", frames
        assert ws.receive_json()["state"] == "completed"
        assert frames[-2]["type"] == "reflex_pause"
        assert frames[-2]["position"] == 0 and "Hi" in frames[-2]["prompt_prefix"]
        assert frames[-1]["result"]["reflex_events"][0]["action"] == "reflex_pause"


def test_cli(monkeypatch: Any, tiny_session: Any, tmp_path: Any, capsys: Any):
    from contextlib import nullcontext
    import json
    from drowse.cli.main import main
    from drowse.cli.verbs import experiment, manifold

    for group in (manifold, experiment):
        monkeypatch.setattr(group, "open_session", lambda args: nullcontext(tiny_session))
    register_vectors(tiny_session, "truth")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("A\nB\nC\nD\nE")
    main(["manifold", "compile", "m", "truth", "--texts", str(corpus), "--out-dir", str(tmp_path), "--layer-band", "late", "-j"])
    assert json.loads(capsys.readouterr().out)["sha256"] == json.loads((tmp_path / "guard.json").read_text())["sha256"]
    assert json.loads((tmp_path / "guard.json").read_text())["layers"] == [3]
    src = tmp_path / "tree.json"
    main(["experiment", "reflex", "m", "hello", "--reflex", "anti_collapse", "--max-tokens", "6", "-o", str(src), "-j"])
    assert json.loads(capsys.readouterr().out)["results"]
    main(["experiment", "backfill", "m", "truth", str(src), "-o", str(tmp_path / "updated.json"), "-j"])
    assert json.loads(capsys.readouterr().out)["tokens_updated"] > 0


def test_audit_ticket_cannot_compile_or_read_history(tiny_session: Any, app_client: Any):
    tiny_session.generate("Hi", sampling=SamplingConfig(max_tokens=2, seed=1))
    client = app_client(tiny_session, api_key="proposer")
    client.headers["authorization"] = "Bearer proposer"
    base = "/drowse/v1/"
    ticket = client.post(base + "witness/audit/open", json={"workspace_revision": tiny_session.tree.rev}).json()
    assert ticket["audit_id"].startswith("drowse_audit_v1")
    client.headers["authorization"] = "Bearer " + ticket["audit_id"]
    assert client.post(base + "witness/verify", json={}).status_code == 200
    node_id = tiny_session.tree.active_node_id
    for path, body in [
        ("compile/distill", {"selector": "truth", "texts": ["a", "b", "c", "d"]}),
        ("probes/local/truth/backfill", {"leaf_node_id": node_id}),
        ("reflex/divergence", {"node_id": node_id, "probe_name": "truth"}),
    ]:
        assert client.post(base + path, json=body).status_code == 403


def test_compile_request_limits(tiny_session: Any, app_client: Any):
    client = app_client(tiny_session)
    body = {"selector": "truth", "texts": ["a", "b", "c", "d"]}
    for key, value in [
        ("texts", ["a"] * 2049),
        ("texts", ["a", "b", "c", "x" * 65_537]),
        ("labels", [0] * 2049),
        ("max_weights", 257),
    ]:
        response = client.post("/drowse/v1/compile/distill", json={**body, key: value})
        assert response.status_code == 400, response.text
        assert key in response.text


def test_single_reply_reflex_validation(tiny_session: Any, app_client: Any):
    client = app_client(tiny_session)
    rev = tiny_session.tree.rev
    with client.websocket_connect("/drowse/v1/sessions/default/stream") as ws:
        for frame in [
            {"type": "generate", "input": "Hi"},
            {"type": "submit", "text": "Hi", "authored_role": "user", "generated_role": "assistant"},
        ]:
            ws.send_json({**frame, "reflexes": [{"kind": "anti_collapse"}] * 17})
            error = ws.receive_json()
            assert error["type"] == "error" and error["status"] == 400
            assert "16" in error["message"]
            ws.send_json({**frame, "reflexes": [{"kind": "branch_on_doubt", "probe": "truth"}]})
            error = ws.receive_json()
            assert error["type"] == "error" and error["status"] == 400
            assert all(word in error["message"] for word in ("verify_pause", "drowse_fork_token", "generate_with_reflex"))
    assert tiny_session.tree.rev == rev


def test_compile_layers(tiny_session: Any, app_client: Any) -> None:
    register_vectors(tiny_session, "truth")
    client = app_client(tiny_session)

    def post(**kwargs: Any) -> Any:
        return client.post("/drowse/v1/compile/distill", json={
            "selector": "truth", "texts": ["alpha", "beta", "gamma", "delta"], **kwargs,
        })

    assert post().json()["layers"] == [0, 1, 2, 3]
    assert post(layer_band="late").json()["layers"] == [3]
    assert post(layer_band="middle", layers=[3, 0]).json()["layers"] == [0, 3]
    assert post(layer_band="early").status_code == 400
    for layers in ([], [True], [1, 1], [9], ["1"], [1] * 257):
        assert post(layers=layers).status_code == 400
