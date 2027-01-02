import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from drowse.cli.main import main, parse_args
from drowse.geometry.manifold import Manifold
from drowse.server.verify_routes import register_verify_routes
from drowse.verify import NullArenaError, evaluate_stability_envelope
from tests.support.server import mock_session
from tests.support.sessions import register_vectors

BASE = "/drowse/v1/verify/"


def test_capture_without_witness_routes(tiny_session: Any, isolated_home: Path) -> None:
    register_vectors(tiny_session, "signal")
    app = FastAPI()
    app.state.session = tiny_session
    app.state.session_lock = asyncio.Lock()
    register_verify_routes(app)
    with TestClient(app) as client:
        response = client.post(BASE + "envelope", json={
            "selector": "signal", "alphas": "0.1", "prompts": ["Hi"], "max_tokens": 2, "capture": True,
        })
    assert response.status_code == 200, response.text
    assert app.state.witness.result(response.json()["result_id"]) is not None


@pytest.mark.parametrize("path", ["envelope", "null-test"])
@pytest.mark.parametrize(("position", "status"), [("0,1", 422), ("missing", 404), ("0,", 400)])
def test_invalid_curved_position(
    tiny_session: Any, curve: Manifold, app_client: Any, path: str, position: str, status: int
) -> None:
    payload = {"selector": f"{curve.name}%{position}", "prompts": ["Hello"]}
    if path == "null-test":
        payload.update(positive="yes", negative="no")
    response = app_client(tiny_session).post(BASE + path, json=payload)
    assert response.status_code == status, response.text
    if status == 422:
        assert "intrinsic dimension 1" in response.json()["detail"]


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("envelope", {"selector": "x", "prompts": ["hello"], "alphas": "-1:2:0"}),
        ("envelope", {"selector": "x", "prompts": ["hello"], "thresholds": {"kl_ceiling": -1}}),
        ("null-test", {"selector": "x", "template": "local/invalid/name"}),
        ("null-test", {"selector": "x", "n_nulls": 0, "template": "a"}),
        ("null-test", {"selector": "x", "prompts": ["q"], "template": "a"}),
        ("counterbalanced", {"protocol": "crossed_s4", "items": [{"unknown": True}]}),
        ("counterbalanced", {"protocol": "multi_foil", "items": []}),
    ],
)
def test_bad_requests(app_client: Any, path: str, payload: dict[str, Any]) -> None:
    res = app_client(mock_session()).post(BASE + path, json=payload)
    assert res.status_code == 400 and res.json()["detail"]


def test_infeasible(app_client: Any) -> None:
    session = mock_session()
    session.steering.side_effect = NullArenaError("no usable directions")
    res = app_client(session).post(
        BASE + "null-test",
        json={
            "selector": "x",
            "prompts": ["Test"],
            "positive": "a",
            "negative": "b",
        },
    )
    assert res.status_code == 422 and res.json()["detail"] == "no usable directions"


def test_verify_round_trip(tiny_session: Any, app_client: Any) -> None:
    register_vectors(tiny_session, "signal")
    client = app_client(tiny_session)
    res = client.post(
        BASE + "envelope",
        json={
            "selector": "signal",
            "prompts": ["test"],
            "alphas": "0:0.1:0.1",
            "max_tokens": 2,
        },
    )
    assert res.status_code == 200, res.text
    assert (
        res.json()
        == evaluate_stability_envelope(tiny_session, "signal", ["test"], [0, 0.1], max_new_tokens=2).to_dict()
    )
    res = client.post(
        BASE + "null-test",
        json={
            "selector": "signal",
            "prompts": ["Q"],
            "positive": "yes",
            "negative": "no",
            "n_nulls": 2,
        },
    )
    assert res.status_code == 200 and len(res.json()["null_deltas"]) == 2
    for protocol, item, field in [
        ("crossed_s4", dict(foil_value="b", dest_x="X", dest_y="Y"), "clause_bias_warning"),
        ("multi_foil", dict(candidates=["a", "b", "c"], query="Which?", entity_family="E"), "ci95"),
    ]:
        res = client.post(
            BASE + "counterbalanced",
            json={
                "protocol": protocol,
                "items": [{"authoritative_value": "a", **item}],
                "steering": "0.1 signal",
            },
        )
        assert res.status_code == 200 and res.json()["protocol"] == protocol and field in res.json()


def test_null_test_response_counts_related_tests(tiny_session: Any, app_client: Any, isolated_home: Path) -> None:
    register_vectors(tiny_session, "one", "two")
    client = app_client(tiny_session)
    question = {"prompts": ["Q"], "positive": "yes", "negative": "no", "n_nulls": 2}

    def family(**body: Any) -> dict[str, Any]:
        res = client.post(BASE + "null-test", json={**question, **body})
        assert res.status_code == 200, res.text
        return res.json()["family"]

    alone = family(selector="one")
    assert alone.pop("adjusted_p") >= 1 / 3
    assert alone == {"size": 1, "level": 0.05, "survives": False, "nulls_needed": 19}
    assert family(selector="two")["size"] == 2
    # Neither evidence capture nor more nulls makes it another test.
    captured = family(selector="two", capture=True, n_nulls=3)
    assert captured["size"] == 2 and captured["nulls_needed"] == 39
    assert family(selector="two", positive="maybe")["size"] == 2


def test_rivals_route(tiny_session: Any, app_client: Any) -> None:
    register_vectors(tiny_session, "one", "two", "three")
    client = app_client(tiny_session)
    body = {"selector": "one", "prompts": ["Q"], "positive": "yes", "negative": "no"}
    res = client.post(BASE + "rivals", json={**body, "against": ["two", "three"]})
    assert res.status_code == 200, res.text
    report = res.json()
    assert {r["selector"] for r in report["rivals"]} == {"two", "three"}
    assert report["metric"] == "log odds" and report["matching"] <= 2
    assert [r["lift"] for r in report["rivals"]] == sorted((r["lift"] for r in report["rivals"]), reverse=True)
    # Nothing else is fitted here, and there is no evidence to capture.
    assert client.post(BASE + "rivals", json=body).status_code == 400
    assert client.post(BASE + "rivals", json={**body, "against": []}).status_code == 400
    assert client.post(BASE + "rivals", json={**body, "capture": True}).status_code == 400


def test_cli_negative_range_and_invalid_spec(tmp_path: Path) -> None:
    grid = "-0.5:1.0:0.15"
    assert parse_args(["experiment", "envelope", "m", "target", "--alphas", grid]).alphas == grid
    file = tmp_path / "items.json"
    file.write_text(json.dumps([{"authoritative_value": "a"}]))
    with pytest.raises(SystemExit) as err:
        main(["experiment", "counterbalanced", "m", str(file)])
    assert err.value.code == 2


@pytest.mark.parametrize("verb", ["envelope", "null-test"])
@pytest.mark.parametrize("selector", ["  ", "0.5 signal"])
def test_selector_preflight(verb: str, selector: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from drowse.cli.verbs import experiment

    monkeypatch.setattr(experiment, "open_session", lambda args: pytest.fail("loaded model before validation"))
    args = ["experiment", verb, "m", selector]
    if verb == "null-test":
        spec = tmp_path / "prompts.json"
        spec.write_text(json.dumps({"prompts": ["Q"], "positive": "yes", "negative": "no"}))
        args.extend(["--prompts", str(spec)])
    with pytest.raises(SystemExit) as err:
        main(args)
    assert err.value.code == 2


def test_cli_json_runs(
    monkeypatch: pytest.MonkeyPatch, tiny_session: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from contextlib import nullcontext
    from drowse.cli.verbs import experiment

    register_vectors(tiny_session, "signal")
    monkeypatch.setattr(experiment, "open_session", lambda args: nullcontext(tiny_session))
    file = tmp_path / "spec.json"

    def run(*args: str) -> dict[str, Any]:
        main(["experiment", *args, "-j"])
        return json.loads(capsys.readouterr().out)

    scan = run("envelope", "m", "signal", "--alphas", "-0.1:0.1:0.1", "--prompts", "hi", "--max-tokens", "2")
    assert [row["alpha"] for row in scan["points"]] == [-0.1, 0, 0.1]
    file.write_text(json.dumps({"prompts": ["Count"], "positive": "one", "negative": "two"}))
    assert len(run("null-test", "m", "signal", "--prompts", str(file), "--n-nulls", "3")["null_deltas"]) == 3
    file.write_text(json.dumps([dict(authoritative_value="a", foil_value="b", dest_x="X", dest_y="Y")]))
    assert run("counterbalanced", "m", str(file), "-S", ".2 signal")["n_items"] == 1
