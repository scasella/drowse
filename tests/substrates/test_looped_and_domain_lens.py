from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from drowse import SamplingConfig
from drowse.server import create_app
from drowse.substrates import (
    DepthCoordinate,
    LoopedDepthGrid,
    PathwayDictionary,
    SpectralModeDictionary,
    SubstrateError,
    VocabDictionary,
)


def test_coordinates_and_causal_rank() -> None:
    grid = LoopedDepthGrid(13, 4)
    for i in range(52):
        coord = grid.unflatten(i)
        assert grid.flatten(grid.parse(str(coord))) == i
        assert grid.active_on_pass(2)(coord) == (i // 13 == 2)
    assert grid.parse("P2/L12") == DepthCoordinate(12, 2)
    for invalid in ("P2/L13", "P4/L0", "P-1/L0", "P00/L1"):
        with pytest.raises(SubstrateError):
            grid.parse(invalid)
    states = [np.diag([1] * k + [0] * (4 - k)) for k in range(1, 5)]
    for k, rank in enumerate(grid.rank_growth(states), 1):
        assert rank.effective_rank == pytest.approx(k)
        assert rank.causal_rank == k
        assert rank.new_directions == 1


def test_planted_readouts() -> None:
    basis = np.eye(3)
    names = ["a", "b", "c"]
    x = np.array([0.0, 4.0, 3.0])
    path = PathwayDictionary(basis, names, ["A", "B", "C"]).readout(x)
    assert path[0].ontology_id == "B"
    assert np.std([e.score for e in path]) == pytest.approx(1)
    assert sum(e.score for e in path) == pytest.approx(0)
    modes = SpectralModeDictionary(basis, names).readout(x, top_k=2)
    assert [e.label for e in modes] == ["b", "c"]
    assert [e.score for e in modes] == pytest.approx([0.64, 0.36])
    logits = basis @ x
    softmax = np.exp(logits - logits.max())
    got = VocabDictionary(basis, names).readout(x)
    np.testing.assert_array_equal([e.score for e in got], (softmax / softmax.sum())[[1, 2, 0]])


def test_substrate_routes(tiny_session: Any) -> None:
    with TestClient(create_app(tiny_session)) as client:
        base = "/drowse/v1/substrates/"
        health = client.get("/drowse/v1/session/health").json()
        assert health["backend"] == "torch" and health["device"] == "cpu"
        info = client.get(base + "info").json()
        grid = client.post(base + "looped-grid", json={"passes": 2, "states": [[[1, 0]], [[0, 1]]]}).json()
        assert grid["selectors"][info["n_layers"]] == "P1/L0"
        assert grid["ranks"][1]["causal_rank"] == 2
        req = dict(kind="spectral", matrix=[[1, 0], [0, 1]], labels=["a", "b"], h_transported=[0, 1])
        assert client.post(base + "domain-readout", json=req).json()["entries"][0]["label"] == "b"
        assert client.post(base + "domain-readout", json=dict(req, kind="pathway")).status_code == 422
        data = dict(kind="vocab", h_transported=[1.0] * info["hidden_dim"], top_k=2)
        assert len(client.post(base + "domain-readout", json=data).json()["entries"]) == 2


def test_invalid_selectors() -> None:
    with pytest.raises(SubstrateError):
        DepthCoordinate(0, 1).active_on_pass(True)
    with pytest.raises(SubstrateError):
        LoopedDepthGrid(1).parse(None)


def test_rank_growth_large_singular_values() -> None:
    with np.errstate(over="raise", invalid="raise"):
        (rank,) = LoopedDepthGrid(1).rank_growth([np.diag([1e308, 1e308])])
    assert rank.effective_rank == pytest.approx(2)
    assert rank.causal_rank == rank.new_directions == 2


def test_rank_growth_spectral_energy() -> None:
    (rank,) = LoopedDepthGrid(1).rank_growth([np.diag([2.0, 1.0, 0.0])])
    assert rank.effective_rank == pytest.approx(np.exp(-0.8 * np.log(0.8) - 0.2 * np.log(0.2)))
    assert rank.causal_rank == 2


def test_rank_growth_relative_tolerance_can_reduce_rank() -> None:
    ranks = LoopedDepthGrid(1, 2).rank_growth([np.eye(2), np.diag([1e20, 0.0])])
    assert [r.causal_rank for r in ranks] == [2, 1]
    assert [r.new_directions for r in ranks] == [2, 0]


def test_model_vocab_validation(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tiny_session.model
    x = np.ones(tiny_session.model_info["hidden_dim"])
    vocab = VocabDictionary.from_model(model, str)
    with pytest.raises(SubstrateError):
        vocab.readout(x, top_k=True)
    with pytest.raises(SubstrateError):
        vocab.readout(x * 1e308)

    def no_norm(model: Any) -> None:
        raise ValueError("no final norm")

    monkeypatch.setattr("drowse.model.readout.get_final_norm", no_norm)
    with pytest.raises(SubstrateError):
        VocabDictionary.from_model(model, str).readout(x)


def test_substrate_request_bounds(tiny_session: Any) -> None:
    base = "/drowse/v1/substrates/"
    with TestClient(create_app(tiny_session)) as client:
        req = dict(kind="spectral", matrix=[[1]], labels=["a"], h_transported=[1])
        at_limit = dict(req, matrix=[[1] * 4096] * 64, labels=["a"] * 64, h_transported=[1] * 4096)
        assert client.post(base + "domain-readout", json=at_limit).status_code == 200
        for changes in (
            dict(matrix=[[]] * 1025),
            dict(matrix=[[0] * 4097]),
            dict(labels=["a"] * 1025),
            dict(ontology_ids=["a"] * 1025),
            dict(matrix=[[1] * 4096] * 65, labels=["a"] * 65, h_transported=[1] * 4096),
        ):
            assert client.post(base + "domain-readout", json={**req, **changes}).status_code == 400
        grid = {"passes": 8, "states": [[[1] * 32] * 256] * 8}
        assert client.post(base + "looped-grid", json=grid).status_code == 200
        for states in (
            [[[1]]] * 65,
            [[[]] * 257],
            [[[1] * 4097]],
            [[[]] * 256] * 9,
            [[[1] * 4096] * 17],
        ):
            data = {"passes": len(states), "states": states}
            assert client.post(base + "looped-grid", json=data).status_code == 400


def test_substrate_routes_deny_audit_tickets(tiny_session: Any) -> None:
    base = "/drowse/v1/substrates/"
    tiny_session.generate("Hi", sampling=SamplingConfig(max_tokens=1, seed=1))
    with TestClient(create_app(tiny_session)) as client:
        ticket = client.post("/drowse/v1/witness/audit/open", json={"workspace_revision": tiny_session.tree.rev})
        assert ticket.status_code == 200, ticket.text
        for token in ("drowse_audit_v1_fake", ticket.json()["audit_id"]):
            client.headers["authorization"] = "Bearer " + token
            assert client.get(base + "info").status_code == 403
            assert client.post(base + "domain-readout", json={}).status_code == 403
            assert client.post(base + "looped-grid", json={}).status_code == 403
