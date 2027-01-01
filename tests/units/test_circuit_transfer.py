import math
from typing import Any

import pytest
import torch

from drowse import SamplingConfig
from drowse.errors import SteeringCompositionError
from drowse.session.session import DrowseSession
from drowse.units import transfer
from tests.support.anatomy import tiny_model as anatomy_model
from tests.support.tiny_models import byte_tokenizer, tiny_model

PROBES = ["Is water wet?", "Is snow hot?", "Do birds fly?", "Are rocks edible?"]
ITEMS = [{"prompt": "Can dogs swim?", "direction": 1}, {"prompt": "Can cats read?", "direction": -1}]


@pytest.mark.usefixtures("isolated_home")
def test_ov_circuit() -> None:
    tokenizer = byte_tokenizer()
    model = anatomy_model("qwen3_5_text", vocab_size=len(tokenizer), max_position_embeddings=4096)
    model.config._name_or_path = "test/ov"
    with DrowseSession(model, tokenizer, probes=[]) as session:
        signature = transfer.extract_circuit_signature(session, ["L2/ov2"], probe_prompts=PROBES)
        report = transfer.match_and_transfer_circuit(
            session,
            signature,
            contrast_items=ITEMS,
            n_null_circuits=2,
            depth_tolerance=0,
        )
        assert report.matches == {"L2/ov2": "L2/ov2"}
        assert len(report.shifts) == len(ITEMS)


def test_planted_heads(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    signature = transfer.extract_circuit_signature(tiny_session, ["L0/Q0", "L3/Q1"], probe_prompts=PROBES)
    signature.n_layers = 2
    signature.units[1].unit = "L1/Q1"
    signature.units[0].profile = [1.0, 0.0, 0.0, 0.0]
    signature.units[1].profile = [0.0, 1.0, 0.0, 0.0]

    def planted(host: Any, probes: Any, units: list[str]) -> dict[str, torch.Tensor]:
        indices = {"L1/Q2": 0, "L3/Q3": 1}
        return {name: torch.eye(4)[indices.get(name, 2)] for name in units}

    monkeypatch.setattr(transfer, "_profiles", planted)
    report = transfer.match_and_transfer_circuit(tiny_session, signature, contrast_items=ITEMS, n_null_circuits=9)
    assert report.matches == {"L0/Q0": "L1/Q2", "L1/Q1": "L3/Q3"}
    assert len(set(report.matches.values())) == 2
    assert report.fraction_predicted_direction == ((report.shifts[0] > 0) + (report.shifts[1] < 0)) / 2
    assert len(report.null_rates) == 9
    assert report.p_value == (1 + sum(v >= report.fraction_predicted_direction for v in report.null_rates)) / 10


@pytest.mark.parametrize("ref", ["bad", "L0/V0", "L0/mlp1", "L0/qk0", "L0/ov3", "L0/Q8", "L10/Q0"])
def test_unsupported_refs(tiny_session: Any, ref: str) -> None:
    with pytest.raises(SteeringCompositionError) as exc:
        transfer.extract_circuit_signature(tiny_session, [ref], probe_prompts=PROBES)
    assert exc.value.user_message()[0] == 422


def test_head_contention(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    sig = transfer.extract_circuit_signature(tiny_session, ["L0/Q0", "L0/Q1"], probe_prompts=PROBES)
    # Both prefer Q2. The stronger match should win even though it comes second.
    sig.units[0].profile = [0.8, 0.6, 0, 0]
    sig.units[1].profile = [1, 0, 0, 0]

    def planted(host: Any, probes: Any, units: list[str]) -> dict[str, torch.Tensor]:
        return {name: torch.eye(4)[{"L0/Q2": 0, "L0/Q3": 1}.get(name, 2)] for name in units}

    monkeypatch.setattr(transfer, "_profiles", planted)
    report = transfer.match_and_transfer_circuit(
        tiny_session, sig, contrast_items=ITEMS, n_null_circuits=1, depth_tolerance=0,
    )
    assert report.matches == {"L0/Q0": "L0/Q3", "L0/Q1": "L0/Q2"}

    # A wider source has five heads and the target band only has four.
    sig.units.extend(sig.units[0].model_copy(update={"unit": f"L0/Q{i}"}) for i in range(2, 5))
    with pytest.raises(SteeringCompositionError, match="one-to-one") as exc:
        transfer.match_and_transfer_circuit(tiny_session, sig, contrast_items=ITEMS, depth_tolerance=0)
    assert exc.value.user_message()[0] == 422


@pytest.mark.usefixtures("isolated_home")
def test_single_layer_circuit_preserves_session() -> None:
    with DrowseSession(tiny_model(num_layers=1), byte_tokenizer(), probes=[]) as session:
        session.generate("Hello", sampling=SamplingConfig(max_tokens=2, seed=7))
        session.cache_prefix([{"role": "user", "content": "Hello"}])
        cache, result = session.prefix_cache, session.last_result
        entry = cache.entry
        assert entry is not None and result is not None
        tree = session.tree.to_dict(include_tokens=True)

        def unchanged() -> None:
            assert session.prefix_cache is cache and cache.entry is entry
            assert session.last_result is result
            assert session.tree.to_dict(include_tokens=True) == tree

        sig = transfer.extract_circuit_signature(session, ["L0/Q0"], probe_prompts=PROBES)
        unchanged()
        assert sig.n_layers == 1 and sig.units[0].relative_depth == 0
        report = transfer.match_and_transfer_circuit(session, sig, contrast_items=ITEMS, n_null_circuits=1)
        unchanged()
        assert report.matches == {"L0/Q0": "L0/Q0"}


def test_extreme_profile_http(tiny_session: Any, app_client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client = app_client(tiny_session)
    sig = transfer.extract_circuit_signature(tiny_session, ["L0/Q0"], probe_prompts=PROBES)
    sig.units[0].profile = [x * 1e300 for x in sig.units[0].profile]
    body = {"signature": sig.to_dict(), "contrast_items": ITEMS, "n_null_circuits": 1}
    route = "/drowse/v1/units/transfer-circuit"
    response = client.post(route, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["similarities"]["L0/Q0"] == pytest.approx(1.0)

    def nonfinite(host: Any, probes: Any, units: list[str]) -> dict[str, torch.Tensor]:
        return {name: torch.full((len(probes),), math.inf) for name in units}

    monkeypatch.setattr(transfer, "_profiles", nonfinite)
    assert client.post(route, json=body).status_code == 422
