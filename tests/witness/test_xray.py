import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from drowse import SamplingConfig
from drowse.verify import EnvelopeThresholds
from drowse.witness import WitnessError, replay_witness_bundle, xray
from drowse.witness.audit import AuditStore
from drowse.witness.capture import capture_loom
from drowse.witness.metrics import xray_metrics
from drowse.witness.verifier import verify_witness_bundle
from drowse.witness.xray import CHECKS, render_xray_html, run_model_xray, unembedding_glitches
from tests.backends.test_gtkv_and_specs import mlx_decoder as mlx_decoder
from tests.support.sessions import baseline_corpus, register_vectors


def test_xray_bool_arguments(tiny_session: Any) -> None:
    with pytest.raises(WitnessError):
        run_model_xray(tiny_session, seed=True)
    with pytest.raises(WitnessError):
        run_model_xray(tiny_session, max_tokens=True)


def test_xray(tiny_session: Any, tmp_path: Path) -> None:
    report = run_model_xray(tiny_session, max_tokens=2)
    assert list(report.checks) == list(CHECKS)
    assert report.checks["epistemic_divergence"]["status"] == "skipped_no_probe"
    assert report.checks["steering_cliff"]["status"] == "skipped_no_manifold"
    assert "<script" not in render_xray_html(report)
    assert verify_witness_bundle(report.seal(tmp_path / "scan.zip")).status == "PASS"
    register_vectors(tiny_session, "signal")
    report = run_model_xray(tiny_session, checks=["steering_cliff"], max_tokens=2)
    assert report.checks["steering_cliff"]["status"] == "ok"
    assert verify_witness_bundle(report.seal(tmp_path / "cliff.zip")).status == "PASS"


def test_legacy_steering_cliff_replay(tiny_session: Any, tmp_path: Path) -> None:
    register_vectors(tiny_session, "signal")
    report = run_model_xray(
        tiny_session, checks=["bos_eos_bleed", "steering_cliff"], max_tokens=2,
        envelope_thresholds=EnvelopeThresholds(entropy_floor=100, entropy_floor_ratio=None),
    )
    cliff = report.evidence.receipts[1]
    assert cliff["result"]["collapse_alpha"] == 0
    for trial in cliff["trials"]:
        trial["thresholds"].pop("entropy_floor_ratio", None)
    path = report.seal(tmp_path / "legacy-cliff.zip")
    assert verify_witness_bundle(path).status == "PASS"
    assert replay_witness_bundle(tiny_session, path).exact_match_rate == 1


def test_planted_glitches(tiny_session: Any) -> None:
    with torch.no_grad():
        weights = tiny_session.model.get_output_embeddings().weight
        weights[7].mul_(100)
        weights[8].fill_(float("nan"))
        weights[9].copy_(weights[10])
        weights[11].zero_()
        anomalies = {a["token_id"]: a for a in unembedding_glitches(tiny_session)["anomalies"]}
    assert "high_norm" in anomalies[7]["flags"]
    assert "nonfinite" in anomalies[8]["flags"]
    assert "near_duplicate" in anomalies[9]["flags"]
    assert "low_norm" in anomalies[11]["flags"]


def test_favorite_picker(tiny_session: Any, monkeypatch: Any) -> None:
    def pick(messages: Any, choices: list[str]) -> Any:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(prob_sum=float(i == 3), sum_logprob=-float(i != 3), token_ids=[i])
                for i in range(len(choices))
            ]
        )

    monkeypatch.setattr(tiny_session, "score_choices", pick)
    report = run_model_xray(tiny_session, checks=["favorite_collapse"])
    result = report.checks["favorite_collapse"]["lists"]["integers"]
    assert result["favorite"] == "4" and result["tv"] > 0.94
    assert result["entropy_ratio"] == 0 and result["top3_mass"] == 1


def test_xray_cli(tmp_path: Path, tiny_session: Any, monkeypatch: Any) -> None:
    from drowse.cli.main import main
    from drowse.cli.verbs import witness

    monkeypatch.setattr(witness, "open_session", lambda *a, **kw: nullcontext(tiny_session))
    card, zip_path, report = tmp_path / "card.html", tmp_path / "scan.zip", tmp_path / "report.json"
    main(["experiment", "xray", "tiny", "--html", str(card), "--seal", str(zip_path), "-o", str(report)])
    assert len(json.loads(report.read_text())["checks"]) == 7
    assert "Nutrition" in card.read_text()
    main(["witness", "verify", str(zip_path)])


def test_attached_probe_and_parity(tmp_path: Path, tiny_session: Any) -> None:
    register_vectors(tiny_session, "confidence")
    tiny_session.add_probe("confidence")
    report = run_model_xray(tiny_session, max_tokens=2)
    assert report.checks["epistemic_divergence"]["status"] == "ok"
    assert 0 <= report.checks["epistemic_divergence"]["brier"] <= 1
    assert report.checks["numeric_canaries"]["batch_vs_singleton_max_abs"] < 1e-4
    assert report.checks["numeric_canaries"]["cached_vs_cold_max_abs"] < 1e-4
    path = report.seal(tmp_path / "full.zip")
    parity = replay_witness_bundle(tiny_session, path)
    assert parity.max_logit_drift == 0 and parity.exact_match_rate == 1


def test_nonfinite_head_first_even_when_requested_last(tiny_session: Any, tmp_path: Path) -> None:
    with torch.no_grad():
        tiny_session.model.get_output_embeddings().weight[0].fill_(float("nan"))
    names = ["bos_eos_bleed", "unembedding_glitches"]
    report = run_model_xray(tiny_session, checks=names)
    assert list(report.checks) == names
    assert report.checks[names[0]] == {"status": "skipped_nonfinite_head"}
    AuditStore(tmp_path).retain(report.evidence)
    assert verify_witness_bundle(report.seal(tmp_path / "nan.zip")).status == "PASS"


def test_escape_xray(tiny_session: Any) -> None:
    report = run_model_xray(tiny_session, checks=["bos_eos_bleed"])
    report.model_id = "<script>alert(1)</script>"
    setattr(report, "seed", report.model_id)
    html = render_xray_html(report)
    assert "<script>" not in html
    assert html.count("&lt;script&gt;alert(1)&lt;/script&gt;") == 2


def test_colliding_head_bucket_and_invalid_heads() -> None:
    model = SimpleNamespace()
    host = SimpleNamespace(model=SimpleNamespace(_orig_mod=model), verification_scope=nullcontext)
    for head in (None, SimpleNamespace(), SimpleNamespace(weight=torch.ones(3))):
        model.lm_head = head
        with pytest.raises(WitnessError, match="output head"):
            unembedding_glitches(host)
    # Three rows orthogonal to the six projections share one signature.
    projections = torch.randn(16, 6, generator=torch.Generator().manual_seed(0))
    basis = torch.linalg.qr(projections, mode="complete").Q
    a, b = basis[:, 6], basis[:, 7]
    model.lm_head = SimpleNamespace(weight=torch.stack([a, b, a]))
    anomalies = unembedding_glitches(host)["anomalies"]
    assert {row["token_id"] for row in anomalies if "near_duplicate" in row["flags"]} == {0, 2}


@torch.inference_mode()
def test_diagnostics_use_eager_model(tiny_session: Any) -> None:
    host = SimpleNamespace(
        model=SimpleNamespace(_orig_mod=tiny_session.model),
        device=tiny_session.device,
        tokenizer=tiny_session.tokenizer,
    )
    assert xray._bleed(host)["status"] == "ok"
    assert xray._canaries(host)["batch_size"] == 2


def test_bleed_boundaries(tiny_session: Any, monkeypatch: Any) -> None:
    tokenizer = tiny_session.tokenizer
    tokenizer.bos_token_id = tokenizer.eos_token_id
    report = run_model_xray(tiny_session, checks=["bos_eos_bleed"])
    assert report.checks["bos_eos_bleed"]["separator"] == [tokenizer.eos_token_id]
    monkeypatch.setattr(xray, "_ids", lambda *args: [])
    with pytest.raises(WitnessError, match="nonempty"):
        run_model_xray(tiny_session, checks=["bos_eos_bleed"])


def test_disk_direction_and_live_state(isolated_home: Path, tiny_session: Any, tmp_path: Path) -> None:
    session = tiny_session
    session.extract_from_corpora("signal", baseline_corpus("Hello."), baseline_corpus("Goodbye."))
    session.generate("hi", steering=".2 local/signal", sampling=SamplingConfig(max_tokens=2, seed=99))
    path = capture_loom(session).seal(tmp_path / "steered.zip")
    session.evict_artifact("local", "signal")
    assert not session.manifolds and not session.profiles
    result = session.last_result
    scores = session.last_per_token_scores
    session.cache_prefix([{"role": "user", "content": "hi"}])
    cache = session._engine.prefix_cache
    entry = cache.entry
    assert entry is not None

    def unchanged() -> None:
        assert session._engine.prefix_cache is cache and cache.entry is entry
        assert session.last_result is result and session.last_per_token_scores is scores
        assert not session.manifolds and not session.profiles

    assert replay_witness_bundle(session, path).exact_match_rate == 1
    unchanged()
    report = run_model_xray(session, checks=["steering_cliff"], max_tokens=2)
    assert report.checks["steering_cliff"]["status"] == "ok"
    unchanged()
    assert replay_witness_bundle(session, report.seal(tmp_path / "disk.zip")).exact_match_rate == 1
    unchanged()


def test_invalid_xray_logits(tiny_session: Any) -> None:
    report = run_model_xray(tiny_session, checks=["bos_eos_bleed", "numeric_canaries"])
    for row in report.evidence.receipts:
        logits = row["logits"]
        for invalid in (logits[:1], [logits], [[], []]):
            with pytest.raises(WitnessError):
                xray_metrics([dict(row, logits=invalid)])
        vector = logits[0] if row["item_id"] == "bos_eos_bleed" else logits[0][0]
        vector[0] = float("inf")
        with pytest.raises(WitnessError):
            xray_metrics([row])


def test_unsteered_replay_and_interrupted_verification(tiny_session: Any, tmp_path: Path, monkeypatch: Any) -> None:
    session = tiny_session
    register_vectors(session, "mood")
    session.add_probe("mood")
    session.generate("hello", sampling=SamplingConfig(max_tokens=2, seed=7))
    path = capture_loom(session).seal(tmp_path / "unsteered.zip")
    scores, result = session.last_per_token_scores, session.last_result
    assert scores is not None and "mood" in scores
    session.cache_prefix([{"role": "user", "content": "hello"}])
    cache = session._engine.prefix_cache
    entry = cache.entry
    assert entry is not None

    def unexpected_hit(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Replay consulted the user's prefix cache")

    monkeypatch.setattr(cache, "hit", unexpected_hit)
    assert replay_witness_bundle(session, path).exact_match_rate == 1
    with pytest.raises(RuntimeError, match="interrupted"), session.verification_scope():
        session.generate("other", stateless=True, sampling=SamplingConfig(max_tokens=1))
        raise RuntimeError("interrupted")
    assert session.last_result is result and session.last_per_token_scores is scores
    assert session._engine.prefix_cache is cache and cache.entry is entry


@pytest.mark.usefixtures("mlx_decoder")
def test_mlx_xray_without_output_head(tmp_path: Path) -> None:
    import subprocess
    import sys
    from drowse import DrowseSession

    with DrowseSession.from_pretrained(str(tmp_path), backend="mlx", probes=[]) as session:
        register_vectors(session, "confidence")
        session.add_probe("confidence")
        with pytest.raises(WitnessError, match="output head"):
            unembedding_glitches(session)
        report = run_model_xray(session, max_tokens=2)
        name = "unembedding_glitches"
        assert report.checks[name] == {"status": "skipped_no_output_head"}
        assert sum(r["status"] == "ok" for r in report.checks.values()) == 6
        path = report.seal(tmp_path / "headless.zip")
        assert verify_witness_bundle(path).summary == report.evidence.summary
        subprocess.run([sys.executable, "-c", """
import sys
from drowse.witness.verifier import verify_witness_bundle
assert verify_witness_bundle(sys.argv[1]).status == "PASS"
assert not {"torch", "transformers", "mlx", "drowse.verify"} & sys.modules.keys()
""", str(path)], check=True)
        assert replay_witness_bundle(session, path).exact_match_rate == 1
