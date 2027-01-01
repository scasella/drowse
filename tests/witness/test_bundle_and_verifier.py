import json
import stat
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Any

import pytest

from drowse import SamplingConfig
from drowse.verify import CrossedS4Item, MultiFoilItem, PromptMarginScorer
from drowse.witness import SplitLockbox, replay_witness_bundle, seal_witness_bundle, verify_witness_bundle
from drowse.witness.bundle import bundle_bytes, inventory, read_members, sha256
from drowse.witness.capture import capture_counterbalanced, capture_envelope, capture_null_arena
from drowse.witness.errors import WitnessError
from tests.support.sessions import register_vectors


def _reindex(folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["sha256_inventory"] = inventory({f.name: f.read_bytes() for f in folder.iterdir()})
    (folder / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("protocol", ["envelope", "crossed_s4", "multi_foil", "null_arena", "custom", "xray"])
def test_experiments(tmp_path: Path, tiny_session: Any, protocol: str) -> None:
    register_vectors(tiny_session, "signal")
    if protocol == "envelope":
        _, evidence = capture_envelope(
            tiny_session,
            "signal",
            ["hi", "hey"],
            [0.2],
            max_new_tokens=2,
            sampling=SamplingConfig(logit_bias={12: 1.5, 22: -3.0}),
        )
    elif protocol == "custom":
        from drowse.witness.capture import capture_loom

        tiny_session.generate("Hi", sampling=SamplingConfig(max_tokens=2, seed=21))
        evidence = capture_loom(tiny_session)
    elif protocol == "xray":
        from drowse.witness.xray import run_model_xray

        evidence = run_model_xray(tiny_session, checks=["bos_eos_bleed"]).evidence
    elif protocol == "null_arena":
        _, evidence = capture_null_arena(
            tiny_session, "signal", scorer=PromptMarginScorer(["Hi"], "yes", "no"), n_nulls=3
        )
    else:
        item = (
            CrossedS4Item("red", "blue", "A", "B")
            if protocol == "crossed_s4"
            else MultiFoilItem("red", ["red", "blue", "green"], "Color?", "color")
        )
        _, evidence = capture_counterbalanced(tiny_session, [item], steering=".2 signal")
    path = evidence.seal(tmp_path / "exp.zip")
    report = verify_witness_bundle(path)
    assert report.status == "PASS" and report.discrepancies == 0, report
    assert replay_witness_bundle(tiny_session, path).exact_match_rate == 1
    folder = evidence.seal(tmp_path / "unpacked")
    claims = json.loads((folder / "claims.json").read_text())
    key = {
        "crossed_s4": "s4",
        "null_arena": "p_value",
        "multi_foil": "delta_specific",
        "envelope": "safe_max_alpha",
        "custom": "n_items",
        "xray": "n_checks",
    }[protocol]
    claims["summary"][key] = (claims["summary"][key] or 0) + 0.01
    (folder / "claims.json").write_text(json.dumps(claims))
    _reindex(folder)
    assert verify_witness_bundle(folder).status == "FAIL_RECOMPUTE_MISMATCH"


@pytest.mark.parametrize("file", ["receipts.jsonl", "claims.json", "extra", "../evil"])
def test_tamper(tmp_path: Path, file: str) -> None:
    path = seal_witness_bundle(tmp_path / "a.zip", protocol="custom", receipts=[dict(item_id=1, score=2)])
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    files[file] = b"X" + files.get(file, b"")[1:]
    with zipfile.ZipFile(path, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    report = verify_witness_bundle(path)
    assert report.status == "FAIL_TAMPER" and report.tamper_detected


def test_lockbox_claims_and_offline(tmp_path: Path) -> None:
    receipts = [dict(item_id="a", score=1), dict(item_id="b", score=3)]
    for split in ("dev", "excluded"):
        path = seal_witness_bundle(
            tmp_path / "bad.zip",
            protocol="custom",
            receipts=receipts,
            split_lockbox=SplitLockbox().append(split, ["a"]),
        )
        assert verify_witness_bundle(path).status == "FAIL_SPLIT_LEAK"
    claim = dict(id="test", metric="mean", op=">", claimed_value=2, threshold=2)
    path = seal_witness_bundle(tmp_path / "badclaim.zip", protocol="custom", receipts=receipts, claims=[claim])
    assert verify_witness_bundle(path).status == "FAIL_CLAIM"
    path = seal_witness_bundle(
        tmp_path / "good.zip", protocol="custom", receipts=receipts, claims=[{**claim, "op": ">="}]
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
from drowse.witness.verifier import verify_witness_bundle
assert verify_witness_bundle(sys.argv[1]).status == "PASS"
assert not {"torch", "transformers", "mlx", "drowse.verify"} & sys.modules.keys()
""",
            str(path),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("protocol", "receipts"),
    [
        ("envelope", [dict(prompt="hi")]),
        ("crossed_s4", [dict(item_id=1, panels=[])]),
        ("multi_foil", [dict(item_id=1, seed=1, n_bootstrap=1)]),
        ("null_arena", [dict(item_id=1, panels=[])] * 3),
        ("null_arena", [dict(item_id=1, panels=[dict(prompt="hi", probabilities=[0.5, 0.5])])] * 2),
        ("custom", [dict(item_id=1, panels=[{}])]),
    ],
)
def test_malformed_receipts(tmp_path: Path, protocol: str, receipts: list[dict[str, Any]]) -> None:
    path = tmp_path / "invalid.zip"
    with pytest.raises(WitnessError):
        seal_witness_bundle(path, protocol=protocol, receipts=receipts)
    assert not path.exists()


def test_uniform_bootstrap_settings() -> None:
    panel = dict(prompt="hi", probabilities=[0.6, 0.2, 0.2])
    item = dict(candidates=["a", "b", "c"], authoritative_value="a", entity_family="letters")
    row = dict(item=item, panels=[panel] * 4, seed=1, n_bootstrap=1)
    for field in ("seed", "n_bootstrap"):
        for value in (True, 2):
            with pytest.raises(WitnessError, match="uniform"):
                bundle_bytes(protocol="multi_foil", receipts=[row, {**row, field: value}])


def test_seal_program_references() -> None:
    digest = sha256(b"{}")
    programs = {digest: "{}"}
    base = dict(item_id=1)
    steered = dict(item_id=2, steering="signal", program_sha256=digest)
    for row in (base, dict(base, program_sha256=digest), dict(base, trials=[dict(base, program_sha256=digest)])):
        with pytest.raises(WitnessError):
            bundle_bytes(protocol="custom", receipts=[row], programs=programs)
    rows = [dict(base, trials=[steered])]
    with pytest.raises(WitnessError, match="Missing program"):
        bundle_bytes(protocol="custom", receipts=rows)
    raw = bundle_bytes(protocol="custom", receipts=rows, programs=programs)
    assert verify_witness_bundle(raw).status == "PASS"


def test_callable_scorer(tiny_session: Any, tmp_path: Path) -> None:
    register_vectors(tiny_session, "signal")

    def score(host: Any, steering: str | None) -> float:
        return PromptMarginScorer(["Hi"], "yes", "no")(host, steering)

    _, evidence = capture_null_arena(tiny_session, "signal", scorer=score, n_nulls=1)
    assert verify_witness_bundle(evidence.seal(tmp_path / "custom-scorer.zip")).status == "PASS"


def test_uploaded_snapshot_eviction(tmp_path: Path) -> None:
    from drowse.witness import AuditDenied
    from drowse.witness.audit import AuditStore

    store = AuditStore(tmp_path)
    uploads = [bundle_bytes(protocol="custom", receipts=[dict(item_id=i)]) for i in range(33)]
    tickets = [store.open_uploaded(raw) for raw in uploads[:32]]
    store.open_uploaded(uploads[0])
    store.open_uploaded(uploads[32])
    assert store.resolve(tickets[0].audit_id, 0)[1] == uploads[0]
    expired = tickets[1]
    store.path(expired.bundle_sha256).write_bytes(uploads[1])
    assert not store.has_ticket(expired.audit_id)
    with pytest.raises(AuditDenied) as error:
        store.resolve(expired.audit_id, 0)
    assert error.value.user_message() == (403, "Snapshot expired")
    disk = store.open(digest=expired.bundle_sha256)
    assert store.resolve(disk.audit_id, 0)[1] == uploads[1]


def test_digest_bound_program_and_stale_direction(tmp_path: Path, tiny_session: Any) -> None:
    from drowse.witness.capture import capture_loom
    from drowse.witness.errors import WitnessConflict

    register_vectors(tiny_session, "signal")
    original = tiny_session.steering_program_json(".3 signal")
    tiny_session.generate("test", steering=".3 signal", sampling=SamplingConfig(max_tokens=3, seed=123))
    swapped = register_vectors(tiny_session, "other")
    tiny_session.registry.put_profile("signal", swapped["other"])
    path = capture_loom(tiny_session).seal(tmp_path / "sealed.zip")
    with zipfile.ZipFile(path) as archive:
        assert archive.read("program.json") == original.encode()
        assert all(x.compress_type == zipfile.ZIP_STORED for x in archive.infolist())
    assert verify_witness_bundle(path).status == "PASS"
    with pytest.raises(WitnessConflict):
        replay_witness_bundle(tiny_session, path)


def test_missing_member_and_claim_mismatch(tmp_path: Path) -> None:
    path = seal_witness_bundle(
        tmp_path / "folder",
        protocol="custom",
        receipts=[dict(item_id="id", score=1)],
        claims=[dict(id="higher", metric="mean", op=">", threshold=2, claimed_value=3)],
    )
    report = verify_witness_bundle(path)
    assert report.status == "FAIL_RECOMPUTE_MISMATCH" and report.discrepancies == 1
    assert report.predicates == {"higher": False}
    (path / "receipts.jsonl").unlink()
    assert verify_witness_bundle(path).tamper_detected


def test_zip_ratio_limit(tmp_path: Path) -> None:
    path = tmp_path / "large.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("program.json", b" " * 200000)
    report = verify_witness_bundle(path)
    assert report.status == "FAIL_TAMPER" and "Unsafe" in report.findings[0]


def test_understated_zip_size(tmp_path: Path) -> None:
    # A small deflated fixture. Even a valid CRC for the declared prefix
    # must not cause the reader to accept a silently truncated member.
    path = tmp_path / "test.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("program.json", b"null" + b" " * 8192)
    raw = bytearray(path.read_bytes())
    directory = raw.index(b"PK\x01\x02")
    struct.pack_into("<I", raw, directory + 24, 4)
    struct.pack_into("<I", raw, directory + 16, zlib.crc32(b"null"))
    with pytest.raises((WitnessError, zipfile.BadZipFile)):
        read_members(bytes(raw))
    assert verify_witness_bundle(bytes(raw)).status == "FAIL_TAMPER"


@pytest.mark.parametrize("kind", ["duplicate", "symlink"])
def test_reject_unsafe_zip_members(tmp_path: Path, kind: str) -> None:
    path = seal_witness_bundle(tmp_path / "a.zip", protocol="custom", receipts=[dict(item_id=1)])
    files = read_members(path)
    with zipfile.ZipFile(path, "w") as archive:
        for name, body in files.items():
            entry = zipfile.ZipInfo(name)
            if kind == "symlink" and name == "program.json":
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(entry, body)
        if kind == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                archive.writestr("program.json", files["program.json"])
    assert verify_witness_bundle(path).status == "FAIL_TAMPER"


def test_directory_checks_and_lockbox(tmp_path: Path) -> None:
    folder = seal_witness_bundle(tmp_path / "bundle", protocol="custom", receipts=[dict(item_id=1)])
    with pytest.raises(WitnessError):
        seal_witness_bundle(folder, protocol="custom", receipts=[dict(item_id=2)])
    receipt = folder / "receipts.jsonl"
    receipt.write_text('{"item_id":1,"item_id":1}\n')
    _reindex(folder)
    assert verify_witness_bundle(folder).status == "FAIL_TAMPER"
    receipt.write_text('{"item_id":2}\n')
    _reindex(folder)
    report = verify_witness_bundle(folder)
    assert report.status == "FAIL_SPLIT_LEAK" and "Unregistered" in report.findings[0]
    receipt.rename(tmp_path / "outside")
    receipt.symlink_to(tmp_path / "outside")
    assert verify_witness_bundle(folder).status == "FAIL_TAMPER"


@pytest.mark.parametrize("sampling", [{"logit_bias": {"bad": 1}}, {"unknown": 1}])
def test_malformed_replay(tiny_session: Any, tmp_path: Path, sampling: dict[str, Any]) -> None:
    path = seal_witness_bundle(
        tmp_path / "custom.zip", protocol="custom", receipts=[dict(prompt="hello", text="hi", sampling=sampling)]
    )
    with pytest.raises(WitnessError, match="Malformed"):
        replay_witness_bundle(tiny_session, path)


def test_forced_prefix_and_continuation(tiny_session: Any) -> None:
    from drowse.witness.capture import capture_loom

    user = tiny_session.append_turn(None, "Hello", role="user")
    tiny_session.prefill_assistant(user, "Hi", sampling=SamplingConfig(max_tokens=1))
    with pytest.raises(WitnessError, match="forced_prefix"):
        capture_loom(tiny_session)
    tree = tiny_session.tree
    node = tree.get(tree.active_node_id)
    assert node.live_generation is not None
    tree.begin_continuation(node.id, node.recipe)
    assert node.live_generation is None


def test_envelope_optional_observations(tiny_session: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    import torch

    from drowse.fit.naturalness import fit_behavior_manifold
    from drowse.geometry.domains import BoxAxis, BoxDomain
    from drowse.verify import envelope

    domain = BoxDomain([BoxAxis("t", periodic=True, period=1.0)])
    coords = torch.arange(8).reshape(-1, 1) / 8
    logits = torch.zeros(8, tiny_session.model.get_output_embeddings().weight.shape[0])
    logits[:, :2] = 3 * domain.embed(coords)
    surface = fit_behavior_manifold(logits.softmax(-1), domain.embed(coords))
    register_vectors(tiny_session, "signal")
    target = replace(envelope.resolve_target(tiny_session, "signal"), writes={})
    monkeypatch.setattr(envelope, "resolve_target", lambda *args: target)
    result, evidence = capture_envelope(
        tiny_session, "signal", ["hello", "hi"], [0.2], max_new_tokens=2, behavior_manifold=(surface, domain, coords)
    )
    assert result.points[0].target_shift is None and result.points[0].naturalness_dist is not None
    assert all(r["scores"]["target_shift"] is None for r in evidence.receipts)
    report = verify_witness_bundle(evidence.seal(tmp_path / "optional.zip"))
    assert report.status == "PASS" and report.discrepancies == 0, report


@pytest.mark.parametrize(
    ("name", "result"),
    [
        ("bos_eos_bleed", {"status": "ok", "tv": 0.99}),
        ("numeric_canaries", {"status": "ok"}),
        ("steering_cliff", {"status": "ok", "safe_max_alpha": 100}),
        ("epistemic_divergence", {"status": "ok", "confidence": 1}),
        ("split_brain_probe", {"status": "ok"}),
        ("favorite_collapse", {"status": "ok"}),
        ("unembedding_glitches", {"status": "ok"}),
        ("unembedding_glitches", {"status": "skipped_no_output_head", "anomaly_count": 0}),
        ("numeric_canaries", {"status": "skipped_no_output_head"}),
        ("invented", {"status": "ok", "accuracy": 1}),
        ("steering_cliff", {"status": "skipped_no_manifold", "safe_max_alpha": 1}),
        ("epistemic_divergence", {"status": "skipped_no_manifold"}),
        ("bos_eos_bleed", {"status": "skipped_nonfinite_head"}),
        ("steering_cliff", {"status": "unknown"}),
    ],
)
def test_reject_forged_xray_without_observations(tmp_path: Path, name: str, result: dict[str, Any]) -> None:
    # Supply matching claims and a registered item so only arithmetic validation can reject it.
    folder = seal_witness_bundle(tmp_path / "bundle", protocol="custom", receipts=[dict(item_id=name)])
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["protocol"] = "xray"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "receipts.jsonl").write_text(json.dumps(dict(item_id=name, result=result)))
    claims = dict(summary=dict(n_checks=1, checks={name: result}), claims=[])
    (folder / "claims.json").write_text(json.dumps(claims))
    _reindex(folder)
    assert verify_witness_bundle(folder).status == "FAIL_RECOMPUTE_MISMATCH"


def test_extra_xray_result_with_real_observations(tmp_path: Path, tiny_session: Any) -> None:
    from drowse.witness.xray import run_model_xray

    name = "bos_eos_bleed"
    folder = run_model_xray(tiny_session, checks=[name]).seal(tmp_path / "scan")
    row = json.loads((folder / "receipts.jsonl").read_text())
    claims = json.loads((folder / "claims.json").read_text())
    row["result"]["accuracy"] = claims["summary"]["checks"][name]["accuracy"] = 1
    (folder / "receipts.jsonl").write_text(json.dumps(row))
    (folder / "claims.json").write_text(json.dumps(claims))
    _reindex(folder)
    assert verify_witness_bundle(folder).status == "FAIL_RECOMPUTE_MISMATCH"


@pytest.mark.parametrize("index", [-1, True, 0.5, 2])
def test_invalid_choice_index(index: Any) -> None:
    from drowse.witness.metrics import arm_score, xray_metrics

    panel = dict(probabilities=[0.5, 0.5], correct=index)
    with pytest.raises(WitnessError):
        xray_metrics(
            [
                dict(
                    item_id="epistemic_divergence",
                    result=dict(status="ok", probe="p"),
                    panels=[panel, dict(scores={"p": 0.5})],
                )
            ]
        )
    with pytest.raises(WitnessError):
        arm_score(dict(index=index, panels=[panel]))


def test_reduction_parameters() -> None:
    from drowse.witness.metrics import crossed, envelope, multi

    binary = dict(panels=[dict(probabilities=[0.5, 0.5])] * 5)
    for threshold in (2, -0.01, 0.5):
        with pytest.raises(WitnessError):
            crossed([binary, dict(binary, clause_bias_threshold=threshold)])
    with pytest.raises(WitnessError):
        multi([dict(seed=True)])
    limits = dict(kl_ceiling=2, repetition_ceiling=0.5, entropy_floor=0.5)
    trial = dict(alpha=0, token_ids=[1], scores=dict(kl=0, entropy=2, nll=1), thresholds=limits)
    for key in limits:
        with pytest.raises(WitnessError):
            envelope([dict(trial, thresholds={**limits, key: 0})])
        with pytest.raises(WitnessError):
            envelope([trial, dict(trial, thresholds={**limits, key: 0.25})])
    with pytest.raises(WitnessError):
        envelope([dict(trial, token_ids=[])])
