"""Counterfactual scores must refer to the same token on exactly the same path."""
from __future__ import annotations

import json
import threading
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from drowse import SamplingConfig
from drowse.cli.main import main
from drowse.errors import ConcurrentExtractionError
from drowse.generation.scoring import shared_prefix_len
from drowse.verify import CompareSpec, VerifyError, compare_replies
from tests.support.sessions import register_vectors


@pytest.mark.parametrize("raw", [False, True])
def test_every_answer_under_every_condition(tiny_session: Any, raw: bool) -> None:
    session = tiny_session
    register_vectors(session, "signal")
    spec = CompareSpec(prompt="Hi", steering="0.4 signal", instruction="Be brief", max_tokens=5, raw=raw)
    progress: list[str] = []
    report = compare_replies(session, spec, on_progress=progress.append)
    assert report.conditions == ["base", "steered", "prompted"]
    assert progress and report.model.model_id == Path(session.model_id).name
    assert str(Path(session.model_id).parent) not in report.model_dump_json()
    assert report.model.fingerprint == session.cache_lineage().loaded_model_fingerprint
    assert report.model.backend == "torch" and report.model.kv_policy_digest
    paths = [[t.observed.token_id for t in r.tokens] for r in report.replies]
    assert paths[0] != paths[1]  # the stronger check starts *after* they diverge
    for source, reply in enumerate(report.replies):
        ids = paths[source]
        assert reply.shared_prefix == shared_prefix_len(paths[0], ids)
        assert reply.mean_kl == pytest.approx(sum(r.kl[source] for r in reply.tokens) / len(ids))
        for j, row in enumerate(reply.tokens):
            predicted = [row.observed, *row.alternatives]
            assert set(row.top_ids) <= {p.token_id for p in predicted}
            assert len({p.token_id for p in predicted}) == len(predicted)
            base: torch.Tensor | None = None
            for i, name in enumerate(report.conditions):
                prompt = "Be brief\n\nHi" if name == "prompted" else "Hi"
                # Independent oracle: one cold call per prefix, with no sampler.
                with torch.inference_mode(), session.steering(spec.steering) if name == "steered" else nullcontext():
                    prefix = session.renderer.prepare_input(prompt, stateless=True, raw=raw, system_prompt=None)
                    full = torch.cat((prefix, prefix.new_tensor([ids[:j]])), dim=1)
                    logits = session.model(input_ids=full, use_cache=False).logits[0, -1].float()
                    lp = logits.log_softmax(-1)
                    if base is None:
                        base = lp
                    assert row.kl[i] == pytest.approx(float((lp.exp() * (lp - base)).sum()), abs=2e-6)
                    assert row.ranks[i] == int((lp > lp[ids[j]]).sum()) + 1
                    assert row.top_ids[i] == int(lp.argmax())
                    for p in predicted:
                        assert p.logprobs[i] == pytest.approx(float(lp[p.token_id]), abs=3e-6)
    json.dumps(report.model_dump(mode="json"), allow_nan=False)


@pytest.mark.parametrize("window", ["@prompt", "@response", "@first:2", "@after:2", "@when:L2/mlp3>0"])
def test_raw_replay_tracks_the_live_time_window(tiny_session: Any, window: str) -> None:
    session = tiny_session
    register_vectors(session, "signal")
    session.add_probe("L2/mlp3")
    live: list[torch.Tensor] = []

    def observe(module: Any, args: Any, output: Any) -> None:
        live.append(output.logits[0, -1].detach().float().clone())

    def progress(message: str) -> None:
        if message.startswith("Replaying"):
            handle.remove()

    handle = session.model.register_forward_hook(observe)
    try:
        result = compare_replies(
            session, CompareSpec(prompt="test", steering=f"0.25 signal{window}", max_tokens=5),
            on_progress=progress,
        )
    finally:
        handle.remove()
    start = len(result.replies[0].tokens)
    steps = result.replies[1].tokens
    assert len(steps) > 2
    for n, row in enumerate(steps):
        logp = live[start + n].log_softmax(-1)
        assert row.observed.logprobs[1] == pytest.approx(float(logp[row.observed.token_id]), abs=3e-6)
        assert row.top_ids[1] == int(logp.argmax())
    if window.startswith(("@after", "@when")):
        assert steps[0].kl[1] == pytest.approx(0.0, abs=1e-6)


def test_preserves_chat_defaults_cast_sidecar_and_cache(tiny_session: Any) -> None:
    session = tiny_session
    register_vectors(session, "signal")
    spec = CompareSpec(prompt="hi", steering="0.12 signal", temperature=0.7, seed=9, max_tokens=4)
    expected = compare_replies(session, spec)
    session.generate("untouched", sampling=SamplingConfig(max_tokens=3))
    old_result, old_cache = session.last_result, session.prefix_cache
    session.set_cast_member("assistant", steering="signal", sampling=SamplingConfig(logit_bias={42: 1000.0}))
    saved = session.tree.to_dict()
    sidecar = session.attach_sidecar()
    rng = torch.get_rng_state()
    state = session.generation_state
    emit_map, finish = state.emit_map, state.finish_reason
    assert compare_replies(session, spec) == expected
    assert torch.equal(torch.get_rng_state(), rng)
    assert session.generation_state is state and state.emit_map is emit_map and state.finish_reason == finish
    assert session.tree.to_dict() == saved and session.sidecar is sidecar
    assert session.last_result is old_result and session.prefix_cache is old_cache
    session.detach_sidecar()
    # The standing bias must return with the chat even if the experiment did not use it.
    assert session.generate("hi", stateless=True, sampling=SamplingConfig(max_tokens=1)).first.tokens == [42]
    with session.steering("signal"), pytest.raises(ConcurrentExtractionError):
        compare_replies(session, spec)


@pytest.mark.parametrize(("trace", "groups"), [
    ("bands", [[0, 1], [2], [3]]), ("layers", [[0], [1], [2], [3]]),
])
def test_layer_effects_match_omitting_each_group_in_cold_forwards(
    tiny_session: Any, trace: Any, groups: list[list[int]],
) -> None:
    """Restore pre-hook activations independently. Rescoping changes other layers' gains."""
    session = tiny_session
    register_vectors(session, "signal", "control")
    spec = CompareSpec(prompt="test", steering="0.2 signal{0,2-3} + 0.6 !control{1}", max_tokens=4, trace=trace)
    report = compare_replies(session, spec)
    assert [row.layers for row in report.effects] == groups
    assert report.model.n_layers == len(session.layers) == 4
    reply = report.replies[1]
    ids = [r.observed.token_id for r in reply.tokens]
    prompt = session.renderer.prepare_input(spec.prompt, stateless=True, system_prompt=None)
    inputs = torch.cat((prompt, prompt.new_tensor([ids[:-1]])), dim=1)
    snapshots: dict[torch.nn.Module, torch.Tensor] = {}

    def residual(out: Any) -> torch.Tensor:
        return out if isinstance(out, torch.Tensor) else out[0]

    def before(module: torch.nn.Module, args: Any, out: Any) -> None:
        snapshots[module] = residual(out).clone()

    def restore(module: torch.nn.Module, args: Any, out: Any) -> None:
        residual(out).copy_(snapshots.pop(module))

    for effect, omitted in zip(report.effects, groups, strict=True):
        with session.steering(spec.steering), torch.inference_mode(), ExitStack() as hooks:
            for layer in omitted:
                block = session.layers[layer]
                hooks.callback(block.register_forward_hook(before, prepend=True).remove)
                hooks.callback(block.register_forward_hook(restore).remove)
            logits = session.model(input_ids=inputs, use_cache=False).logits[0, -len(ids):].float()
            assert effect.without_top_ids == logits.argmax(-1).tolist()
            assert effect.without_top_text == [session.chat_traits.token_text(tid) for tid in effect.without_top_ids]
            assert effect.without_top_logprobs == pytest.approx(logits.log_softmax(-1).amax(-1).tolist(), abs=2e-6)
            assert effect.without_logprobs == pytest.approx(
                logits.log_softmax(-1)[torch.arange(len(ids)), ids].tolist(), abs=2e-6,
            )
    plain = compare_replies(session, spec.model_copy(update={"trace": "off"}))
    assert plain.effects == [] and plain.replies == report.replies


def test_omit_unit_preserves_the_other_write(tiny_session: Any) -> None:
    session = tiny_session
    register_vectors(session, "signal")
    spec = CompareSpec(prompt="Hi", steering="0.3 signal{0} + !L2/mlp3", max_tokens=4, trace="layers")
    report = compare_replies(session, spec)
    assert [row.layers for row in report.effects] == [[0], [2]]
    ids = [r.observed.token_id for r in report.replies[1].tokens]
    prompt = session.renderer.prepare_input(spec.prompt, stateless=True, system_prompt=None)
    for row, remaining in zip(report.effects, ("!L2/mlp3", "0.3 signal{0}"), strict=True):
        with session.steering(remaining):
            logits = session.token_replayer.response_logits(session.model, prompt, ids)
        assert row.without_logprobs == pytest.approx(
            logits.log_softmax(-1)[torch.arange(len(ids)), ids].tolist(), abs=2e-6,
        )


def test_only_active_band_equals_unsteered_on_steered_path(tiny_session: Any, curve: Any) -> None:
    spec = CompareSpec(prompt="hello", steering="0.3 curve%left", max_tokens=4, trace="bands")
    report = compare_replies(tiny_session, spec)
    effect, = report.effects
    assert effect.without_logprobs == [t.observed.logprobs[0] for t in report.replies[1].tokens]
    assert effect.without_top_ids == [t.top_ids[0] for t in report.replies[1].tokens]


def test_trace_respects_gate_window_and_cancellation(tiny_session: Any) -> None:
    register_vectors(tiny_session, "signal")
    spec = CompareSpec(prompt="test", steering="0.2 signal@after:2", max_tokens=4, trace="layers")
    report = compare_replies(tiny_session, spec)
    assert len(report.effects) == 4
    for row in report.effects:
        assert row.without_logprobs[:2] == pytest.approx(
            [t.observed.logprobs[0] for t in report.replies[1].tokens[:2]], abs=2e-6,
        )
    event = threading.Event()

    def stop(progress: str) -> None:
        if progress.startswith("Tracing"):
            event.set()

    rng = torch.get_rng_state()
    with pytest.raises(VerifyError, match="stopped"):
        compare_replies(tiny_session, spec, on_progress=stop, cancel=event)
    assert torch.equal(torch.get_rng_state(), rng)
    assert compare_replies(tiny_session, spec) == report


def test_preflight_rejects_missing_gates_and_overflow(tiny_session: Any) -> None:
    register_vectors(tiny_session, "signal")
    with pytest.raises(VerifyError, match="Attach the probes"):
        compare_replies(tiny_session, CompareSpec(prompt="hi", steering="signal@when:unavailable>0", trace="layers"))
    with pytest.raises(VerifyError, match="context"):
        compare_replies(tiny_session, CompareSpec(prompt="x" * 4200, instruction="Hi"))


def test_cancellation_and_failed_replay_restore_the_model(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    session = tiny_session
    register_vectors(session, "signal")
    spec = CompareSpec(prompt="hi", steering="0.2 signal", max_tokens=4)
    stop = threading.Event()
    with pytest.raises(VerifyError, match="stopped"):
        compare_replies(session, spec, on_progress=lambda _: stop.set(), cancel=stop)
    reference = compare_replies(session, spec)

    def invalid(model: Any, prompt: torch.Tensor, tokens: list[int]) -> torch.Tensor:
        return torch.full((len(tokens), 1), float("nan"))

    with monkeypatch.context() as patch:
        patch.setattr(session.token_replayer, "response_logits", invalid)
        with pytest.raises(VerifyError, match="nonfinite"):
            compare_replies(session, spec)
    assert compare_replies(session, spec) == reference


@pytest.mark.parametrize("patch", [
    {"prompt": " "}, {"max_tokens": 0}, {"max_tokens": 129}, {"temperature": float("nan")},
    {"temperature": True}, {"raw": 1}, {"seed": True}, {"instruction": "  "}, {"arbitrary": False},
    {"trace": "layers"}, {"trace": "invalid", "steering": "signal"}, {"steering": "   "},
])
def test_invalid_inputs(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CompareSpec.model_validate({"prompt": "p", "instruction": "i", **patch})


def test_prompt_only_json_sse_receipt_and_cli(
    tiny_session: Any, app_client: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from drowse.cli.verbs import experiment

    register_vectors(tiny_session, "signal")
    client = app_client(tiny_session, default_steering="0.4 signal")
    path = "/drowse/v1/verify/compare"
    body = {"prompt": "Hi", "instruction": "Respond with a number", "max_tokens": 2}
    expected = compare_replies(tiny_session, CompareSpec.model_validate(body)).model_dump(mode="json")
    assert expected["conditions"] == ["base", "prompted"]
    assert client.post(path, json=body).json() == expected
    traced = client.post(path, json={**body, "trace": "bands", "steering": "0.4 signal"})
    assert [row["layers"] for row in traced.json()["effects"]] == [[0, 1], [2], [3]]
    assert client.post(path, json={"prompt": "hi"}).status_code == 400
    assert client.post(path, json={**body, "secret_extra": 3}).status_code == 400
    headers = {"Accept": "text/event-stream", "X-Drowse-Request-Id": "paired"}
    stream = client.post(path, json=body, headers=headers)
    assert "event: progress" in stream.text
    assert json.loads(stream.text.split("event: done\ndata: ")[1]) == expected
    assert client.get("/drowse/v1/operations/paired").json()["result"] == expected
    assert client.post(path, json=body, headers=headers).status_code == 409
    monkeypatch.setattr(experiment, "open_session", lambda args, **kw: nullcontext(tiny_session))
    path_out = tmp_path / "comparison.json"
    web = tmp_path / "comparison.html"
    blind = tmp_path / "blind.html"
    main(["experiment", "compare", "m", "Hi", "--instruction", body["instruction"], "--max-tokens", "2",
          "-j", "-o", str(path_out), "--html", str(web), "--blind-html", str(blind)])
    assert 'id="report-data">' in web.read_text()
    assert '<div id="viewer" data-blind>' in blind.read_text()
    assert blind.read_text().replace('<div id="viewer" data-blind>', '<div id="viewer">') == web.read_text()
    assert json.loads(capsys.readouterr().out) == expected == json.loads(path_out.read_text())
    main(["experiment", "compare", "m", "--spec", str(path_out), "-j"])
    assert json.loads(capsys.readouterr().out) == expected
    main(["experiment", "compare", "m", "--spec", str(path_out), "--trace", "bands", "-S", "0.4 signal"])
    assert "largest change" in capsys.readouterr().out
    with pytest.raises(SystemExit) as conflict:
        main(["experiment", "compare", "m", "--spec", str(path_out), "--html", str(web), "-o", str(web)])
    assert conflict.value.code == 2 and 'id="report-data">' in web.read_text()
    with pytest.raises(SystemExit) as conflict:
        main(["experiment", "compare", "m", "--spec", str(path_out), "--html", str(web), "--blind-html", str(web)])
    assert conflict.value.code == 2


def test_portable_report_is_inert_and_recoverable(tiny_session: Any) -> None:
    import base64
    import hashlib
    import re

    from drowse.web.report import render_study_html

    payload = '</script><script>alarm()</script> \U0001f60e " $& __DROWSE_STUDY_DATA__'
    report = compare_replies(tiny_session, CompareSpec(prompt=payload, instruction="Be brief", max_tokens=2))
    html = render_study_html(report)
    assert payload not in html and "<script>alarm()" not in html
    data = html.split('<script type="application/json" id="report-data">')[1].split("</script>")[0]
    assert json.loads(data) == report.model_dump(mode="json")
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(scripts) == 1
    digest = base64.b64encode(hashlib.sha256(scripts[0].encode()).digest()).decode("ascii")
    assert f"script-src 'sha256-{digest}'" in html and "default-src 'none'" in html
    assert '<script src=' not in html


def test_render_saved_comparison_without_model(
    tiny_session: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from drowse.cli.verbs import experiment
    from drowse.web.report import render_study_html

    register_vectors(tiny_session, "signal")
    spec = CompareSpec(prompt="</script> Hi", steering="0.3 signal", instruction="Answer", trace="bands", max_tokens=3)
    report = compare_replies(tiny_session, spec)
    source, html, blind = (tmp_path / name for name in ("run.json", "run.html", "blind.html"))
    original = json.dumps({**report.model_dump(mode="json"), "future_field": "ignored"})
    source.write_text(original)
    monkeypatch.setattr(experiment, "open_session", lambda *a, **kw: pytest.fail("offline rendering opened a model"))
    command = ["experiment", "report", str(source)]
    main([*command, "--html", str(html), "--blind-html", str(blind)])
    assert html.read_text() == render_study_html(report)
    assert blind.read_text() == render_study_html(report, blind=True)
    for invalid in (
        command, [*command, "--html", str(source)], [*command, "--html", str(html), "--blind-html", str(html)],
        ["experiment", "compare", "m", "--spec", str(source), "--html", str(source)],
    ):
        with pytest.raises(SystemExit) as failure:
            main(invalid)
        assert failure.value.code == 2 and source.read_text() == original
    for key in ("format_version", "replies", "logprobs", "trace", "not_finite", "setup"):
        bad = report.model_dump(mode="json")
        if key == "format_version":
            del bad["format_version"]
        elif key == "replies":
            bad["replies"].pop()
        elif key == "logprobs":
            bad["replies"][0]["tokens"][0]["observed"]["logprobs"].pop()
        elif key == "trace":
            bad["effects"][0]["without_top_ids"].pop()
        elif key == "not_finite":
            bad["replies"][0]["mean_kl"] = float("nan")
        else:
            bad = bad["spec"]
        source.write_text(json.dumps(bad))
        with pytest.raises(SystemExit) as failure:
            main([*command, "--html", str(html)])
        assert failure.value.code == 2 and html.read_text() == render_study_html(report)
