from typing import Any
import hashlib
import json
import random
import subprocess
import sys
from types import SimpleNamespace

import pytest

from drowse.compile_out import compile_probe_out, emit
from tests.support.sessions import register_vectors


def test_compiler(monkeypatch: Any, tmp_path: Any):
    texts = [f"def f{i}(x):\n" + "    if x:\n        return 1\n" * (i % 4) + "    return 0" for i in range(100)]
    scores = [float(t.count("if x")) for t in texts]
    coords = [{"L1.0": s} for s in scores]
    monkeypatch.setattr("drowse.compile_out.distill._teacher", lambda *_: (scores, coords, [1], 10.0))
    host: Any = SimpleNamespace(model_id="test")
    report = compile_probe_out(host, "truth", texts, labels=[int(s >= 2) for s in scores], max_weights=3)
    assert report.domain == "code"
    assert report.tier1.heldout_auroc is not None and report.tier1.heldout_auroc > 0.90 and not report.tier1_saturated
    assert report.tier2.heldout_r2 == pytest.approx(1)
    assert len(report.tier1.weights) <= 2
    emit(report, tmp_path)
    receipt = json.loads((tmp_path / "guard.json").read_text())
    digest = receipt.pop("sha256")
    assert digest == hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    data = json.dumps(texts)
    python = subprocess.check_output(
        [
            sys.executable,
            "-IS",
            "-c",
            """
import sys,json,runpy
score=runpy.run_path('scanner.py')['score']
print(json.dumps(list(map(score,json.load(sys.stdin)))))
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
""",
        ],
        input=data,
        cwd=tmp_path,
        text=True,
    )
    js = subprocess.check_output(
        [
            "node",
            "--input-type=module",
            "-e",
            """
import score from './scanner.mjs';
import fs from 'node:fs';
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(score)));
""",
        ],
        input=data,
        cwd=tmp_path,
        text=True,
    )
    expected = [report.score(t) for t in texts]
    assert json.loads(python) == pytest.approx(expected, abs=1e-6)
    assert json.loads(js) == pytest.approx(expected, abs=1e-6)
    random.Random(1).shuffle(scores)
    assert compile_probe_out(host, "truth", texts).tier1_saturated


def test_real_teacher(tiny_session: Any):
    register_vectors(tiny_session, "truth")
    texts = [f"Perhaps it is {i}" for i in range(16)]
    report = compile_probe_out(tiny_session, "truth", texts)
    assert report.teacher_microseconds_per_doc > 0
    assert report.tier2.weights
    assert not tiny_session.monitor.probe_names
    assert tiny_session.tree.active_node_id == tiny_session.tree.root_id


def test_heldout_never_selects_or_scales(monkeypatch: Any):
    texts = [f"Maybe {'word ' * (1 + i)}" for i in range(30)]
    scores = [float(i) for i in range(len(texts))]
    coords = [{"L1.0": s} for s in scores]
    monkeypatch.setattr("drowse.compile_out.distill._teacher", lambda *_: (scores, coords, [1], 10.0))
    host: Any = SimpleNamespace(model_id="test")
    before = compile_probe_out(host, "test", texts)
    for i in before.heldout_indices:
        texts[i] = "def f():\n    return 42\n" * 50
        scores[i] = 1e6
        coords[i]["L1.0"] = -1e6
    after = compile_probe_out(host, "test", texts)
    assert before.domain == after.domain == "prose"
    for a, b in [(before.tier1, after.tier1), (before.tier2, after.tier2)]:
        assert (a.bias, a.weights) == (b.bias, b.weights)
    assert after.tier1_saturated


@pytest.mark.parametrize("domain", ["code", "prose", "trace"])
def test_portable_features(domain: str, monkeypatch: Any, tmp_path: Any):
    from dataclasses import replace
    from drowse.compile_out.features import features

    examples = [
        "def f(x):\n    try:\n        if x:\n            return x\n    except Exception:\n        pass",
        "async def run():\r\n\tfor x in a:\r\n\t\traise ValueError('if:') # error",
        "Perhaps it might work? Maybe not… 🔬! Definitely, yes.",
        "user: hi\nassistant: tool_call\nerror\nretry\nerror\npassed",
    ]
    coords = [{"L1.0": float(i)} for i in range(4)]
    monkeypatch.setattr("drowse.compile_out.distill._teacher", lambda *_: ([0, 1, 2, 3], coords, [1], 10))
    host: Any = SimpleNamespace(model_id="test")
    report = compile_probe_out(host, "truth", examples, domain=domain)
    # Exercise every feature, even if OMP wouldn't select it on this tiny corpus.
    coefficients = {name: 1.0 / (i + 1) for i, name in enumerate(features("", domain))}
    report = replace(report, tier1=replace(report.tier1, weights=coefficients))
    emit(report, tmp_path)
    source = "import score from './scanner.mjs'; console.log(JSON.stringify(" + json.dumps(examples) + ".map(score)));"
    output = subprocess.check_output(["node", "--input-type=module", "-e", source], cwd=tmp_path)
    assert json.loads(output) == pytest.approx([report.score(t) for t in examples], abs=1e-6)


def test_constant_teacher_and_bias_only_budget(monkeypatch: Any):
    texts = ["word " * i for i in range(1, 11)]
    scores = [2.0] * len(texts)
    coords = [{"L1.0": float(i)} for i in range(len(texts))]
    monkeypatch.setattr("drowse.compile_out.distill._teacher", lambda *_: (scores, coords, [1], 10.0))
    host: Any = SimpleNamespace(model_id="test")
    constant = compile_probe_out(host, "truth", texts)
    assert constant.fidelity is None and constant.tier1_saturated
    for tier in (constant.tier1, constant.tier2):
        assert tier.bias == 2 and not tier.weights
        assert tier.heldout_r2 is tier.heldout_spearman is tier.heldout_auroc is None
    json.dumps(constant.to_dict(), allow_nan=False)

    scores[:] = [float(i) for i in range(len(texts))]
    report = compile_probe_out(host, "truth", texts, labels=[1] * len(texts), max_weights=1)
    assert report.teacher_auroc is None and report.fidelity_metric == "R²"
    assert report.fidelity is not None
    mean = sum(s for i, s in enumerate(scores) if i not in report.heldout_indices) / report.train_count
    for tier in (report.tier1, report.tier2):
        assert tier.heldout_auroc is None and tier.heldout_spearman is None
        assert not tier.weights and tier.bias == pytest.approx(mean)
    json.dumps(report.to_dict(), allow_nan=False)
