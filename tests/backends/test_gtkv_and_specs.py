import asyncio
import copy
import hashlib
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from drowse.adapters.loader import Adapter, Factors
from drowse.adapters.runtime import Mount
from drowse.backends import BackendError, BackendUnavailableError, MLXBackend, ModelBackend, mlx
from drowse.backends.gtkv import GTKVPolicy, PackedKV, pack_kv_gt4, unpack_kv_gt4
from drowse.backends.gtvq4d_spec import BROWSER_BUDGET_BYTES, validate_manifest
from drowse.backends.mlx.session import MLXSessionModel
from drowse.backends.mlx_backend import MLXCache, MLXLoRA, _compressed_cache, _rope_check
from drowse.backends.modal_proxy import ModalProxy
from drowse.errors import MemorySurgeryError
from drowse.loom.replay import ReplaySegment, _forward, capture_pooled
from drowse.memory.lineage import CacheLineageKey, token_ids, verify_cold_replay_parity
from drowse.session.session import DrowseSession
from tests.steering.test_program_conformance import _plan


@pytest.mark.parametrize("group", [32, 64])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_gt_kv(group: int, dtype: Any) -> None:
    rng = np.random.default_rng(43)
    policy = GTKVPolicy(group)
    shape = (2, 4, 32, 128)
    # Temporally and spatially smooth K/V, with Gaussian perturbations.
    smooth = np.sin(np.arange(np.prod(shape)).reshape(shape) / 512) + rng.normal(0, 0.01, shape)
    correlated = rng.normal(size=(*shape[:-1], 1)) + rng.normal(0, 0.005, shape)
    # Track independent white noise separately. Its error exceeds 6% for
    # this scalar grid even though smooth and correlated keys pass.
    for x, bound in ((smooth, 0.06), (correlated, 0.02), (rng.normal(size=shape), 0.09), (np.zeros(shape), 0.06)):
        x = x.astype(dtype)
        packed = pack_kv_gt4(x, policy)
        assert x.size * 2 / packed.nbytes >= 3.5
        assert packed.scales.dtype == np.float16
        y = unpack_kv_gt4(packed)
        assert y.dtype == dtype and x.shape == y.shape
        error = np.linalg.norm(y.astype(float) - x) / max(1.0, np.linalg.norm(x.astype(float)))
        assert error < bound
        torch_packed = pack_kv_gt4(torch.from_numpy(x), policy)
        assert torch_packed.nbytes == packed.nbytes
        np.testing.assert_array_equal(unpack_kv_gt4(torch_packed).numpy(), y)
    keys = [
        CacheLineageKey.build(loaded_model_fingerprint="m", kv_policy_digest=GTKVPolicy(g).kv_policy_digest)
        for g in (32, 64)
    ]
    keys.append(CacheLineageKey.build(loaded_model_fingerprint="m"))
    assert len({key.digest() for key in keys}) == 3


def test_empty_kv_sequence() -> None:
    data = np.empty((1, 2, 0, 32), dtype=np.float32)
    for x in (data, torch.from_numpy(data)):
        packed = pack_kv_gt4(x)
        assert packed.nbytes == 0
        restored = unpack_kv_gt4(packed)
        assert restored.shape == x.shape and restored.dtype == x.dtype


def test_manifest() -> None:
    blob = bytes(128)
    shard = dict(entries=16, dim=4, bytes=len(blob), path="code.bin", sha256=hashlib.sha256(blob).hexdigest())
    manifest: dict[str, Any] = dict(
        weight_format="gt-vq4d-v1",
        codebooks=[shard],
        active_ram_bytes=BROWSER_BUDGET_BYTES,
        calibration=dict(method="H_GT + LEACE", loop_passes=2, loop_scales=[1.0, 0.5], leace_rank=4),
    )
    valid = validate_manifest(manifest, {"code.bin": blob})
    assert valid.codebooks[0].entries == 16
    for changes in [
        dict(unknown=True),
        dict(codebooks=[dict(shard, unknown=True)]),
        dict(calibration=dict(manifest["calibration"], unknown=True)),
        dict(calibration=dict(manifest["calibration"], loop_scales=[1.0, float("nan")])),
        dict(calibration=dict(manifest["calibration"], loop_scales=[1.0, float("inf")])),
        dict(codebooks=[dict(shard, dim=3)]),
        dict(active_ram_bytes=BROWSER_BUDGET_BYTES + 1),
        dict(codebooks=[dict(shard, sha256="f" * 64)]),
    ]:
        with pytest.raises(BackendError) as error:
            validate_manifest(dict(manifest, **changes), {"code.bin": blob})
        assert error.value.user_message()[0] == 422


def test_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, drowse.backends; assert not {'mlx','mlx.core','mlx_lm'} & sys.modules.keys()",
        ],
        check=True,
    )
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    with pytest.raises(BackendUnavailableError, match=r"drowse.ai\[mlx\]") as error:
        MLXBackend("unused")
    assert error.value.user_message()[0] == 503


def test_torch_backend(tiny_session: Any) -> None:
    backend = tiny_session.backend
    assert isinstance(backend, ModelBackend)
    assert backend.model_info().n_layers == tiny_session.model_info["num_layers"]
    step = backend.forward_step([[1, 2]], capture_layers=(0,))
    assert step.residuals[0].shape[1] == 2
    snap = backend.prefix_cache_snapshot(step.kv_cache)
    backend.forward_step([[1]], kv_cache=step.kv_cache)
    assert backend.prefix_cache_restore(step.kv_cache, snap).get_seq_length() == 2


def test_torch_capture_bounds(tiny_session: Any) -> None:
    for layer in (-1, len(tiny_session.layers), True):
        with pytest.raises(BackendError, match="Capture layer") as error:
            tiny_session.backend.forward_step([[1]], capture_layers=(layer,))
        assert error.value.user_message()[0] == 422


def test_torch_legacy_cache_positions(tiny_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    projection = torch.nn.Identity()
    cache = ((torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1)),)

    def forward(input_ids: torch.Tensor, **kwargs: Any) -> Any:
        return SimpleNamespace(logits=projection(input_ids.float().unsqueeze(-1)), past_key_values=cache)

    monkeypatch.setattr(tiny_session.model, "forward", forward)
    key = (0, "q_proj")
    pair = Factors(torch.ones(1, 1), torch.ones(1, 1), 1.0)
    adapter = Adapter("test", "hash", "test", {key: pair}, {key: "q_proj"})
    for positions, expected in [((), [1, 2]), ((2,), [2, 2]), (None, [2, 4])]:
        mount = Mount(adapter, {key: projection}, positions=positions)
        step = tiny_session.backend.forward_step([[1, 2]], kv_cache=cache, adapters=[mount])
        assert step.logits.flatten().tolist() == expected


class _Cache:
    def __init__(self):
        self.keys = self.values = None
        self.offset = 0

    def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
        self.offset += keys.shape[2]
        self.keys = keys if self.keys is None else np.concatenate([self.keys, keys], axis=2)
        self.values = values if self.values is None else np.concatenate([self.values, values], axis=2)
        return self.keys, self.values


class _Dtype:
    def __reduce__(self) -> Any:
        raise TypeError("cannot pickle 'mlx.core.Dtype' object")


@pytest.mark.parametrize("array", [np.asarray, torch.as_tensor])
def test_packed_snapshot_isolation(array: Any) -> None:
    backend = MLXBackend.__new__(MLXBackend)
    policy = backend.kv_policy = GTKVPolicy()
    packed = replace(pack_kv_gt4(array(np.ones((1, 1, 2, 32), dtype=np.float32)), policy), dtype=_Dtype())
    clone = copy.deepcopy(packed)
    live = MLXCache([SimpleNamespace(keys=packed, values=packed, offset=2)], policy.kv_policy_digest, 2)
    snap = backend.prefix_cache_snapshot(live)
    live.layers[0].offset = live.length = 3
    packed.codes[...] = 0
    restored = backend.prefix_cache_restore(live, snap)
    restored.layers[0].keys.scales[...] = 0
    restored.layers[0].offset = restored.length = 4
    assert snap.length == snap.layers[0].offset == 2
    for saved in (clone, snap.layers[0].keys):
        assert saved.dtype is packed.dtype and saved.policy is policy
        assert saved.codes.any() and saved.scales.any()


def test_device_cache() -> None:
    cache = _compressed_cache(np, _Cache, GTKVPolicy())
    x = np.ones((1, 2, 3, 32), dtype=np.float16)
    cache.update_and_fetch(x, x)
    k, v = cache.update_and_fetch(x, x)
    assert cache.offset == 6
    assert k.shape == v.shape == (1, 2, 6, 32)
    assert cache.keys.nbytes * 3.5 <= k.nbytes


class _Projection:
    weight = np.eye(8)

    def __call__(self, x: Any) -> Any:
        return x


class _Block:
    def __init__(self):
        self.proj = _Projection()

    @property
    def readonly(self) -> _Projection:
        return self.proj

    def __call__(self, x: Any) -> Any:
        return self.proj(x)


class _Decoder:
    def __init__(self):
        self.layers = [_Block(), _Block()]

    def __call__(self, ids: Any, cache: Any) -> Any:
        h = np.eye(8, dtype=np.float32)[ids % 8]
        for layer in self.layers:
            h = layer(h)
        return np.pad(h, ((0, 0), (0, 0), (0, 248)))

    def parameters(self) -> Any:
        return []


@pytest.fixture
def mlx_decoder(monkeypatch: pytest.MonkeyPatch, tiny_session: Any) -> _Decoder:
    def rope(x: Any, d: int, *, offset: Any, **kwargs: Any) -> Any:
        return x + np.array(offset).reshape(-1, 1, 1, 1)

    mx = SimpleNamespace(
        **{
            **vars(np),
            "__version__": "0.32.1",
            "eval": lambda *args: None,
            "fast": SimpleNamespace(rope=rope),
            "allclose": lambda a, b, **kw: np.bool_(np.allclose(a, b, **kw)),
        }
    )
    assert _rope_check(mx, True) and _rope_check(mx, False)
    decoder = _Decoder()
    config = dict(model_type="qwen3", hidden_size=8, vocab_size=256, num_hidden_layers=2, quantization={"bits": 4})
    lm = SimpleNamespace(
        load=lambda *args, **kwargs: (decoder, SimpleNamespace(_tokenizer=tiny_session.tokenizer), config)
    )
    cache = SimpleNamespace(KVCache=_Cache, make_prompt_cache=lambda model: [_Cache(), _Cache()])
    monkeypatch.setattr(mlx, "dependencies", lambda: (mx, lm, cache, list))
    return decoder


def test_replay_requests_one_logit_row() -> None:
    class Model(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor, *, use_cache: bool, logits_to_keep: int) -> None:
            assert logits_to_keep == 1 and not use_cache

    _forward(Model(), torch.tensor([[1, 2]]))


@pytest.mark.parametrize("policy", [None, GTKVPolicy()])
def test_mlx_skip_logits(mlx_decoder: _Decoder, tmp_path: Any, policy: GTKVPolicy | None) -> None:
    backend = MLXBackend(str(tmp_path), kv_policy=policy)
    evaluate = backend.mx.eval = Mock()
    cache = backend.new_cache()
    x = np.ones((1, 1, 2, 32), dtype=np.float32)
    layer = cache.layers[0]
    layer.update_and_fetch(x, -x)
    buffers = [layer.keys, layer.values]
    if policy:
        buffers = [array for packed in buffers for array in (packed.codes, packed.scales)]
    else:
        cache.layers[1] = SimpleNamespace(state=(None, x))
        buffers.append(x)
    for eval_cache in (True, False):
        step = backend.forward_step(
            [[1, 2]], kv_cache=cache, capture_layers=(0,), logits_to_keep=0, eval_cache=eval_cache
        )
        assert step.logits is None
        expected = [step.residuals[0], *(buffers if eval_cache else [])]
        evaluate.assert_called_once()
        assert list(map(id, evaluate.call_args.args)) == list(map(id, expected))
        evaluate.reset_mock()
    assert backend.forward_step([[1]], logits_to_keep=0, eval_cache=False).logits is None
    evaluate.assert_not_called()
    step = backend.forward_step([[1, 2]], logits_to_keep=1, capture_layers=(1,))
    assert step.logits.shape == (1, 1, 256) and step.logits[0, 0, 2] == 1
    evaluate.assert_called_once_with(step.logits, step.residuals[1])
    assert backend.forward_step([[1, 2]], logits_to_keep=3).logits.shape == (1, 2, 256)


def test_mlx_empty_and_hybrid_cache_eval(mlx_decoder: _Decoder, tmp_path: Any) -> None:
    class EmptyQuantizedKVCache(_Cache):
        @property
        def state(self) -> Any:
            raise TypeError("empty quantized cache")

    class CacheList:
        def __init__(self, *caches: Any):
            self.caches = caches

        @property
        def state(self) -> Any:
            return [cache.state for cache in self.caches]

    backend = MLXBackend(str(tmp_path))
    evaluate = backend.mx.eval = Mock()
    cache = backend.new_cache()
    x, y = np.ones(2), np.zeros(2)
    cache.layers = [EmptyQuantizedKVCache(), CacheList(_Cache(), SimpleNamespace(state=[x, None, y]))]
    backend.forward_step([[1]], kv_cache=cache, logits_to_keep=0)
    evaluate.assert_called_once_with(x, y)


@pytest.mark.parametrize("invalid", [-1, True, False, 1.5, "1"])
def test_mlx_invalid_logit_count(mlx_decoder: _Decoder, tmp_path: Any, invalid: Any) -> None:
    backend = MLXBackend(str(tmp_path))
    with pytest.raises(BackendError, match="logits_to_keep"):
        backend.forward_step([[1]], logits_to_keep=invalid)
    model = MLXSessionModel(backend)
    with pytest.raises(BackendError, match="logits_to_keep must be a non-negative integer"):
        model(torch.tensor([[1]]), logits_to_keep=invalid)


def test_mlx_clear_cache(mlx_decoder: _Decoder, tmp_path: Any) -> None:
    backend = MLXBackend(str(tmp_path))
    model = MLXSessionModel(backend)
    model.clear_cache()
    old, new = Mock(), Mock()
    backend.mx.metal = SimpleNamespace(clear_cache=old)
    model.clear_cache()
    backend.mx.clear_cache = new
    model.clear_cache()
    old.assert_called_once_with()
    new.assert_called_once_with()


def test_mlx_chunked_logit_tail(mlx_decoder: _Decoder, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = MLXBackend(str(tmp_path))
    model = MLXSessionModel(backend)
    forward = Mock(wraps=backend.forward_step)
    monkeypatch.setattr(backend, "forward_step", forward)
    ids = torch.arange(1100).unsqueeze(0)
    full = model(ids).logits
    assert full.shape == (1, 1100, 256)
    assert [c.kwargs["logits_to_keep"] for c in forward.call_args_list] == [None, None, None]
    for keep, chunks in [(1, [0, 0, 1]), (76, [0, 0, 76]), (99, [0, 23, 76]), (1500, [512, 512, 76])]:
        forward.reset_mock()
        result = model(ids, logits_to_keep=keep)
        assert [c.kwargs["logits_to_keep"] for c in forward.call_args_list] == chunks
        assert torch.equal(result.logits, full[:, -keep:])
        assert result.past_key_values.length == 1100


def test_mlx_pooled_replay(mlx_decoder: _Decoder, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = MLXBackend(str(tmp_path))
    model = MLXSessionModel(backend)
    layers: Any = model.model.layers
    model.overlays = (MLXLoRA(0, "proj", np.eye(8), np.eye(8), 0.5, positions=(525,)),)
    ids = torch.arange(1200).unsqueeze(0)
    segments = [ReplaySegment(7, 1150, False, 0)]

    def replay(pool: int, steering: Any = None) -> dict[int, torch.Tensor]:
        return capture_pooled(
            model, layers, ids, layer_indices=[0, 1], pool_index=pool, segments=segments, steering=steering
        )

    # A steering manager forces the normal hook path, including the last chunk.
    expected = replay(532, model.steering)
    assert expected[0].max() == 1.5
    forward = Mock(wraps=backend.forward_step)
    monkeypatch.setattr(backend, "forward_step", forward)
    evaluate = backend.mx.eval = Mock()
    actual = replay(532)
    assert actual.keys() == expected.keys()
    for i, row in actual.items():
        assert torch.equal(row, expected[i]) and row.dtype == torch.float32 and row.device.type == "cpu"
    first, last = forward.call_args_list
    assert first.kwargs["capture_layers"] == () and first.kwargs["eval_cache"] is True
    assert last.kwargs["capture_layers"] == (0, 1) and last.kwargs["eval_cache"] is False
    assert last.kwargs["kv_cache"].length == 1024
    for call in (first, last):
        assert call.kwargs["logits_to_keep"] == 0 and call.kwargs["adapters"] is model.overlays
    assert [a.shape for call in evaluate.call_args_list for a in call.args] == [(1, 512, 8)] * 2 + [(8,)] * 2
    for pool in (6, 1150):
        assert replay(pool) == {}
    with pytest.raises(ValueError, match="at least one layer"):
        capture_pooled(model, layers, ids, layer_indices=[], pool_index=532, segments=segments, steering=None)
    for bad_ids, pool, wanted in [(ids[0], 0, [0]), (ids[:, :0], 0, [0]), (ids, 1200, [0]), (ids, 0, [])]:
        with pytest.raises(BackendError):
            model.capture_pooled(bad_ids, pool_index=pool, layer_indices=wanted)

    assert not model.steering.is_active
    model.steering.install(_plan("loop"), layers, torch.device("cpu"), torch.float32)
    assert model.steering.is_active and not model.steering.hooks
    assert model.capture_pooled(ids, layer_indices=[0], pool_index=532) is None
    forward.reset_mock()
    steered = replay(532)
    assert [c.kwargs["logits_to_keep"] for c in forward.call_args_list] == [0, 0, 1]
    assert not torch.equal(steered[0], actual[0])
    with pytest.raises(RuntimeError, match="interrupted"), model.steering.omit_writes([0]):
        assert torch.equal(replay(532)[0], actual[0])
        raise RuntimeError("interrupted")
    for i, row in replay(532, model.steering).items():
        assert torch.equal(steered[i], row)
    model.steering.clear_all()
    assert not model.steering.is_active


@pytest.mark.parametrize("policy", [None, GTKVPolicy()])
def test_mlx_parity(mlx_decoder: _Decoder, monkeypatch: pytest.MonkeyPatch, tmp_path: Any,
                    app_client: Any, policy: GTKVPolicy | None) -> None:
    def forward(self: _Decoder, ids: Any, cache: Any) -> Any:
        # Depend on all preceding tokens so dropping the prefix changes the logits.
        x = np.eye(32, dtype=np.float32)[ids][:, None]
        for layer in cache:
            keys, _ = layer.update_and_fetch(x, x)
            if isinstance(layer.keys, PackedKV):
                layer.keys = replace(layer.keys, dtype=_Dtype())
            x = keys.cumsum(axis=2)[:, :, -ids.shape[1]:]
        return np.pad(x[:, 0], ((0, 0), (0, 0), (0, 224)))

    monkeypatch.setattr(type(mlx_decoder), "__call__", forward)
    with DrowseSession.from_pretrained(str(tmp_path), backend="mlx", probes=[], kv_policy=policy) as session:
        result = verify_cold_replay_parity(session, [1, 2], [3, 4])
        assert result["max_abs_logit_diff"] == 0 and result["top1_match"]
        response = app_client(session).post("/drowse/v1/memory/parity", json={"prompt_prefix": [1, 2], "suffix": [3, 4]})
        assert response.status_code == 200 and response.json() == result
        with pytest.raises(MemorySurgeryError, match="valid token IDs"):
            token_ids(session, [256])
    with pytest.raises(MemorySurgeryError, match="vocabulary size"):
        token_ids(SimpleNamespace(model=object()), [1])


def test_mlx_on_cpu(mlx_decoder: _Decoder, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from drowse.session import engine

    decoder = mlx_decoder
    backend = MLXBackend(str(tmp_path))
    assert isinstance(backend, ModelBackend)
    overlay = MLXLoRA(0, "proj", np.eye(8), np.eye(8), 0.5)
    for layer, target in [
        (-1, "proj"), (2, "proj"), (0, ""), (0, "missing.proj"), (0, "missing"), (0, "proj.weight"), (0, "readonly")
    ]:
        with pytest.raises(BackendError):
            backend.forward_step([[1]], adapters=[MLXLoRA(layer, target, overlay.a, overlay.b, 1.0)])
    step = backend.forward_step([[1]], capture_layers=(0,), adapters=[overlay])
    assert step.residuals[0][0, 0, 1] == 1.5
    assert backend.forward_step([[1]]).logits[0, 0, 1] == 1
    program = _plan("loop").program
    backend.install_program(program)
    actual = backend.forward_step([[1]], capture_layers=(0,)).residuals[0]
    expected, _ = program.reference_residual(0, np.eye(8)[1:2], program.frame(), [None] * len(program.state_lens))
    np.testing.assert_allclose(actual[0], expected, atol=1e-4)
    backend.clear_program()
    snapshot = backend.prefix_cache_snapshot(step.kv_cache)
    backend.kv_policy = GTKVPolicy()
    with pytest.raises(BackendError, match="policy mismatch"):
        backend.prefix_cache_restore(None, snapshot)
    assert all(type(block) is _Block for block in decoder.layers)
    decode = Mock(wraps=engine.generate_steered)
    monkeypatch.setattr(engine, "generate_steered", decode)
    with DrowseSession.from_pretrained(str(tmp_path), backend="mlx", probes=[], max_tokens=2) as s:
        result = s.generate("hello", stateless=True)
        assert decode.call_args.kwargs["steering_active"] is False
        assert result is not None
        assert s.backend.backend_name == "mlx"
        from tests.support.sessions import register_vectors

        from safetensors.torch import save_file

        path = tmp_path / "adapters.safetensors"
        save_file({"model.layers.0.proj.lora_a": torch.eye(8), "model.layers.0.proj.lora_b": torch.eye(8)}, str(path))
        (tmp_path / "adapter_config.json").write_text('{"lora_parameters":{"scale":1.5}}')
        s.adapters.load(path, name="overlay")
        assert s.model(input_ids=torch.tensor([[1]])).logits[0, 0, 1] == 2.5
        s.adapters.unload("overlay")
        assert s.model(input_ids=torch.tensor([[1]])).logits[0, 0, 1] == 1.0
        assert s.model(input_ids=torch.ones((1, 513), dtype=torch.long), logits_to_keep=1).past_key_values.length == 513
        register_vectors(s, "mlxtest")
        with s.steering("0.5 mlxtest"):
            assert s.generate("hello", stateless=True) is not None
            assert decode.call_args.kwargs["steering_active"] is True


@pytest.mark.mlx
@pytest.mark.gpu
def test_live_mlx() -> None:
    if not (model := os.getenv("DROWSE_TEST_MLX_MODEL")):
        pytest.skip("Set DROWSE_TEST_MLX_MODEL for the live decoder smoke test")
    backend = MLXBackend(model)
    assert backend.health()["rope_canary_ok"]
    assert backend.forward_step([[1]]).logits.shape[-1] == backend.info.vocab_size


def test_modal_proxy(caplog: pytest.LogCaptureFixture) -> None:
    for origin in ("http://remote", "https://a@b", "https://example.org/path", "https://example.org?token=x"):
        with pytest.raises(BackendError):
            ModalProxy(origin, "key")

    def respond(req: httpx.Request) -> httpx.Response:
        assert req.headers["authorization"] == "Bearer test-remote-key"
        assert req.url.host == "proxy.modal.run"
        return httpx.Response(200, json={"backend": "torch"})

    proxy = ModalProxy("https://proxy.modal.run", "test-remote-key")
    with TestClient(
        proxy.create_app(web=False, transport=httpx.MockTransport(respond)),
        base_url="http://localhost",
        raise_server_exceptions=False,
    ) as c:
        path = "/drowse/v1/session/health"
        denied = c.get(path, headers={"Authorization": "Bearer drowse_audit_v1_fake"})
        assert denied.status_code == 403
        assert denied.json()["detail"] == "Unknown or expired audit ticket"
        assert c.get(path, headers={"Origin": "https://wrong.test"}).status_code == 403
        assert c.get(path).json()["backend"] == "torch"
    assert "test-remote-key" not in caplog.text + repr(proxy)


@pytest.mark.parametrize("abort_at", ["http.response.start", "http.response.body"])
def test_modal_proxy_aborted_stream(abort_at: str) -> None:
    closed: list[str] = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"chunk"

        async def aclose(self) -> None:
            closed.append("body")

    class Transport(httpx.MockTransport):
        async def aclose(self) -> None:
            closed.append("client")

    async def scenario() -> None:
        transport = Transport(lambda req: httpx.Response(200, stream=Body()))
        app = ModalProxy("https://proxy.modal.run", "key").create_app(web=False, transport=transport)
        scope: Any = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "GET", "scheme": "http", "path": "/drowse/v1/session/health",
            "query_string": b"", "headers": [(b"host", b"localhost")],
        }
        incoming: asyncio.Queue[Any] = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": b""})

        async def send(message: Any) -> None:
            if message["type"] == abort_at:
                raise OSError("disconnected")

        async with app.router.lifespan_context(app):
            with pytest.raises(ClientDisconnect):
                await app(scope, incoming.get, send)
            assert closed == ["body"]
        assert closed == ["body", "client"]

    asyncio.run(scenario())


def test_modal_proxy_socket_failure(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    async def frames() -> AsyncIterator[str]:
        yield "frame"
        raise RuntimeError("upstream failed")

    upstream = AsyncMock()
    upstream.__aiter__.side_effect = frames
    connection = AsyncMock()
    connection.__aenter__.return_value = upstream
    monkeypatch.setattr("drowse.backends.modal_proxy.FixedOrigin", Mock(return_value=connection))
    app = ModalProxy("https://proxy.modal.run", "key").create_app(web=False)
    with TestClient(app, base_url="http://localhost") as client:
        with client.websocket_connect("/drowse/v1/sessions/default/stream") as ws:
            assert ws.receive_text() == "frame"
            assert ws.receive()["code"] == 1011
    assert "RuntimeError" in caplog.text


def test_modal_proxy_socket_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    from websockets.asyncio.client import connect

    upstream = AsyncMock()
    upstream.__aiter__.return_value = ["frame"]
    monkeypatch.setattr(connect, "__aenter__", AsyncMock(return_value=upstream))
    monkeypatch.setattr(connect, "__aexit__", AsyncMock(return_value=False))
    app = ModalProxy("https://proxy.modal.run", "key").create_app(web=False)

    async def scenario() -> None:
        incoming: asyncio.Queue[Any] = asyncio.Queue()
        incoming.put_nowait({"type": "websocket.connect"})
        scope: Any = {
            "type": "websocket", "scheme": "ws", "path": "/drowse/v1/sessions/default/stream",
            "query_string": b"", "headers": [(b"host", b"localhost")],
        }
        sent = []

        async def send(message: Any) -> None:
            sent.append(message["type"])
            if message["type"] == "websocket.send":
                raise OSError("disconnected")

        await asyncio.wait_for(app(scope, incoming.get, send), timeout=2)
        assert sent == ["websocket.accept", "websocket.send"]

    asyncio.run(scenario())


def test_mlx_http_capabilities(mlx_decoder: _Decoder, tmp_path: Any, app_client: Any, isolated_home: Any) -> None:
    from safetensors.torch import save_file
    from drowse.memory.register_sidecar import RegisterSidecar

    with DrowseSession.from_pretrained(str(tmp_path), backend="mlx", probes=[]) as session:
        client = app_client(session)

        def refused(route: str, body: dict[str, Any], message: str) -> None:
            response = client.post("/drowse/v1/" + route, json=body)
            assert response.status_code == 422 and message in response.json()["detail"], response.text

        for route, body in (
            ("sessions/default/extract", {"concept": "freshidea"}),
            ("sessions/default/probes", {"selector": "freshprobe"}),
            ("manifolds/generate", {"name": "fresh", "concepts": ["happy", "sad"]}),
        ):
            refused(route, body, "extract_from_corpora")
        refused("memory/sidecar/attach", {}, "final normalization")
        assert session.sidecar is None
        with pytest.raises(MemorySurgeryError, match="final normalization"), RegisterSidecar(8, "mock").attached(session.model):
            pytest.fail("A sidecar must not attach without a final norm")

        # The rejected attachment leaves the session usable. Bias a non-default
        # token and verify the sampler actually uses it on the next request.
        token = session.tokenizer.encode("A", add_special_tokens=False)[0]
        request = dict(prompt="hello", temperature=0, max_tokens=1)
        response = client.post("/v1/completions", json=dict(request, logit_bias={str(token): 100}))
        assert response.status_code == 200 and response.json()["choices"][0]["text"] == "A", response.text
        config: Any = session.model.config
        for size, index in ((256, 256), (None, 1)):
            config.vocab_size = size
            response = client.post("/v1/completions", json=dict(request, logit_bias={str(index): 1}))
            assert response.status_code == 400, response.text
        config.vocab_size = 256

        path = tmp_path / "adapters.safetensors"
        save_file({"model.layers.0.proj.lora_a": torch.eye(8), "model.layers.0.proj.lora_b": torch.eye(8)}, str(path))
        session.adapters.load(path, name="overlay", mlx_scale=1)
        refused("adapters/collide", dict(texts="hello", adapter_new="overlay", mode="shift_centroid",
                                         collision_positions=[0]), "direct PyTorch projection weights")
        matrix = torch.eye(8).tolist()
        refused("adapters/leakage", dict(adapter_name="overlay", protected_basis_V=matrix,
                                        heldout_activations_X=matrix), "floating PyTorch base projection")


def test_mlx_readout_guards(mlx_decoder: _Decoder, tmp_path: Any) -> None:
    from drowse.errors import UnsupportedBlockError
    from drowse.model.readout import LogitReadout, get_final_norm, get_unembedding

    with DrowseSession.from_pretrained(str(tmp_path), backend="mlx", probes=[]) as session:
        model: Any = session.model
        for read in (LogitReadout, get_final_norm, get_unembedding):
            with pytest.raises(UnsupportedBlockError) as error:
                read(model)
            assert error.value.user_message()[0] == 422
        for family in ("S", "R"):
            with pytest.raises(UnsupportedBlockError):
                session.lens.resolve_token("#1", family=family)
        assert session.lens._residual_width() == 8
        del model.config.hidden_size
        with pytest.raises(UnsupportedBlockError):
            session.lens._residual_width()


def test_mlx_greedy_branches(mlx_decoder: _Decoder, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from drowse import SamplingConfig
    from drowse.reflex import ReflexSpec, generate_with_reflex
    from drowse.reflex.rules import ReflexRun
    from tests.support.sessions import register_vectors

    observe = ReflexRun.observe

    def late(self: ReflexRun, tokens: list[int], *args: Any) -> float | None:
        return observe(self, tokens, *args) if len(tokens) == 3 else None

    monkeypatch.setattr(ReflexRun, "observe", late)
    with DrowseSession.from_pretrained(str(tmp_path), backend="mlx", probes=[]) as session:
        register_vectors(session, "truth")
        session.add_probe("truth")
        token = session.tokenizer.encode("A", add_special_tokens=False)[0]
        forwards: list[dict[str, Any]] = []

        def record(_model: Any, _args: Any, kwargs: dict[str, Any]) -> None:
            forwards.append(kwargs)

        handle = session.model.register_forward_pre_hook(record, with_kwargs=True)
        runs = generate_with_reflex(
            session, "Hello", sampling=SamplingConfig(max_tokens=4, temperature=0, logit_bias={token: 100}),
            reflexes=[ReflexSpec("branch_on_doubt", probe="truth", threshold=1e6, k=3)],
        )
        handle.remove()
        assert runs.first.tokens == [token] * 3
        replay, = [call for call in forwards if not call["use_cache"]]
        assert replay["logits_to_keep"] == 1
        assert replay["input_ids"].tolist()[0] == forwards[0]["input_ids"].tolist()[0] + [token, token]
        assert all(branch.tokens[:2] == [token, token] for branch in runs[1:])
        alternatives = [branch.tokens[2] for branch in runs[1:]]
        assert len(set(alternatives)) == 3 and token not in alternatives
        assert runs.metrics["branch_token_ids"] == alternatives
