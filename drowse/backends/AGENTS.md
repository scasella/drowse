# drowse/backends

Decoder forwards behind `ModelBackend`. drowse-core owns the Program and
controls, the session owns generation and the read plane. Importing
`drowse.backends` must never initialize Metal or eagerly import torch or
FastAPI. Keep the session bridge and the Layer 13 proxy off the array path.

| Module | Owns |
|---|---|
| `__init__.py` | protocol, errors and `MLXBackend` exports, lazy `TorchBackend` and `ModalProxy` |
| `errors.py` | `BackendError` (422), `BackendUnavailableError` (503) |
| `protocol.py` | runtime-checkable `ModelBackend`, `BackendModelInfo`, `StepOutput`, swap accounting |
| `torch_backend.py` | `TorchBackend` over the transformers model and `SteeringManager` |
| `mlx/__init__.py` | `core`, `dependencies`, the lazy MLX dependency boundary |
| `mlx_backend.py` | `MLXBackend`, `MLXCache`, `MLXLoRA`, `ModuleWrapper`, RoPE check and compressed cache |
| `mlx/session.py` | `MLXSessionModel`, `MLXSteering`, `MLXAdapters` |
| `program_exec.py` | `ArrayOps`, `ProgramExecutor`, affine and curved residual writes on NumPy and MLX |
| `charts.py` | `Chart`, array counterpart of drowse-core's `fit/domain.rs` |
| `gtkv.py` | `GTKVPolicy`, `PackedKV`, `pack_kv_gt4`, `unpack_kv_gt4`, `kv_policy_digest` |
| `gtvq4d_spec.py` | `GTVQ4DManifest`, `CodebookShard`, `Calibration`, `validate_manifest` (schema only) |
| `modal_proxy.py` | `ModalProxy`, the dashboard's HTTP, SSE and WebSocket reverse proxy |

## Forward contract

`model_info()` describes ID, layer count, width, vocabulary, quantization,
weight format and bytes. `install_program` checks depth and width (zero
Program width allowed). `clear_program` removes it. `forward_step` takes
IDs, optional KV, control frame, capture layers and adapters. Return
`StepOutput(logits, kv_cache, residuals)` in native arrays, time on the
penultimate axis, residuals keyed by block index after intervention.
`prefix_cache_snapshot` and `prefix_cache_restore` both copy. MLX checks
the policy digest on snapshot, restore and reuse.

| Surface | PyTorch | MLX |
|---|---|---|
| Standalone Program | residual hooks, unit writes need bound session sites | residual writes only |
| Session execution | eager or eligible compiled paths | Metal at checkpoint precision, no torch compile or CUDA graphs |
| Adapters | `Mount` and `LoRAHook` | temporary projection wrappers, `x @ a @ b` with scale and absolute position mask |
| Capture | block hooks | temporary block wrappers, requested rows to CPU through the bridge |
| Extraction corpora | HF auto-generation or explicit texts | explicit corpora via `extract_from_corpora` |
| KV | transformers cache | mlx-lm caches, optional GT-KV on full attention only |
| `health()` | process RSS and peak | Metal active and peak bytes, `rope_guard` |

GET `/drowse/v1/session/health` (`server/substrate_routes.py`) also reports
device, KV policy, RoPE canary and `swap_delta_mb`. Swap is system-wide.
`drowse serve MODEL --backend torch|mlx [--kv-policy default|gt-kv-4bit]`.
Invalid layouts, options and Program mismatches raise `BackendError`.
Missing optional dependencies (`drowse.ai[mlx]`, `drowse.ai[remote]`) and
failed MLX RoPE checks raise `BackendUnavailableError`.

## Residual conformance

`ProgramExecutor` lowers arrays once (NumPy fp64 reference path, MLX fp32),
rejects `program.units(layer)` and uses `program.frame()` at rest. Frame
entries are `OFF=0`, `EVERY_ROW=1`, `LAST_ROW=2`. Cast back after each
write. Empty inputs with at least two axes preserve the carried feet.

Curved writes precede affine ones. Read centered rows with the dual frame,
solve the foot by damped tangent steps on the cubic RBF, translate along
the chart, transport the residual by principal angles and shrink onto the
surface outside sigma. Write through the basis and apply the norm cap
**before** the affine push and ablation. Affine ablation reads the incoming
row before adding its push. Keep the last fitted foot per slot for compatible
warm steps and clear on reset. Above two intrinsic dimensions the MLX solve
and overlap SVD use the CPU stream.

Keep `Chart.embed`, `retract` and `translate` aligned with core, including
bounded and periodic axes, spherical tangent frames, antipodal projective
representatives and Klein seam flips. `tests/backends/test_program_exec_conformance.py`
compares NumPy sequences against `Program.reference_residual` across seven
domains and all three frame values (relative norm tolerance 1e-4).

## MLX

Load lazily with mlx-lm on Apple Silicon. Require a mutable block list.
`_MIN_UNGUARDED_MLX_VERSION = "0.32.0"`. Compare batched length-one RoPE
at offsets 1 and 17 against singleton rows at startup. Older versions guard
batched single-token calls by wrapping each attention's RoPE row by row.
Refuse a missing wrap site. Restore all wrappers on exit.

- `MLXBackend.forward_step` accepts [batch, tokens] with 1 through
  `MAX_FORWARD_TOKENS = 512` time positions. `logits_to_keep=None` keeps
  all, positive keeps the tail, **zero skips head evaluation** and returns
  `logits=None`. Materialize captures and, by default, live cache buffers
  including nested and packed ones.
- `MLXSessionModel.forward` follows HF semantics. **Zero keeps all logits**.
  Split time into chunks of max(1, 512 // batch), suppress LAST_ROW before
  the final chunk and join requested captures before firing CPU identity
  hooks. Accept unpadded or right-padded inputs. No shadow decoder weights.
  `capture_batch_max = 1`, `capture_kwargs = {"logits_to_keep": 1}`.
  Unsteered `capture_pooled` streams through the pool chunk with backend
  zero, retains overlays and copies only selected fp32 rows.
- `MLXSteering.is_active` means `plan is not None`, independent of torch
  hook handles. Reset clears the executor's feet. `MLXAdapters` checks
  projection widths including packed input widths and stages native arrays.

## GT-KV and weight manifests

`gt-kv-4bit` v1 groups 32 (default) or 64 channels, dividing head width.
Apply the self-inverse SO(4) half-sum rotation per quartet. The 16 symmetric
cubic-0.3 levels are `t × (0.7 + 0.3 × (t / 7.5)²)`, t = index − 7.5.
Refine peak/7.5 once by least squares, store one fp16 scale per group and
two codes per byte (even channel low). Preserve source dtype on unpack.
Only newly appended positions are quantized. Require plain `KVCache` on
every block. Packed caches cannot trim.

**Measured trade-off.** About 3.5–4× smaller KV storage between steps and
in snapshots (3.56× / 3.76× for groups 32 / 64 against 16-bit KV). Every
decode step unpacks the full [0..T] history to fp16/bf16 for attention.
Benchmarks ran slower than bf16 and showed swap spikes at 4K–8K. Without
a fused quantized attention kernel the storage ratio predicts neither peak
RAM nor throughput. Quantization is lossy and input-dependent.

`gt-vq4d-v1` is a separate weight manifest validator only. No decoder or
calibration run. Contiguous little-endian fp16 four-vectors, unique shard
names, eight bytes per entry, SHA-256 checked when payloads are supplied.
`H_GT + LEACE` requires one positive scale per pass. Resident codebooks
must fit declared active RAM, bounded by `BROWSER_BUDGET_BYTES` (2.80 GiB).

## Remote dashboard (Layer 13)

`drowse serve --remote HTTPS_ORIGIN` loads `ModalProxy` lazily on loopback
with no local model or CORS. It fronts one fixed bare HTTPS origin, no
credentials or path. Keep `DROWSE_REMOTE_API_KEY` separate from local auth.
The FastAPI lifespan owns one `httpx.AsyncClient` (310 s timeout, no
environment proxies or redirects). Forward GET, POST, PATCH, PUT and DELETE
under `/drowse/v1/{path:path}` with allowlisted headers, stripping cookies
and token/api_key query parameters. Reject dot segments and backslashes
(400), remote transport failures and redirects (502). Close upstream streams
even on an aborted response.

WS bridges only `/drowse/v1/sessions/default/stream` to the same host over
WSS. Refuse redirects and suppress handshake logging. Local auth failure
closes with 1008. Propagate pump errors, cancel and drain both tasks, close
with 1011 on remote failure and 1000 on normal completion.

`tests/backends/test_gtkv_and_specs.py` covers packing, manifests, snapshot
isolation, MLX doubles, capability refusals and proxy cleanup. Set
`DROWSE_TEST_MLX_MODEL` for the live MLX smoke test.
