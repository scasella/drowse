# drowse/memory

Prefix identity and replay parity, a register sidecar and counterfactual
attention / DeltaNet state transfers. `generation/prefix_cache.py` imports
lineage. Transplant needs `generation.decode`, so keep its exports lazy.
`DrowseSession.memory_scope()` reserves eager forwards, asserts unsteered,
keeps active adapters, isolates the prefix slot and restores it on exit.

| Module | Owns |
|---|---|
| `__init__.py` | facade, `__getattr__` for `StateTransplantSpec` and `run_state_transplant` to break the generation import cycle |
| `lineage.py` | `CacheLineageKey`, `token_ids`, `rope_batch_row_canary`, `verify_cold_replay_parity` |
| `register_sidecar.py` | `RegisterState`, `RegisterSidecar`, `RegisterTelemetry`, scoped hooks and state handoff |
| `register_v41.py` | float32 RegisterLoRA inference, `SymState`, model and checkpoint validation, path confinement |
| `transplant.py` | `Component`, `StateTransplantSpec`, `run_state_transplant`, `TransplantArm`, `TransplantResult` |

## Lineage and rollback

`session.cache_lineage(static)` builds a frozen key. Keep all ten fields in
the identity, even when the rendered prefix IDs match.

| Fields | Source |
|---|---|
| `loaded_model_fingerprint`, `quantization`, `dtype` | loaded weights, model quantization method, cache dtype or parameter dtype |
| `adapter_digest`, `program_digest` | ordered live mounts including exclusions, Program JSON bytes when active in prefill (empty bytes otherwise) |
| `kv_policy`, `kv_policy_digest`, `static` | generation cache implementation and config, backend compression policy digest, actual cache kind |
| `grammar_digest`, `sidecar_digest` | scene grammar JSON or tokenizer chat template, fingerprint-bound register state or empty string |

`PrefixCache` holds one committed prefix. Match lineage, one row, exact
prefix IDs and a nonempty suffix, plus eligibility and capacity for static
entries. Only one borrower. Copy-on-write here means deep-copy at a matched
writable borrow, before even the first hook can edit a tensor. `release`
discards the working tail on success and abort. Opaque static caches without
`get_seq_length` borrow in place. Rewind counters and restore saved conv and
recurrent states on success, drop on abort or failed rollback.

`rope_batch_row_canary` compares row two at offsets [1, 3], length one,
against offset 3 alone on the actual rotary module. Require exact equality.
Unavailable gives `supported=False`, `passed=None`. MLX supplies its own
backend result. `verify_cold_replay_parity` tokenizes prefix and suffix
independently, warms a private prefix, resets steering between runs and
compares **every** suffix logit against a cold concatenated forward. Return
`max_abs_logit_diff`, `top1_match`, `lineage_key` and `rope`. Agreement is
specific to the split, precision, cache policy and intervention tested.

## Register sidecar

`session.attach_sidecar()` creates a deterministic untrained prototype (seed
0 under a forked RNG). Zero readback initially preserves logits. Each eager
forward reads the previous banks, then writes the original final norm pooled
over batch and time. Defaults are 16 × 256 slots and 10 scalar registers.
Safetensors v1 binds `slots` and `registers` to the model fingerprint.
The Memory picker and server path accept saved 16- and 32-slot prototypes.
Read the bank size from the header, then validate the entire state before
attachment. A trained state needs the matching checkpoint first.

Pass `checkpoint_path` or `checkpoint_bytes` for RegisterLoRA v4/v4.1.
The float32 adapter runs locally with no SDK dependency. Validate the exact
weights, decoder width, input norms, tap, readbacks and backbone. The first
forward queries the prior state at the tap. Each readback transforms the
query and adds a gated residual. After final normalization, ingest the
prompt once. Decode reuses the original query. `ingest_tokens` stops before
the tap block for a write without readback. Only batch size one is supported.

The default `SymState` is 16,428 bytes. Its v2 digest covers the model,
checkpoint identity (weights and effective settings), `M`, `h_alu` and
`n_chunks`. Validate shape, dtype and finiteness before copying. Require all
four Drowse binding fields if any are present. Portable SDK states without
bindings must carry the `register_lora_v4_sym_cache` format. Import clears
activity. Reset preserves weights.

Both modes bypass compile, StaticCache, PrefixCache reuse and FastBatchPath.
Keep hooks local to generation. Restore all banks and activity on exception
or cancellation. `verification_scope()` suspends the sidecar.

## State transplant

Raw text (no special tokens) or one nonempty row of in-vocabulary integer
IDs. Append an optional `decision_cue_token` encoded separately as exactly
one ID. Use the same zero-based half-open span on both prompts. Extend its
end by `followers` and leave at least the final query on each side. Default
span ends before the shorter prompt's last token. Select unique layers and
KV heads. Decode greedily (16 tokens by default) from copies of the state
at that boundary, using the recipient suffix for every reported arm.

| `component` | Transferred state |
|---|---|
| `pre_rope_K` | K after any K norm, before rotation for a live write |
| `V` | value projection |
| `full_KV` (default) | both |
| `deltanet_recurrent` | recurrent state for associated value heads |
| `deltanet_conv` | convolution state including Q/K channels and associated V channels |
| `factorial` | hybrid only. `S_00` recipient, `S_10` KV, `S_01` both DeltaNet states, `S_11` both families |

Ordinary runs return `S_00` and the named intervention. With
`write_mask_before=True`, patch live attention projections so later layers
recompute. False copies completed cache rows (K already rotated). For
DeltaNet, true builds the source from recipient history followed by donor
span, false takes the donor's whole boundary state. Factorial always swaps
completed boundary states to keep the other family fixed, retaining that
DeltaNet source rule.

The first-logit margin compares donor argmax with the best different
recipient token. `margin_delta` is relative to `S_00`, `max_abs_logit_diff`
to donor over common decode steps. `k_mse` uses pre-rotation keys. For
`projected_mse`, map each recipient decision query to its selected KV head,
take scaled dot products with cached K_arm − K_donor, subtract each query's
mean across span columns and average squares. `projected_recovery` is
1 − arm error / baseline error, absent for zero or missing baseline error.
A one-column span centers to zero. Pure DeltaNet has no K metrics.

## Backends, errors and tests

| Operation | PyTorch | MLX session |
|---|---|---|
| Cold replay parity | dynamic prefix | backend cache, including compressed policies |
| Attention transplant with active LoRA | separate Q/K/V, exposed rotary positions | uncompressed attention KV only, callable Q/K/V and RoPE, overlays applied before capture |
| Gated-Q split, DeltaNet, factorial | supported layouts only | unsupported |
| Register sidecar | exposed final norm | refused |

MLX validates the live cache offset independently of allocated capacity.
Refuse ambiguous layouts. `MemorySurgeryError` (`drowse/errors.py`, 422)
covers incompatible inputs, model, cache and register state.

`server/memory_routes.py` registers GET `status` and POST `parity`,
`transplant` and `sidecar/{attach,import,reset,export,detach}` under
`/drowse/v1/memory/`. `drowse memory parity`, `drowse memory transplant`
(`--post-write` sets the flag false) and `drowse memory sidecar
{status,attach,save,load,reset,detach}` call the local server. `tests/memory/`
covers lineage and rollback, sidecar, transplant including MLX and routes.
