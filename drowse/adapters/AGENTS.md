# drowse/adapters

Session-owned LoRA overlays, weight comparisons without a base model and
aligned comparisons on one. Imports `base`, `model` and `errors`. The session
injects exclusivity and invalidation into `AdapterManager`. Diagnostics take
a `Host` with `verification_scope()`. MLX binding lives in
`backends/mlx/session.py`.

| Module | Owns |
|---|---|
| `errors.py` | `AdapterError`, `AdapterIncompatibleError` (422), `AdapterPathError` (403), `AdapterNotFoundError` (404) |
| `loader.py` | `Site`, `Factors`, `Adapter`, `load_adapter`, `bind_targets` |
| `runtime.py` | `Mount`, `AdapterInfo`, `AdapterManager`, `LoRAHook` |
| `audit.py` | `spectrum`, `audit_adapters`, `WeightAudit` |
| `collision.py` | `scan_token_collisions`, `preview_collision_repair`, `capture_adapter_subspace`, `measure_nullspace_leakage` |

## Factors on disk and in memory

Open a safetensors file or a directory (`adapter_model.safetensors` first,
then `adapters.safetensors`), with sibling `adapter_config.json`. One finite
nonempty floating matrix per half. CPU convention for ΔW = scale × BA is
`a: [rank, d_in]`, `b: [d_out, rank]`.

- PEFT `.lora_A.weight`, `.lora_B.weight` (optional adapter segment before
  `.weight`). Check `r` against actual rank. Scale is `lora_alpha / r`, or
  `lora_alpha / sqrt(r)` for rsLoRA (`use_rslora`, fallback `rslora`).
  First matching module suffix regex in `rank_pattern` / `alpha_pattern`
  overrides the default. Missing or null patterns are empty. Reject DoRA
  (`use_dora`) and non-LORA `peft_type`.
- MLX `.lora_a`, `.lora_b` each take `.T` at load. Require a direct finite
  scale from `lora_parameters.scale`, top-level config or metadata, or the
  MLX-only `mlx_scale` override. Never infer it from rank.

`Adapter.sha256` covers canonical effective config then sorted key, dtype,
shape and raw tensor bytes before transpose. Resolve `layers.N` or `h.N`
and keep the block-relative path. `Site` is (layer, leaf) except GPT-2's
`attn.c_proj` and `mlp.c_proj`, which keep their local paths. Reject
ambiguous sites and missing pairs. Bind exact paths and check logical widths.

HTTP load passes `DROWSE_ADAPTER_ROOT` as `root`. When set it must resolve
to a directory containing the resolved source, weights and config (including
symlinks). Unset allows any server-readable location. HTTP audit takes
loaded names only. Offline path audit is independent of this setting.

## Mounts

`load`, `update` and `unload` replace the enabled, nonzero-scale selection
under the exclusive guard. A changed install invalidates session state.
`use` temporarily selects distinct mounts, even disabled ones, refuses edits
while active and restores on exit. `list` describes all loaded mounts,
`receipt` the live ones in order, `lineage` also includes exclusions.

Filter by layers and sites. Stage device factors once per CPU `Factors`
identity in a `WeakKeyDictionary`, casting before upload. The PyTorch hook
adds `(x @ a.T) @ b.T` times factor and mount scales to the output. No base
weight changes. Position masks use explicit position IDs or the cache length
before append. Exclusions win. MLX installs transposed factors as `MLXLoRA`
overlays for the forward.

## Weight audit

`audit_adapters` uses the original adapters, independent of mount filters and
gain. CPU fp64 QR of B and Aᵀ gives the singular values from the rank-sized
`R_B @ R_A.T` times absolute scale. No dense ΔW. Report Frobenius norms by
site, layer and depth third, top-one energy and exp(entropy of normalized
squared singular values). Pairwise dot products contract B₁ᵀB₂ with A₁A₂ᵀ
including both scales. Global cosine spans the union of sites with absent
updates zero, site cosines the intersection. Zero norm gives `None`.

## Collision microscope

In `verification_scope()` replay identical raw IDs without special tokens or
cache. Compare old (default bare) against old + new, or new alone with
`stack=False`. Position i predicts i+1. For each input report KL(old ‖ new),
JS, top-one flip and probability drop on the next ID (old argmax at the
last position). Work in 32-row fp64 chunks. Rank by KL and report its share
in the top 1%, 5% and k rows.

Repair previews replace only the temporary new mount, then rerun the same
inputs. `mask_positions` excludes indices present in every text. `site_filter`
keeps named sites. `input_nullspace` replaces A by A − (AV)Vᵀ.
`shift_centroid` pools flagged projection inputs on unrepaired forwards and
removes the direction of BA times their mean from B's columns.
`retention_delta` is (rescued flips − regressions) / rows. A same-text
improvement says nothing about held-out retention.

`capture_adapter_subspace` takes the leading right singular vectors of
uncentered base inputs (rank 8 by default). Supply orthonormal columns V
[d_in, k] and held-out rows X [N, d_in] globally or per site (`L<layer>.<site>`
on the wire). Leakage measures the mounted factors without projecting A or X.
For combined scale s, base weight W, e = 1e-12 and Frobenius norms except ‖A‖₂,

```
eps_basis      = ‖AV‖ / (‖A‖ + e)
eps_sample     = ‖XAᵀ‖ / (‖X‖ ‖A‖₂ + e)
eps_functional = |s| ‖XAᵀBᵀ‖ / (‖XWᵀ‖ + e)
cascade_amplification = output_kl / max(sum(layer_kl.values()), 1e-12)
```

KL sums over raw probe positions against the bare model, once for the whole
mount and once per selected layer. Small basis error alone bounds neither
held-out writes nor the downstream cascade.

## Backends and entry points

| Operation | PyTorch | MLX session |
|---|---|---|
| Load either format, offline audit | CPU torch | same CPU path |
| Mount, compare, collide | Linear (including packed logical widths), Conv1D | matching projection paths and widths |
| Position mask, site filter, supplied V | yes | yes |
| `shift_centroid` | direct projection weights | refused |
| Capture V/X from texts, leakage even with supplied matrices | floating base projections | refused |

`server/adapter_routes.py` registers GET `/drowse/v1/adapters`, PATCH and
DELETE `/{name}`, POST `/load`, `/audit`, `/compare`, `/collide`, `/leakage`
under that prefix. `/compare` generates separate stateless raw replies.
`drowse adapter audit PATH...` runs offline, `drowse adapter
{ls,load,unload,collide,leakage}` calls the local server. `tests/adapters/`
covers merge parity, weight audit, collisions, leakage and routes. MLX
refusals are in `tests/backends/test_gtkv_and_specs.py`.
