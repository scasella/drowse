# drowse/substrates

Pass-major depth coordinates and readout dictionaries for already transported
vectors. NumPy and `drowse.errors` suffice for supplied data. Only
`VocabDictionary.from_model` imports torch, `model` and `lens.read`. The
server supplies the model and token decoder. No session dependency here.

| Module | Owns |
|---|---|
| `errors.py` | `SubstrateError` (`ValueError`, `DrowseError`, 422) for invalid grids, dictionaries and inputs |
| `looped.py` | `DepthCoordinate`, `LoopedDepthGrid`, `PassRank` |
| `domain_lens.py` | `DomainReadoutDictionary`, `DomainEntry`, `VocabDictionary`, `PathwayDictionary`, `SpectralModeDictionary` |

## Depth

`DepthCoordinate(layer, loop_pass=0)` prints `P<pass>/L<layer>`. Both
indices are zero-based. `LoopedDepthGrid(n_layers, passes=1).parse` accepts
canonical decimal fields (≤ 18 digits, no leading zeros) and checks both
bounds. `flatten` gives `loop_pass * n_layers + layer`, `unflatten` uses
divmod. `grid.active_on_pass(p)` returns a predicate over coordinates.
These are display and selection coordinates. The grid runs no decoder.

`rank_growth(states)` expects finite, already whitened
[pass, samples, features] with one matrix per pass. Each `PassRank` gives

- `effective_rank` for this pass alone. Keep singular values above
  max singular value × max(matrix shape) × fp64 epsilon. Normalize their
  squared values to probabilities p and return exp(−Σ p log p), zero for
  no retained values.
- `causal_rank` is NumPy matrix rank of all rows through this pass.
  Causal here means no future samples enter the calculation.
- `new_directions` is max(0, current rank − previous rank), starting from
  zero. Relative numerical tolerance can lower the measured cumulative
  rank when a large direction arrives.

## Dictionaries

`DomainReadoutDictionary.readout(h_transported, top_k=10)` returns
`DomainEntry(label, score, unit, index, ontology_id=None)` rows. Supply
transport and any whitening upstream. Explicit dictionaries take a finite
nonempty [entries, width] matrix, one nonempty label per row and a matching
1-D vector. Score all rows before stable descending top-k, ties in input
order. Require a positive integer k.

| Dictionary | Unit | Read |
|---|---|---|
| `VocabDictionary` | `probability` | softmax of matrix × vector, subtract maximum first |
| `PathwayDictionary` | `cosine_z` | normalize nonzero pre-whitened centroids and query, z-score cosines across rows with population std (divisor 1 if constant). Require one nonempty `ontology_ids` entry per row |
| `SpectralModeDictionary` | `energy_fraction` | squared projection divided by total represented energy, all zeros at zero total |

Top-k fractions need not sum to one. Their denominator covers only supplied
modes. Pathway scores depend on the supplied comparison set.

`VocabDictionary.from_model(model, decode)` caches one `LogitReadout` in
the returned dictionary. Validate hidden width, move the vector to the
model device in fp32 and call `read_r` with the real final norm, scaling,
softcap and device top-k. Decode only the selected IDs. HTTP constructs the
dictionary per model-backed request under exclusive use.

## Backends and routes

| Operation | PyTorch | MLX session |
|---|---|---|
| Grid, rank growth and all explicit dictionaries | NumPy | NumPy |
| Vocabulary without a matrix | `.from_model` | supply an explicit matrix and labels, otherwise 422 |

`server/substrate_routes.py` registers GET `/drowse/v1/session/health`
(backend memory, swap, KV policy and RoPE check) and, under
`/drowse/v1/substrates/`,

- GET `info` for physical depth, configured passes (default 1), width,
  dictionary kinds and `model_vocab`.
- POST `domain-readout` for `vocab`, `pathway` or `spectral`, returning
  `entries`. HTTP bounds k at 256 and matrix values at 262,144.
- POST `looped-grid` for pass-major `selectors` and `ranks` (empty without
  states). Defaults to session depth and one pass. At most 128 grid passes,
  64 supplied pass matrices, 2,048 rows and 65,536 state values total.

No dedicated CLI verb. `tests/substrates/test_looped_and_domain_lens.py`
covers parsing, rank tolerance, planted reads, model vocabulary and routes.
