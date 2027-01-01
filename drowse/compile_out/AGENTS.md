# drowse/compile_out

Distill a fitted geometry probe's axis 0 into two sparse linear rules. Tier 1
scores text alone. Tier 2 needs the encoder's per-layer coordinates. Above
`loom.replay`, `model.tokens` and `readout.monitor`. The session implements
`CompilerHost` and owns the model and teacher lifetime.

| Module | Owns |
|---|---|
| `errors.py` | `CompileError` (`RequestError`, 400) for invalid corpus, settings or readings |
| `features.py` | standalone `features`, `_code_lines`, `linear` |
| `distill.py` | `CompilerHost`, `compile_probe_out`, `_teacher`, `_fit`, `_evaluate_rule`, `_decide_saturation`, `Rule`, `CompileReport` |
| `emit.py` | `sources`, the JavaScript mirror `_JS`, `emit` |

## Teacher and split

`CompilerHost` supplies `model_id`, `model`, `layers`, `tokenizer`, `device`
and `compiler_monitor(selector)`. The session opens a private `Monitor` under
exclusive use and temporary registry loads. Require base weights and an
existing fit. Active adapters raise `ConcurrentExtractionError` (409).

At least four nonblank documents, optional integer 0/1 labels. Shuffle
indices with `random.Random(seed)` (0), reserve the first rounded
`holdout_frac` (0.3), clamped to leave at least two on each side. **Split
before** domain detection, filtering, standardization, feature choice and
penalty selection. Labels evaluate the fit only. The split is by row.
Keep related templates and sources in mind when interpreting a score.

`auto` chooses `code` if at least half the training documents have a recognized
Python AST construct, else `trace` if at least half have tool markers or ≥ 2
turn markers, else `prose`. Tier 1 uses counts and lexical diversity, trace
markers or a reduced indentation tree masking comments and literals. Keep
the AST detector out of the portable scanner.

Capture one document at a time with `capture_pooled` at `last_content_index`.
Under `subspace_coords_emitted()`, take `coords[0]` as teacher and
`subspace_coords_per_layer` as Tier 2 inputs named `L{layer}.{axis}`.
Explicit unique fitted layers override `layer_band`. `all` is default,
`middle` takes centers in the middle half (fallback nearest center),
`late` the last third (fallback last fit). Require finite readings.

## Fit and ceiling

Both rules use ridge-refit orthogonal matching pursuit. Drop near-constant
columns. From ten training rows on require at least two departures from
the column median (tolerance 1e-12 × max(1, |mean|)). Standardize eligible
columns on train. Add the largest absolute residual correlation, refit by
SVD with penalties 1e-4, 1e-2, 0.1, 1, 10. Training GCV
`RSS / (n − 1 − df_ridge)²` selects penalty and support against a bias-only
baseline. Fold scaling back into the weights and bias. `max_weights` (12)
**includes the intercept**, so at most `max_weights - 1` features per rule.

`tier1_saturated=True` means Tier 1 **failed** the gate. At the default
`fidelity_threshold=0.88`, equality passes. Missing required metrics fail.

- Agreement = min(`heldout_r2`, `heldout_spearman`, `heldout_teacher_auroc`).
  Agreement AUROC predicts teacher > training median. If one-sided with
  varying holdout scores, retry against the holdout median (> then ≥) for
  agreement only. AUROC and Spearman use average ranks for ties.
- Unlabeled fidelity is agreement. With defined binary-label teacher AUROC,
  fidelity is min(agreement, (Tier 1 AUROC − 0.5) / (teacher AUROC − 0.5)).
  Require `teacher_auc > 0.5`. A one-class labeled holdout gives
  `teacher_auc=None` and the current gate falls back to agreement alone.
  Check `label_source` and `fidelity_metric` before claiming label retention.

Tier 1 can fit templated surface rules well. Lexical and structural features
can saturate on semantic distinctions, code and out-of-distribution
transcripts. Keep the encoder and evaluate Tier 2 or live reflexes there.
A pass covers this holdout only. Tier 2 timing **excludes** the encoder.

## Emission and entry points

| Operation | PyTorch | MLX session |
|---|---|---|
| Teacher | pooled residual hooks | unsteered `MLXSessionModel.capture_pooled`, selected rows to CPU |
| Fitting | NumPy | same |
| Emitted Tier 1 | no model or third-party dependencies | same |

`CompileReport.score` and both scanners use Tier 1 even on saturation.
`sources` embeds `inspect.getsource(features)` (the whole module) in
`scanner.py` and the manually mirrored `_JS` in `scanner.mjs`. Both expose
`score(text)`. Change both implementations together. `emit` writes those
files and `guard.json` (format 1, both rules, split, metrics, timing,
boundary and SHA-256 of the sorted compact report before adding the digest).

POST `/drowse/v1/compile/distill` (`server/compiler_routes.py`) returns
report and sources. `drowse manifold compile MODEL SELECTOR --texts FILE
[--domain D] [--layer-band BAND] [--out-dir DIR]` takes lines or a JSON
string array, defaults to `compiled-probe/`. `tests/compile_out/` covers
holdout isolation, saturation, scanner parity, teacher layers, CLI and HTTP.
