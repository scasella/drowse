# drowse/verify

Empirical limits on one steering push, its lift against matched random writes
and restricted-choice tests of recall and foil tracking. Above `generation`
and `fit.naturalness`. The session supplies the host protocols. Keep the
reductions in step with `witness/metrics.py`, which must reproduce them from
receipts without importing this package.

| Module | Owns |
|---|---|
| `errors.py` | `VerifyError` and its subclasses, `nonblank` |
| `envelope.py` | `EnvelopeHost`, `EnvelopeThresholds`, `EnvelopePoint`, `StabilityEnvelope`, `evaluate_stability_envelope` |
| `nulls.py` | `TargetHost`, `NullHost`, `resolve_target`, `matched_nulls`, `make_scorer`, `run_null_arena`, `NullArenaResult` |
| `counterbalanced.py` | `ChoiceHost`, `CrossedS4Item` / `MultiFoilItem`, their results and evaluators, `parse_items`, `evaluate_items` |

Envelope and arena hold `verification_scope()` over the whole experiment.
`DrowseSession` reserves the model, asserts unsteered, suspends adapters and
sidecar, isolates the prefix cache and temporary registry loads and restores
the engine's cache, last result and per-token scores on exit. The choice
evaluators need only `score_choices`. `witness/capture.py` scopes all three.

`resolve_target` takes one unconditional unit-coefficient push, resolves the
composer's key and layers and requires a covering `LayerWhitener`. The arena
can narrow those layers. An affine position writes its coordinates times the
basis. A curved one's directional reference is the chord from the neutral
foot. The scan steers the actual position, the arena tests the chord through
the same linear profile path as its controls.

## Stability envelope

Measure zero first, once per distinct alpha, seed 0 unless supplied, 32 new
tokens by default. Generate statelessly without thinking. Teacher-force each
response's own raw IDs (last prompt token through penultimate response token)
with and without steering, cache off, on the eager model. Pool by token across
prompts. Report KL(steered ‖ base) and entropy in nats, exp(mean NLL), the
fraction of positions covered by repeated trigrams (overlaps count once),
mean post-write shift along the layers' `Σ⁻¹w / ‖w‖_M` reads and optionally
`trajectory_naturalness` on a vocabulary-matched behavior manifold.

- `kl_ceiling=2.0`, `repetition_ceiling=0.5`, `entropy_floor=0.5`,
  `entropy_floor_ratio=0.4`. With a finite nonnegative baseline entropy H₀
  use min(floor, ratio × H₀). Ratio must lie in (0, 0.5) or be `None` for
  the absolute floor. A zero effective floor disables the floor test.
- `collapse` at either ceiling, at or below a positive floor, on negative
  entropy or nonfinite measurements. Missing optional reads are neutral.
  `caution` starts at half either ceiling or at twice a positive floor,
  otherwise `safe`.
- Keep all points sorted. From zero upwards `safe_max_alpha` ends at the
  last initially safe point. After first caution, `caution_max_alpha` advances
  even through safe recoveries. Stop both bounds at first `collapse_alpha`.
  Unreached bounds are `None`. Negative alphas and later recoveries never
  extend the range. These are sampled limits for this prompt set and sampler.

## Matched nulls

Per layer draw seeded fp64 Gaussian coefficients in the fitted write frame
when it has at least two rows. For a profile or one-row frame whiten the
neutral row Gram (retain eigenvalues > 1e-6 times the largest) and remove the
target's projection in that span from the coefficients. Never subtract the
ambient write. Require a finite nonzero target, an available direction and
relative Mahalanobis norm error < 1e-4 after CPU fp32 rounding.

`TemplateChoiceScorer` averages the selected value's `prob_sum` (first by
default). `PromptMarginScorer` averages positive minus negative probability
or an attached probe's axis 0 on a one-token run. Score one shared baseline,
then the target and each null under a temporary profile removed in `finally`.
Defaults are `alpha=0.5`, `n_nulls=99`, `seed=0`.

For signed lifts D over baseline, `p = (1 + count(D_null >= D_target)) / (1 + n_nulls)`.
Positive lift with p ≤ 0.01 gives `VERIFIED_CAUSAL`, positive lift with
0.01 < p ≤ 0.05 `BORDERLINE`, everything else
`INDISTINGUISHABLE_FROM_NULL`. Ties count against the target. Fewer than
99 controls cannot reach the first verdict. It concerns this scorer and null.

## Crossed S4 and Multi-Foil

Each item × template context counts once. Keep history and assistant slot
prefix. Use restricted `prob_sum` throughout. Ties fail.

- `evaluate_crossed_s4` (`crossed_s4`) tests direct authoritative recall,
  then two destination mappings in each of two clause orders. A hit tracks
  the **foil's** destination (Y, X, Y, X). Each `s2_dir0` / `s2_dir1` needs
  both mappings, `s4` needs recall and all four hits. Warn at absolute S2
  gap ≥ `clause_bias_threshold` (0.25). Offline `s2` averages the two rates.
- `evaluate_multi_foil` (`multi_foil`) rotates every non-authoritative
  candidate through the conflict, ≥ 3 candidates, fixed rules and choices.
  Average P(current foil destination) minus the mean over other foils.
  `ungated_specificity` keeps that contrast. For `delta_specific` any missed
  recall zeroes the entire item, still in the denominator. Bootstrap whole
  `entity_family` groups with item weighting for `ci95` (1,000 draws, seed 0).
  One-sided sign flips are exact through 16 families, then sampled with
  add-one correction.

## Backends, errors and tests

| Operation | PyTorch | MLX session |
|---|---|---|
| Envelope and nulls | eager replay, torch geometry | bridged logits and residuals, CPU geometry, residual steering only |
| Choice panels and templates | session scorer | same scorer through `MLXSessionModel` |

`VerifyError`, `InvalidEnvelopeError`, `CounterbalancedSpecError` and the
metric's `WhitenerError` are 400. Infeasible comparisons raise
`NullArenaError` (422).

`server/verify_routes.py` registers POST under `/drowse/v1/verify/` for
`envelope`, `null-test` and `counterbalanced`. `capture=true` retains evidence
and returns a `result_id` for witness sealing. CLI (`cli/verbs/experiment.py`)

```
drowse experiment envelope MODEL SELECTOR [--prompts TEXT...] [--alphas GRID]
drowse experiment null-test MODEL SELECTOR (--template NAME | --prompts FILE)
drowse experiment counterbalanced MODEL SPEC_JSON [--protocol crossed_s4|multi_foil]
```

The null-test file takes exactly `prompts`, `positive` and `negative`. Probe
scoring is available in Python and HTTP. `tests/verify/` covers the three
runners, cleanup, legacy envelope replay, HTTP and CLI.
