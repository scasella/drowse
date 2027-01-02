# drowse/verify

Empirical limits on one steering push, its lift against matched random writes
and restricted-choice tests of recall and foil tracking. Above `generation`
and `fit.naturalness`. The session supplies the host protocols. Keep the
reductions in step with `witness/metrics.py`, which must reproduce them from
receipts without importing this package.

| Module | Owns |
|---|---|
| `errors.py` | `VerifyError` and its subclasses, `nonblank` |
| `comparison.py` | `CompareSpec`, `compare_replies`, full-vocabulary same-prefix comparisons and layer effects |
| `calibration.py` | `CalibrationSpec`, `calibrate_steering`, input isolation, choice scores and selection |
| `depth.py` | Thirds of model depth intersected with actual layers |
| `envelope.py` | `EnvelopeHost`, `EnvelopeThresholds`, `EnvelopePoint`, `StabilityEnvelope`, `evaluate_stability_envelope` |
| `nulls.py` | `TargetHost`, `NullHost`, `resolve_target`, `matched_nulls`, `make_scorer`, `run_null_arena`, `NullArenaResult` |
| `rivals.py` | `run_rivals`, `RivalReport`, `LogOddsScorer`, `fitted_concepts`, `isolate_target`, `judge` |
| `isolate.py` | `isolate_writes`, `Isolation`, the joint Mahalanobis solve |
| `trials.py` | `Trial`, `Family`, the per-model test log and Holm correction |
| `counterbalanced.py` | `ChoiceHost`, `CrossedS4Item` / `MultiFoilItem`, their results and evaluators, `parse_items`, `evaluate_items` |

Comparison, calibration, envelope and arena hold `verification_scope()` over the whole experiment.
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

## Compare

`compare_replies` always runs the original. Steering and a written instruction
are independent arms. Only the latter prepends the instruction followed by
two newlines to the user text. Raw mode bypasses the chat template.
Reject role overrides in chat mode and unresolved gates before the first
decode. Seed and temperature affect sampling only. Restore the caller's
torch random state. Probability vectors use `conditions` order.

Replay each distinct answer under every condition. Retain raw IDs and scores
of the observed token, the leading alternatives and large probability changes.
KL is `KL(condition ‖ base)` over the whole vocabulary. The observed rank is
one plus the count strictly ahead. The layer trace uses the steered answer
only. Its deltas compare full steering to `omit_writes` on an already composed
program. Changing layer clauses would renormalize the remaining writes.
Each row also keeps the leading token ID, display text and log probability
with those writes omitted. Reports keep the model fingerprint and either the
Hub ID or the local checkpoint's basename.

`CalibrationSpec.example()` and the dashboard share `drowse/data/formal-openings.json`.
Check prompt uniqueness after normalization and rendering, including the
instruction control. Both splits need targets and controls. Compare the
two disjoint openings by their summed log probabilities (`prob_sum`).
The gain is the mean target probability change. Each control must stay
within budget and a previous lead must remain strict. Report existing misses.
The optional `min_advantage` compares gain with the instruction on the same split.

Select from tuning scores by absolute strength, layer count, descending gain
and input order. Score the chosen recipe once on held-out prompts. A miss
ends the run. With no selection there are no held-out forwards. Check the
stop signal between jobs and publish a complete report only. JSON and HTML
reports are measurements, separate from the sealed witness protocols.
Offline `experiment report` validates finite measurements, condition columns,
layer traces, the tuning grid and case indices with the same report models.
This checks structure only. It never opens a session or scores a holdout.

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

## Rivals and isolation

A matched random write is a weak opponent. `run_rivals` scores the other
fitted concepts at the target's per-layer Mahalanobis dose, both poles each,
as fitted and isolated. The default roster is every raw fit with one or two
nodes. Baked directions are derived, so leave them out. A default rival that
is stale, misses a target layer or has |cosine| > 0.999 is reported in
`skipped`, and the target's own manifold is left out. An explicit one that cannot resolve raises. Choice scorers are read
as log odds because restricted probability saturates and strong rivals tie.

`MATCH_RATIO` is 0.5. `SPECIFIC` has no rival at half the target's lift.
`ENTANGLED` has one, but the isolated target still leads every isolated rival
two to one. Otherwise `NONSPECIFIC`, or `NO_LIFT` at or below zero. These are
effect-size ratios on one metric. Do not present them as significance tests.

`isolate_writes` removes every other direction in one solve and restores the
original norm. It raises `IsolationError` (422) when under `MIN_UNIQUE` of the
squared norm is left at a layer. `session.isolate` saves the result through
`Extraction.publish_direction` as a baked `local/<name>` with method
`isolate`. Isolation can also remove a concept's real effect when that effect
rides the shared part, so compare both columns.

## Trials

`run_null_arena` appends each test to `models/<safe>/trials.jsonl` unless
`record=False`. Witness replay passes that, and witness capture records the
caller's metric. Log the scorer's digest and never its prompts. `name_target`
gives one direction one name, because the CLI resolves `default/formal.casual`
where a probe's selector says `formal.casual%formal`. A hypothesis
is target, metric, alpha, seed and layers. Rerunning it with more nulls
replaces the earlier run. A new seed is a new test. `family_of` applies Holm
over every trial sharing the target or the metric. The arena's own verdict
stays uncorrected because witness metrics must reproduce it. A damaged line
raises, since skipping it would shrink the family. A failed write only warns.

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
`envelope`, `null-test`, `rivals` and `counterbalanced`. `capture=true` retains
evidence and returns a `result_id` for witness sealing, except on `rivals`. CLI (`cli/verbs/experiment.py`)

```
drowse experiment envelope MODEL SELECTOR [--prompts TEXT...] [--alphas GRID]
drowse experiment null-test MODEL SELECTOR (--template NAME | --prompts FILE)
drowse experiment counterbalanced MODEL SPEC_JSON [--protocol crossed_s4|multi_foil]
```

The null-test file takes exactly `prompts`, `positive` and `negative`. Probe
scoring is available in Python and HTTP. `tests/verify/` covers the three
runners, cleanup, legacy envelope replay, HTTP and CLI.
