# drowse/reflex

Per-call controls over the existing sampler and geometry readings, plus
historical scoring on the Loom. `generation/decode.py` imports the rules.
Keep replay and session dependencies off that import path. The session owns
the exclusive sections, token replay and forks.

| Module | Owns |
|---|---|
| `__init__.py` | lazy `__getattr__` for `BackfillReport` and `backfill_probe_on_path` to break the decode import cycle |
| `errors.py` | `ReflexError` (`RequestError`, 400) for rules, calibration and replay targets |
| `rules.py` | immutable `ReflexSpec`, per-decode `ReflexRun`, `generate_with_reflex`, `_branch_tokens` |
| `divergence.py` | `gap`, `divergence`, `DoubtSpan`, `DivergenceReport` |
| `backfill.py` | `backfill_probe_on_path`, measurement merge and `BackfillReport` |

## Decode

`controlled_steps` in `generate_steered` observes each accepted raw step
after the loop body. Positions are **zero-based raw token indices**,
including thinking, buffered bytes and suppressed delimiters. Forced prefix
steps bypass observation. EOS and stop-string breaks take precedence.
Reflexes request logprobs and perplexity and bypass prefix reuse. The engine
checks named probes against the attached geometry roster.

`ReflexRun.observe` records events with position, token ID, entropy and
chosen-token probability. Return `None` for baseline, a positive temperature
for the next step only or zero to finish with `finish_reason="reflex_stop"`.
First stop wins over any pending pulse. Otherwise the last pulse wins.

- `anti_collapse` uses the last `window` IDs (32, minimum 4). Repetition
  is 1 − distinct trigrams / trigrams, zero without a trigram. This differs
  from the envelope's fraction of covered tokens. A hit is repetition above
  `repetition_threshold` (0.5) or entropy below `entropy_floor` (0.0, so
  repetition alone by default). Require `patience` consecutive hits (3). Reset the
  streak on a miss or firing. `action="stop"` by default, or `"pulse"`
  at `pulse_temperature=1.5`.
- `verify_pause` and `branch_on_doubt` require a probe. Fire immediately
  when z < `threshold` (0), or, if `divergence_threshold` is set, when
  the gap exceeds it. A pause records `action="reflex_pause"` and decoded
  `prompt_prefix` including the accepted token. It ends this generation.
  A branch records `action="branch"` and k (2, range 1–64).

## Branches

`generate_with_reflex` requires one stateful chat generation (`n=1`, no
`raw` or `stateless`). Branch scoring requires `return_probe_readings=True`.
Keep the initial call and siblings inside `session.reflex_scope()` (exclusive,
unsteered on entry). Without a terminal branch event return the initial run.

Match the event's `position` to `raw_index` in either channel. Take distinct
alternatives by descending stored logprob, excluding EOS IDs and the accepted
token. If short, replay the producing forward for top logits. Refuse a
vocabulary too small for k. `fork_from_token` replaces that raw step with
each alternative, seeds (base + 1 + i) mod 2³¹, base 0 if absent.
`RunSet(kind="reflex")` holds the stopped prefix then siblings, with
`branch_token_ids` and aggregate axis-zero `branch_scores`. Cancellation
keeps the cancelled sibling and ends the loop before scoring it.
The caller chooses among siblings.

## Divergence and historical replay

`gap = p_token - sigmoid((z - mu)/sigma)`, evaluated via tanh. Defaults
`mu=0`, `sigma=1` (positive). `divergence` preserves indices and returns
half-open spans where p ≥ `conf_floor` (0.8) and raw z ≤ `doubt_ceiling`
(0). Missing observations break spans and stay `None`. Mean and peak use
scored tokens only. Calibration and the interpretation of doubt belong to
the caller.

`backfill_probe_on_path` holds `verification_scope()` and uses a private
one-probe `Monitor` for the last `max_nodes` (8) non-root nodes to the leaf.
Replay producing positions with `TokenReplayer`. Generated nodes need raw
IDs and their recorded adapters already loaded. Select names in order and
compare the entire receipt including digests, scales and filters. Authored
prompt captures always use base weights. Skip reasons are `missing_capture`,
`no_producing_token`, `unknown_channels` and `adapter_mismatch`. Reconstruct
untapped rows only for an exactly decodable plain completion.

Merge `provenance="replayed"` readings into existing thinking and visible
row shapes, preserving other instruments. Generated aggregates use
`last_content_index`, or the last visible raw index for `stop_sequence`
when available. Stage updates against the starting revision.
`LoomTree.publish_backfill` checks revision, reservations and measurements
under lock before replacing any rows. A changed revision raises
`InvalidNodeOperationError` (400). A nonempty publish advances once.

## Backends and entry points

| Operation | PyTorch | MLX session |
|---|---|---|
| Controls, branches and geometry replay | session decode and Loom replay | same host paths via bridged residuals and logits, supported Programs and overlays only |
| Trace divergence | no model | no model |

POST `/drowse/v1/probes/{name}/backfill` (FastAPI `{name:path}` for slashes)
and `/drowse/v1/reflex/divergence` in `server/compiler_routes.py`. The latter
uses visible token rows and supplied probabilities or exp(clamped logprob).
WS `/drowse/v1/sessions/{session_id}/stream` takes `reflexes` (≤ 16, one
non-fork reply), emits `reflex_pause` and includes events in the done result.
Single-reply WS refuses `branch_on_doubt`. Automatic branching is Python-only
through the helper, also called by `drowse experiment reflex`.
`drowse experiment backfill` saves the updated tree to `--output`.

`tests/reflex/` covers decode, branches, divergence, replay and adapter
receipts. See also `tests/compile_out/test_routes.py` for WS and HTTP and
`tests/backends/test_gtkv_and_specs.py` for greedy MLX branches.
