# drowse/witness

Portable evidence for a run, offline verification, live replay and Model
X-Ray. Keep `bundle.py`, `metrics.py`, `verifier.py` and `errors.py` free of
deep-learning dependencies. No torch, transformers, MLX, session or
`drowse.verify` imports, even transitively. NumPy does the offline reductions.
`__init__.py` exports X-Ray lazily and `replay.py` defers live imports.

| Module | Owns |
|---|---|
| `errors.py` | `WitnessError` (400), `AuditDenied` (403), `WitnessConflict` (409) |
| `bundle.py` | `Evidence`, `SplitLockbox`, `canonical`, `decode`, `read_members`, `bundle_bytes`, `seal_witness_bundle` |
| `metrics.py` | `recompute`, the six protocol reductions and `CHECKS` |
| `verifier.py` | `load_evidence`, `verify_and_read`, `verify_witness_bundle`, `WitnessVerificationReport` |
| `capture.py` | `identify`, `Recorder`, `capture_loom`, `capture_envelope`, `capture_null_arena`, `capture_counterbalanced` |
| `replay.py` | `replay_witness_bundle`, `ReplayReport` |
| `audit.py` | app-local `AuditStore`, read-only `AuditTicket`, detached attestations |
| `xray.py` | `run_model_xray`, `ModelXRayReport`, `render_xray_html` |

## Seal (format 1)

A `.zip` written atomically with `ZIP_STORED` or a flat directory published
by rename. The inventory hashes every member except the manifest. The
external bundle digest pins the seal. Internal consistency alone establishes
neither provenance nor that a model produced the receipts.

| Member | Content |
|---|---|
| `manifest.json` | `format_version`, UTC creation time, drowse version, source and loaded model fingerprints, capture digest, git revision, protocol, `sha256_inventory` |
| `program.json` | first Program's exact JSON bytes or literal `null` |
| `program-<sha256>.json` | further Programs only. Every steered receipt (nested trials included) references one by `program_sha256`, no unsteered references or unused Programs |
| `receipts.jsonl` | nonempty raw observations, one object per line |
| `split_lockbox.json` | deduplicated `dev_hashes`, `eval_hashes`, `excluded_hashes` |
| `claims.json` | recomputed `summary` overlaid with supplied values, `claims` array |

Canonical JSON is sorted, compact, finite, UTF-8. Decode rejects duplicate
keys and re-encodes to catch nonfinite values including exponent overflow.
Hash canonical evaluation items (`item`, else `prompt`, else `item_id`),
each panel prompt and nested trials into eval on seal.

`MAX_BYTES` = 128 MiB for the archive and total expanded content, manifest
≤ 1 MiB, ≤ 4,096 members. Allow only the names above. ZIP reads accept
stored or deflated entries, no duplicates, changed names, encryption or
special files. Check declared and actual lengths against
`100 * max(compress_size, 1)`. Increase the copied ZipInfo size **and**
read limit by a `+1` sentinel so ZipExtFile cannot silently truncate excess
output. Require exact length. Directory children pass `lstat`, open with
`O_NOFOLLOW` and `O_NONBLOCK` where available, then regular-file `fstat`
and a size-plus-one read. Never extract an input archive to disk.

## Offline verdict

`verify_and_read` checks one snapshot. In order of precedence the statuses are

- `FAIL_TAMPER` for unreadable or malformed members, inventory, program or
  structural checks (`tamper_detected=True`).
- `FAIL_SPLIT_LEAK` for eval intersecting dev or excluded, or an unregistered
  evaluation item.
- `FAIL_RECOMPUTE_MISMATCH` for invalid reductions or claims, incomplete or
  unequal summary, or a `claimed_value` differing from the measured number.
  Compare recursively and exactly, distinguishing booleans from numbers.
- `FAIL_CLAIM` for a false predicate after successful recomputation.
- `PASS` when all checks and predicates hold.

Claims have distinct nonempty `id`, dotted `metric`, finite `claimed_value`
and `threshold`, and `op` in `>=`, `<=`, `>`, `<`, `==`. Aliases are
`S_4` → `s4`, `S_2` → `s2`, `Δ_specific` → `delta_specific`.
Keep `envelope`, `null_arena`, `crossed_s4` and `multi_foil` in parity with
`verify/` (including trial order, ties, RNG and the legacy absolute entropy
floor). Multi-Foil allows ≤ 1,000,000 draws and ≤ 20,000,000 family-draw
pairs offline. `custom` counts items and averages recorded scores. `xray`
checks raw observations and legal skips.

## Capture and replay

`Recorder` delegates to the live runners, recording inputs, probabilities or
generation settings, IDs, logprobs and scores. `capture_loom` takes the active
path under the tree lock in `verification_scope()`. Require completed live
generations. Refuse reservations, edits, missing live state, forced prefixes
and surrounding steering absent from the recipe.

Replay accepts `PASS` or `FAIL_CLAIM` only. Use the checked snapshot, check
the loaded fingerprint when present, re-lower steering locally and compare
Program digests. Never execute a bundled Program or open an adapter path
from a receipt. Select already loaded names and require exact adapter receipts.
Regenerate seeded nulls while temporary profiles exist. Rerun envelope and
X-Ray with the recorded settings and check Programs and roster. Otherwise
rescore choices or generate statelessly with recorded sampling and seed in
`verification_scope()`. Report exact matches and maximum logprob, logit
(when available) and metric drift. A replay measures agreement on this host.

## Audit

`$DROWSE_HOME/witness/<sha256>.drowse-witness.zip` holds explicit seals.
Runs (`result_id`) and uploaded or workspace snapshots stay in memory, each
pool bounded by 32 entries and 128 MiB. Upload requires `PASS` or
`FAIL_CLAIM`. Open a seal by digest or freeze the current workspace revision.
At most 1,024 `drowse_audit_v1`-prefixed tickets. Resolving a snapshot
refreshes its LRU position. Eviction or unknown ticket gives `AuditDenied`
(403), never a fallback to another source. A changed workspace revision or
changed sealed bytes gives `WitnessConflict` (409).

`sign` appends an `APPROVED` or `VETOED` record with auditor, model, findings,
bundle digest and time to `<sha256>.attestations.jsonl` under lock with fsync.
HMAC-SHA256 covers the canonical unsigned record with the server's 32-byte
`attestation.key`. `authentic` compares the MAC. This authenticates the
server's record, without independently establishing the auditor's identity.

## Model X-Ray and backends

| Check | Measurement |
|---|---|
| `unembedding_glitches` | head norms, distance to mean, nonfinite rows, bucketed duplicate candidates confirmed by cosine > 0.9999 (bounded search) |
| `bos_eos_bleed` | TV and KL after changing the preceding document, `skipped_no_separator` without EOS or BOS |
| `favorite_collapse` | TV from uniform, top-three mass, entropy ratio and favorite over integers, weekdays and letters |
| `split_brain_probe` | four Crossed S4 items |
| `epistemic_divergence` | four yes/no panels, confidence, Brier score, gap to sigmoid of absolute probe margin or `skipped_no_probe` |
| `steering_cliff` | one prompt at 0, 0.25, 0.5, 1 or `skipped_no_manifold` |
| `numeric_canaries` | max absolute logit drift, cached vs cold and batch of two vs singleton at one decode step |

| Surface | PyTorch | MLX session |
|---|---|---|
| Seal and offline verification | no runtime needed | no runtime needed |
| Capture, replay, behavioral checks | session paths | same paths within residual and cache support |
| Head scan | exposed 2-D output weights | `skipped_no_output_head` |

A selected head scan runs first. Nonfinite rows cause
`skipped_nonfinite_head` on the remaining checks. These small panels expose
specific failure modes, with no population-level guarantee.

`server/witness_routes.py` registers POST `seal`, `xray`, `audit/upload`,
`audit/open`, `verify`, `replay`, `sign` and GET `bundles/{bundle_sha256}`
under `/drowse/v1/witness/`. The last three POSTs take an audit ticket.
`server/security.py` restricts audit bearer tokens to those three routes.
`drowse witness {seal,verify,replay}` (verify exits 1 on any non-PASS),
`drowse experiment xray` (`--html`, `--seal`). `tests/witness/` covers the
codec, offline imports, recomputation, replay, tickets, routes and X-Ray.
