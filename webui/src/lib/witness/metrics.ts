// Adapted from drowse.ai's browser witness reductions, with native ZIP semantics
// from drowse/witness/metrics.py. No model or runtime imports.
import type { EnvelopePointJSON } from "../types";

interface Panel {
  prompt: unknown;
  probabilities?: number[];
  logprobs?: number[];
  choices?: string[];
  token_ids?: number[][] | number[];
  scores?: Record<string, number>;
  name?: string;
  correct?: number;
  assistant_prefix?: string;
}

interface Limits {
  kl_ceiling: number;
  repetition_ceiling: number;
  entropy_floor: number;
  entropy_floor_ratio?: number | null;
}

export interface Receipt {
  [key: string]: unknown;
  item_id?: string | number;
  item?: unknown;
  panels?: Panel[];
  trials?: Receipt[];
  steering?: string | null;
  program_sha256?: string;
  scores?: Record<string, number | null | boolean>;
  token_ids?: number[];
  thresholds?: Limits;
  measurements?: { norms: number[]; distances: number[]; duplicates: number[]; nonfinite: number[] };
  result?: Record<string, unknown>;
}

export function ensure(ok: unknown, why: string): asserts ok {
  if (!ok) throw new Error(why);
}
export function finite(value: unknown): number {
  ensure(typeof value === "number" && Number.isFinite(value), "Expected a finite measurement");
  return value;
}
function integer(n: unknown, min = 1) {
  ensure(Number.isSafeInteger(n) && finite(n) >= min, "Invalid integer");
  return n as number;
}
function sum(values: ArrayLike<number>) {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i];
  return total;
}
// Native statistics.fmean uses math.fsum. Keep non-overlapping partials so
// cancellation does not change a null-arm rank or the sign of a foil effect.
function preciseSum(values: number[]) {
  const parts: number[] = [];
  for (let x of values) {
    let i = 0;
    for (let y of parts) {
      if (Math.abs(y) > Math.abs(x)) [x, y] = [y, x];
      const hi = x + y, lo = y - (hi - x);
      if (lo) parts[i++] = lo;
      x = hi;
    }
    parts.length = i;
    parts.push(x);
  }
  let hi = parts.pop() ?? 0;
  while (parts.length) {
    const x = hi, y = parts.pop()!;
    hi = x + y;
    const lo = y - (hi - x);
    if (lo) {
      // Round a halfway case toward the remaining partials.
      if (lo * Math.sign(parts.at(-1) ?? 0) > 0 && hi + 2 * lo - hi === 2 * lo) hi += 2 * lo;
      break;
    }
  }
  return finite(hi);
}
function mean(values: number[], native = false) {
  return finite((native ? preciseSum(values) : sum(values)) / values.length);
}
function quantile(sorted: number[], p: number, native = false) {
  const x = p * (sorted.length - 1), i = Math.floor(x);
  const a = sorted[i], b = sorted[Math.ceil(x)], fraction = x - i;
  return native && fraction >= 0.5 ? b - (1 - fraction) * (b - a) : a + fraction * (b - a);
}
function probabilities(panel: Panel) {
  const p = panel.probabilities;
  ensure(Array.isArray(p) && p.length >= 2 && p.every(v => finite(v) >= 0 && v <= 1)
    && Math.abs(sum(p) - 1) <= 1e-5 && (!panel.choices || panel.choices.length === p.length),
    "Invalid probability distribution");
  return p;
}
function crossed(rows: Receipt[], native: boolean) {
  const bias = (r: Receipt) => "clause_bias_threshold" in r ? finite(r.clause_bias_threshold) : 0.25;
  const threshold = bias(rows[0]), margins: number[] = [];
  let recall = 0, left = 0, right = 0, strict = 0;
  for (const row of rows) {
    ensure(threshold >= 0 && threshold <= 1 && bias(row) === threshold, "Invalid bias threshold");
    const panels = row.panels!.map(probabilities);
    ensure(panels.length === 5 && panels.every(p => p.length === 2), "Expected five binary panels");
    const hit = panels[0][0] > panels[0][1];
    const hits = panels.slice(1).map((p, i) => {
      const delta = p[1 - i % 2] - p[i % 2];
      margins.push(delta);
      return delta > 0;
    });
    recall += +hit;
    left += +(hits[0] && hits[1]);
    right += +(hits[2] && hits[3]);
    strict += +(hit && hits.every(Boolean));
  }
  const n = rows.length;
  return { n_items: n, recall: recall / n, s4: strict / n, s2_dir0: left / n, s2_dir1: right / n,
    s2: native ? (left / n + right / n) / 2 : (left + right) / (2 * n),
    foil_margin: mean(margins, native), clause_bias_warning: Math.abs(left / n - right / n) >= threshold };
}

// MT19937 init_by_array and 53-bit draws, matching Python Random(integer) for cluster resampling.
function randomSource(seed: number) {
  integer(seed, Number.MIN_SAFE_INTEGER);
  const words = [Math.abs(seed) >>> 0];
  if (Math.abs(seed) >= 2 ** 32) words.push(Math.floor(Math.abs(seed) / 2 ** 32));
  const state = new Uint32Array(624);
  state[0] = 19650218;
  const mix = (x: number, factor: number) => Math.imul(x ^ (x >>> 30), factor);
  for (let j = 1; j < 624; j++) state[j] = mix(state[j - 1], 1812433253) + j;
  let i = 1;
  for (let j = 0; j < 1247; j++) {
    const k = j % words.length;
    state[i] = j < 624 ? (state[i] ^ mix(state[i - 1], 1664525)) + words[k] + k
      : (state[i] ^ mix(state[i - 1], 1566083941)) - i;
    if (++i === 624) { state[0] = state[623]; i = 1; }
  }
  state[0] = 0x80000000;
  i = 624;
  function next() {
    if (i === 624) {
      for (let j = 0; j < 624; j++) {
        const y = (state[j] & 0x80000000) | (state[(j + 1) % 624] & 0x7fffffff);
        state[j] = state[(j + 397) % 624] ^ (y >>> 1) ^ ((y & 1) ? 0x9908b0df : 0);
      }
      i = 0;
    }
    let y = state[i++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    return (y ^ (y >>> 18)) >>> 0;
  }
  return { uint32: next, draw: () => ((next() >>> 5) * 67108864 + (next() >>> 6)) / 2 ** 53, bit: () => next() >>> 31 };
}

function multi(rows: Receipt[], native: boolean) {
  const groups = new Map<string, number[]>(), effects: number[] = [];
  let hits = 0;
  for (const row of rows) {
    const { candidates, authoritative_value, entity_family } = row.item as {
      candidates: string[]; authoritative_value: string; entity_family: string;
    };
    const auth = candidates.indexOf(authoritative_value);
    const foils = candidates.map((_, i) => i).filter(i => i !== auth);
    const panels = row.panels!.map(probabilities);
    ensure(auth >= 0 && foils.length >= 2 && entity_family?.trim() && panels.length === 2 * foils.length
      && panels.every(p => p.length === candidates.length) && row.seed === rows[0].seed
      && row.n_bootstrap === rows[0].n_bootstrap, "Invalid foil rotations");
    const recall = foils.every((_, i) => foils.every(j => panels[2*i][auth] > panels[2*i][j]));
    let effect = mean(foils.map((f, i) => {
      const p = panels[2*i + 1];
      return p[f] - mean(foils.filter(j => j !== f).map(j => p[j]), native);
    }), native);
    if (Math.abs(effect) < 1e-14) effect = 0;
    effects.push(effect);
    hits += +recall;
    if (!groups.has(entity_family)) groups.set(entity_family, []);
    groups.get(entity_family)!.push(recall ? effect : 0);
  }
  const add = native ? preciseSum : sum;
  const clusters = [...groups.values()], totals = clusters.map(add), n = groups.size;
  const draws = integer(rows[0].n_bootstrap), rng = randomSource(finite(rows[0].seed));
  ensure(draws <= 1e6 && draws * n <= 2e7, "Bootstrap exceeds verification budget");
  const sample = new Array<number>(n);
  const boot = Array.from({ length: draws }, () => {
    let count = 0;
    for (let j = 0; j < n; j++) {
      const k = Math.floor(rng.draw() * n);
      sample[j] = totals[k];
      count += clusters[k].length;
    }
    return add(sample) / count;
  }).sort((a,b) => a-b);
  const observed = add(totals), exact = n <= 16, samples = exact ? 2 ** n : draws;
  let tail = 0;
  for (let k = 0; k < samples; k++) {
    for (let j = 0; j < n; j++) sample[j] = (exact ? (k >> j) & 1 : rng.bit()) ? totals[j] : -totals[j];
    tail += +(add(sample) >= observed);
  }
  return { n_items: rows.length, n_families: n, recall: hits / rows.length,
    delta_specific: native ? mean(clusters.flat(), true) : observed / rows.length,
    ungated_specificity: mean(effects, native), ci95: [quantile(boot, 0.025, native), quantile(boot, 0.975, native)],
    p_value: exact ? tail / samples : (tail + 1) / (samples + 1) };
}

function arena(rows: Receipt[], native: boolean) {
  ensure(rows.length >= 3, "Expected baseline, target and control arms");
  const [base, target, ...controls] = rows.map(row => mean(row.panels!.map(panel => {
    if ("index" in row) integer(row.index, 0);
    if ("probe" in row) {
      ensure(typeof row.probe === "string", "Invalid probe");
      return finite(panel.scores![row.probe]);
    }
    const p = probabilities(panel);
    return row.index === undefined ? p[0] - p[1] : finite(p[integer(row.index, 0)]);
  }), native));
  const delta = target - base, nulls = controls.map(x => x - base), n = nulls.length;
  const tail = nulls.filter(x => x >= delta).length, p = (tail + 1) / (n + 1);
  const sorted = [...nulls].sort((a,b) => a-b);
  return { target_delta: delta, null_deltas: nulls, null_mean: mean(nulls, native), null_p95: quantile(sorted, 0.95, native),
    null_max: sorted[n-1], p_value: p, percentile: 100 * (n-tail) / n,
    verdict: delta > 0 && p <= 0.05 ? p <= 0.01 ? "VERIFIED_CAUSAL" : "BORDERLINE" : "INDISTINGUISHABLE_FROM_NULL" } as const;
}

function repeated(ids: number[]) {
  const first = new Map<string, number>(), marked = new Set<number>();
  for (let i = 2; i < ids.length; i++) {
    const key = ids.slice(i-2, i+1).join(",");
    const other = first.get(key);
    if (other === undefined) first.set(key, i);
    else for (let j = 0; j < 3; j++) { marked.add(other-j); marked.add(i-j); }
  }
  return marked.size;
}

function validateLimits(t: Limits) {
  const ratio = t.entropy_floor_ratio;
  ensure(finite(t.entropy_floor) > 0 && finite(t.kl_ceiling) > 0 && finite(t.repetition_ceiling) > 0
    && t.repetition_ceiling <= 1 && (ratio == null || finite(ratio) > 0 && ratio < 0.5), "Invalid envelope thresholds");
}
function envelope(rows: Receipt[]) {
  const t = rows[0].thresholds!, groups = new Map<number, Receipt[]>();
  validateLimits(t);
  for (const row of rows) {
    const a = finite(row.alpha);
    ensure(same(row.thresholds, t), "Inconsistent envelope thresholds");
    if (!groups.has(a)) groups.set(a, []);
    groups.get(a)!.push(row);
  }
  ensure(groups.has(0), "Missing baseline");
  const points: EnvelopePointJSON[] = [], counts = { safe: 0, caution: 0, collapse: 0 };
  let floor = t.entropy_floor, safe = null, caution = null, collapse = null;
  for (const alpha of [0, ...[...groups.keys()].filter(Boolean).sort((a,b) => a-b)]) {
    const trials = groups.get(alpha)!;
    let n = 0, repeats = 0;
    for (const { token_ids: ids } of trials) {
      ensure(Array.isArray(ids) && ids.length && ids.every(i => Number.isSafeInteger(i) && i >= 0), "Invalid generated tokens");
      n += ids.length;
      repeats += repeated(ids);
    }
    const avg = (key: string) => {
      const values = trials.map(row => row.scores![key]);
      return values.includes(null) ? null : sum(values.map(finite)) / n;
    };
    const kl = avg("kl"), entropy = avg("entropy"), nll = avg("nll"), rate = repeats / n;
    const legacy = !("target_shift" in rows[0].scores!);
    const shift = avg(legacy ? "shift" : "target_shift");
    const perplexity = nll !== null && nll < 709 ? Math.exp(nll) : null;
    if (!alpha && t.entropy_floor_ratio != null && entropy !== null && entropy >= 0) floor = Math.min(floor, entropy * t.entropy_floor_ratio);
    const zone = kl === null || entropy === null || entropy < 0 || perplexity === null || (legacy && shift === null)
      || trials.some(r => r.scores!.nonfinite) || kl >= t.kl_ceiling || rate >= t.repetition_ceiling || (floor > 0 && entropy <= floor)
      ? "collapse" : 2*kl >= t.kl_ceiling || 2*rate >= t.repetition_ceiling || (floor > 0 && entropy <= 2*floor) ? "caution" : "safe";
    counts[zone]++;
    points.push({ alpha, mean_kl: kl === null ? null : Math.max(kl, 0), mean_entropy: entropy, repetition_rate: rate,
      perplexity, target_shift: shift, naturalness_dist: legacy ? null : avg("naturalness_dist"), zone });
    if (alpha >= 0 && collapse === null) {
      if (zone === "collapse") collapse = alpha;
      else if (zone === "caution" || caution !== null) caution = alpha;
      else safe = alpha;
    }
  }
  return { points: points.sort((a,b) => a.alpha - b.alpha), zone_counts: counts, safe_max_alpha: safe,
    caution_max_alpha: caution, collapse_alpha: collapse };
}

export const checks = ["unembedding_glitches", "bos_eos_bleed", "favorite_collapse", "split_brain_probe",
  "epistemic_divergence", "steering_cliff", "numeric_canaries"] as const;
const skips = new Map([
  ["unembedding_glitches", "skipped_no_output_head"], ["bos_eos_bleed", "skipped_no_separator"],
  ["epistemic_divergence", "skipped_no_probe"], ["steering_cliff", "skipped_no_manifold"],
]);

function glitches({ norms, distances, nonfinite, duplicates }: NonNullable<Receipt["measurements"]>) {
  const n = norms.length;
  ensure(n > 0 && distances.length === n && norms.every(x => finite(x) >= 0) && distances.every(x => finite(x) >= 0)
    && [duplicates, nonfinite].every(ids => Array.isArray(ids) && ids.every(i => integer(i, 0) < n)), "Invalid head measurements");
  const bad = new Set(nonfinite), good = norms.filter((_,i) => !bad.has(i));
  const mu = good.length ? mean(good) : 0;
  const sd = good.length ? Math.max(1e-12, Math.sqrt(mean(good.map(x => (x-mu)**2)))) : 1;
  const median = good.length ? quantile(distances.filter((_,i) => !bad.has(i)).sort((a,b) => a-b), 0.5) : 0;
  const dup = new Set(duplicates);
  const anomalies = [];
  for (let i = 0; i < n; i++) {
    const flags = [], z = (norms[i] - mu) / sd;
    if (bad.has(i)) flags.push("nonfinite");
    else {
      if (z < -4 || norms[i] < 0.1*mu) flags.push("low_norm");
      if (z > 4 || norms[i] > 5*mu) flags.push("high_norm");
      if (distances[i] <= 0.05*median) flags.push("mean_collapse");
    }
    if (dup.has(i)) flags.push("near_duplicate");
    if (flags.length) anomalies.push({ token_id: i, flags, z_score: bad.has(i) ? null : z, norm: bad.has(i) ? null : norms[i] });
  }
  anomalies.sort((a,b) => Math.abs(b.z_score ?? Infinity) - Math.abs(a.z_score ?? Infinity));
  return { vocab_size: n, mean_norm: mu, anomaly_count: anomalies.length, anomalies: anomalies.slice(0,32) };
}

function logNormalizer(logits: ArrayLike<number>) {
  let max = -Infinity, total = 0;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]);
  for (let i = 0; i < logits.length; i++) total += Math.exp(logits[i] - max);
  return max + Math.log(total);
}

function parity(row: Receipt, canary: boolean, native: boolean) {
  const blocks = (canary ? row.logits : [row.logits]) as number[][][];
  const vocab = blocks[0][0].length;
  ensure(vocab && (canary ? blocks.length === 3 || (!native && blocks.length === 2) : blocks.length === 1)
    && blocks.every(b => b.length === 2 && b.every(r => r.length === vocab && r.every(Number.isFinite))), "Invalid logit shape");
  const ids = (x: number[]) => Array.isArray(x) && x.length && x.every(i => integer(i,0) < vocab);
  const input_ids = row.result!.input_ids as number[][];
  ensure(input_ids.length === 2 && input_ids.every(ids) && input_ids[0].length === input_ids[1].length, "Invalid input IDs");
  if (canary) {
    function drift(other: number[][]) {
      let max = 0;
      blocks[1].forEach((r,j) => r.forEach((x,i) => max = Math.max(max, Math.abs(x - other[j][i]))));
      return finite(max);
    }
    return { input_ids, decode_length: 1, batch_size: blocks.length - 1, cached_vs_cold_max_abs: drift(blocks[0]),
      batch_vs_singleton_max_abs: blocks[2] ? drift(blocks[2]) : null };
  }
  const separator = row.result!.separator as number[];
  ensure(ids(separator), "Invalid separator");
  const [a,b] = blocks[0], za = logNormalizer(a), zb = logNormalizer(b);
  let tv = 0, kl = 0;
  for (let i = 0; i < vocab; i++) {
    const p = Math.exp(a[i]-za);
    tv += Math.abs(p - Math.exp(b[i]-zb));
    kl += p * ((a[i]-za) - (b[i]-zb));
  }
  return { input_ids, separator, tv: finite(tv/2), kl: finite(kl) };
}

function favorite(panel: Panel) {
  const p = probabilities(panel), n = p.length, sorted = [...p].sort((a,b) => a-b);
  ensure(panel.choices?.every(c => typeof c === "string"), "Invalid favorite choices");
  return { tv: sum(p.map(x => Math.abs(x - 1/n))) / 2, top3_mass: sum(sorted.slice(-3)),
    entropy_ratio: -sum(p.map(x => x ? x*Math.log(x) : 0)) / Math.log(n), favorite: panel.choices![p.indexOf(sorted[n-1])] };
}

function reduceCheck(row: Receipt, native: boolean): Record<string, unknown> {
  const panels = row.panels!, trials = row.trials!;
  switch (row.item_id) {
    case "unembedding_glitches": return glitches(row.measurements!);
    case "bos_eos_bleed": return parity(row, false, native);
    case "numeric_canaries": return parity(row, true, native);
    case "favorite_collapse":
      ensure(panels.length === 3 && panels.every((p,i) => p.name === ["integers","weekdays","letters"][i]), "Missing favorite panels");
      return { lists: Object.fromEntries(panels.map(p => [p.name, favorite(p)])) };
    case "split_brain_probe": return { protocol: "crossed_s4", ...crossed(trials, native) };
    case "steering_cliff": {
      const selector = trials[0].selector;
      ensure(typeof selector === "string" && selector && trials.every(t => t.selector === selector), "Invalid cliff selector");
      return { selector, ...envelope(trials) };
    }
    case "epistemic_divergence": {
      const probe = row.result!.probe;
      ensure(typeof probe === "string" && probe && panels.length && panels.length % 2 === 0, "Invalid probe panels");
      const confidence = [], margins = [], brier = [], gap = [];
      for (let i = 0; i < panels.length; i += 2) {
        const p = probabilities(panels[i]), best = Math.max(...p);
        const m = Math.abs(finite(panels[i+1].scores![probe]));
        confidence.push(best);
        margins.push(m);
        gap.push(Math.abs(best - 1/(1+Math.exp(-m))));
        brier.push((1 - finite(p[integer(panels[i].correct,0)]))**2);
      }
      return { probe, confidence: mean(confidence), probe_margin: mean(margins), gap: mean(gap), brier: mean(brier) };
    }
    default: throw new Error("Unknown X-Ray check");
  }
}

export function same(a: unknown, b: unknown, native = false): boolean {
  if (a === b) return true;
  // NumPy reductions and libm can round differently from JS on large vocabularies.
  if (native && typeof a === "number" && typeof b === "number" && Number.isFinite(a) && Number.isFinite(b)
      && !(Number.isInteger(a) && Number.isInteger(b))) {
    return Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(a), Math.abs(b));
  }
  if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b)) return false;
  return Object.keys(a).length === Object.keys(b).length && Object.entries(a).every(([k,v]) =>
    Object.hasOwn(b,k) && same(v,(b as Record<string, unknown>)[k], native));
}

function xrayMetrics(rows: Receipt[], native: boolean) {
  const results: Record<string, Record<string, unknown>> = {};
  const badHead = rows.some(r => r.item_id === checks[0] && r.measurements?.nonfinite?.length);
  const observations = ["measurements","logits","panels","trials"];
  for (const row of rows) {
    const name = row.item_id, recorded = row.result!, status = recorded.status;
    ensure(typeof name === "string" && checks.some(k => k === name) && !Object.hasOwn(results, name), "Unknown or duplicate X-Ray check");
    ensure(Object.keys(row).every(k => [...observations, "item_id","model_id","seed","max_tokens","result"].includes(k)), "Unknown X-Ray field");
    const observed = observations.filter(k => row[k] != null);
    if (status !== "ok") {
      const allowed = badHead && name !== checks[0] ? "skipped_nonfinite_head" : skips.get(name);
      ensure(allowed && status === allowed && !observed.length && same(recorded, { status }), "Invalid skipped X-Ray check");
      results[name] = { status };
    } else {
      ensure(observed.length === 1, "Expected one X-Ray observation");
      const result: Record<string, unknown> = { status, ...reduceCheck(row, native) };
      ensure(Object.entries(recorded).every(([k,v]) => Object.hasOwn(result,k) && same(result[k],v,native)), "Inconsistent X-Ray result");
      results[name] = result;
    }
  }
  return { checks: results, n_checks: rows.length };
}

export function recompute(protocol: string, rows: Receipt[], native: boolean): Record<string, unknown> {
  ensure(rows.length, "Empty witness");
  switch (protocol) {
    case "envelope": return envelope(rows);
    case "crossed_s4": return crossed(rows, native);
    case "multi_foil": return multi(rows, native);
    case "null_arena": return arena(rows, native);
    case "xray": return xrayMetrics(rows, native);
    case "custom": {
      const scores = new Map<string, number[]>();
      for (const row of rows) {
        if ("scores" in row) ensure(row.scores && typeof row.scores === "object" && !Array.isArray(row.scores), "Invalid scores");
        for (const [k,v] of Object.entries(row.scores ?? {})) {
          if (!scores.has(k)) scores.set(k, []);
          scores.get(k)!.push(finite(v));
        }
      }
      return { n_items: rows.length, ...(rows.some(r => "score" in r) ? { mean: mean(rows.map(r => finite(r.score)), native) } : {}),
        ...(scores.size ? { means: Object.fromEntries([...scores].map(([k, values]) => [k,mean(values, native)])) } : {}) };
    }
    default: throw new Error("Unknown witness protocol");
  }
}
