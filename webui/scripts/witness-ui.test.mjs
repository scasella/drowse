import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { strToU8, zipSync } from "fflate";
import { createServer } from "vite";

const sha = data => createHash("sha256").update(data).digest("hex");
const canonical = data => JSON.stringify(data, (_, v) => v && typeof v === "object" && !Array.isArray(v)
  ? Object.fromEntries(Object.keys(v).sort().map(k => [k, v[k]])) : v);
const zip = (files, level = 6) => zipSync(Object.fromEntries(Object.entries(files).map(([k,v]) => [k, strToU8(v)])), { level });
const json = files => JSON.stringify({ bundle_sha256: sha(canonical(files)), files });

function fixture({ change = () => {}, protocol = "custom" } = {}) {
  const files = {
    "program.json": "null",
    "receipts.jsonl": canonical({ item_id: "example", score: 2 }) + "\n",
    "split_lockbox.json": canonical({ dev_hashes: [], eval_hashes: [sha('"example"')], excluded_hashes: [] }),
    "claims.json": canonical({ summary: { n_items: 1, mean: 2 },
      claims: [{ id: "minimum", metric: "mean", op: ">=", threshold: 2, claimed_value: 2 }] }),
  };
  change(files);
  files["manifest.json"] = canonical({
    format_version: 1, created_at_utc: "2026-12-31T00:00:00Z", drowse_version: "test", protocol,
    model_source_fingerprint: null, loaded_model_fingerprint: null,
    sha256_inventory: Object.fromEntries(Object.entries(files).map(([name, value]) => [name, sha(value)])),
  });
  return files;
}

const server = await createServer({ appType: "custom", logLevel: "error", server: { middlewareMode: true, watch: null, ws: false } });
const fetchBefore = globalThis.fetch;
try {
  const load = path => server.ssrLoadModule("/src/" + path);
  const { installRuntimeClient } = await load("lib/runtime/registry.ts");
  const runtime = { mode: "http", instruments: {} };
  installRuntimeClient(runtime);
  const { shownSections } = await load("lib/stores/rooms.svelte.ts");
  const shown = () => shownSections("model").some(section => section.value === "witness");
  assert.equal(shown(), false);
  const { HttpRuntimeClient } = await load("lib/runtime/http-client.ts");
  runtime.witness = new HttpRuntimeClient().witness;
  assert.equal(shown(), true);
  const { render } = await server.ssrLoadModule("svelte/server");
  const { default: ModelWitness } = await load("panels/rooms/ModelWitness.svelte");
  const body = render(ModelWitness).body;
  for (const label of ["Run 7-Point Model X-Ray", "Seal current thread", "Zero-DL Offline Witness Verifier",
    "Re-run on my GPU", "Verify Sealed", 'aria-label="Witness bundle file"']) assert.ok(body.includes(label), label);

  const { genStatus } = await load("lib/stores/chat.svelte.ts");
  genStatus.active = true;
  const generating = render(ModelWitness).body;
  assert.match(generating, /<button[^>]*disabled[^>]*>Run 7-Point Model X-Ray/);
  assert.match(generating, /<button[^>]*disabled[^>]*>Seal current thread/);
  assert.match(generating, /<input(?![^>]*disabled)[^>]*type="file"/);
  genStatus.active = false;

  const { verifyWitnessBundle: verify } = await load("lib/witness/verifyWitnessBundle.ts");
  globalThis.fetch = () => assert.fail("Offline verification made a request");
  const files = fixture(), archive = zip(files), wrapper = json(files);
  for (const data of [archive, zip(files, 0), wrapper, strToU8(wrapper)]) {
    const result = verify(data);
    assert.equal(result.status, "PASS", result.findings.join(", "));
    assert.equal(result.predicates.minimum, true);
    assert.equal(result.discrepancies, 0);
  }
  assert.equal(verify(archive).bundle_sha256, sha(archive));
  assert.equal(verify(wrapper).bundle_sha256, sha(canonical(files)));
  const changed = change => fixture({ change });
  for (const invalid of [
    zip({ ...files, "receipts.jsonl": '{"item_id":"other"}\n' }),
    zip({ ...files, "../unsafe": "null" }),
    zip(changed(f => f["receipts.jsonl"] = "")),
    zip(changed(f => f["receipts.jsonl"] = '{"item_id":"example","score":1,"score":2}\n')),
    zip(changed(f => f["receipts.jsonl"] = '{"item_id":"example","score":1e999}\n')),
    zip(changed(f => f["program.json"] = "{}")),
    zip(changed(f => f["program.json"] = " ".repeat(100000) + "{}")),
    json(changed(f => f["receipts.jsonl"] = '{"item_id":"example","score":2,"steering":"signal"}\n')),
    wrapper.replace(sha(canonical(files)), "0".repeat(64)),
    wrapper.replace(/^{/, '{"files":{},'),
    json(fixture({ protocol: "unknown" })),
  ]) {
    const result = verify(invalid);
    assert.equal(result.status, "FAIL_TAMPER");
    assert.equal(result.tamper_detected, true);
  }
  for (const key of ["dev_hashes", "excluded_hashes"]) {
    const leak = changed(f => {
      const lock = JSON.parse(f["split_lockbox.json"]);
      lock[key] = lock.eval_hashes;
      f["split_lockbox.json"] = canonical(lock);
    });
    assert.equal(verify(zip(leak)).status, "FAIL_SPLIT_LEAK");
  }
  const nested = changed(f => f["receipts.jsonl"] = canonical({
    item_id: "example", score: 2, trials: [{ item: "example", panels: [{ prompt: "missing" }] }],
  }) + "\n");
  assert.equal(verify(json(nested)).status, "FAIL_SPLIT_LEAK");
  const claim = changed(f => f["claims.json"] = f["claims.json"].replace('">="', '">"'));
  assert.equal(verify(zip(claim)).status, "FAIL_CLAIM");
  const mismatch = changed(f => f["receipts.jsonl"] = f["receipts.jsonl"].replace("2", "3"));
  assert.equal(verify(json(mismatch)).status, "FAIL_RECOMPUTE_MISMATCH");

  // Python preserves integral floats and escapes Unicode before hashing evaluation items.
  const native = changed(f => {
    const item = '{"label":"\\u00e9","weight":1.0}';
    f["receipts.jsonl"] = '{"item":' + item + ',"score":2.0}\n';
    f["split_lockbox.json"] = canonical({ dev_hashes: [], eval_hashes: [sha(item)], excluded_hashes: [] });
  });
  assert.equal(verify(zip(native)).status, "PASS");

  function nativeReport(protocol, rows, summary) {
    const bundle = fixture({ protocol, change(f) {
      f["receipts.jsonl"] = rows.map(canonical).join("\n") + "\n";
      f["claims.json"] = canonical({ claims: [], summary });
      const ids = rows.flatMap(r => [r.item ?? r.item_id, ...(r.panels ?? []).map(p => p.prompt)]);
      f["split_lockbox.json"] = canonical({ dev_hashes: [], eval_hashes: ids.map(id => sha(canonical(id))), excluded_hashes: [] });
    } });
    return verify(zip(bundle, 0));
  }
  const scores = [1e16, 1, -1e16].map(score => ({ item_id: "example", score }));
  assert.equal(nativeReport("custom", scores, { n_items: 3, mean: 1 / 3 }).status, "PASS");
  const panel = (...probabilities) => ({ prompt: "Choose", probabilities });
  const direct = panel(1,0), foil = panel(0,1);
  const crossed = [{ item_id: "test", panels: [direct, foil, direct, foil, direct] }];
  assert.equal(nativeReport("crossed_s4", crossed, {
    n_items: 1, recall: 1, s4: 1, s2_dir0: 1, s2_dir1: 1, s2: 1, foil_margin: 1, clause_bias_warning: false,
  }).status, "PASS");
  const rotations = [{ item: { candidates: ["a","b","c"], authoritative_value: "a", entity_family: "letter" },
    panels: [panel(1,0,0), panel(0,1,0), panel(1,0,0), panel(0,0,1)], seed: 4, n_bootstrap: 50 }];
  assert.equal(nativeReport("multi_foil", rotations, {
    n_items: 1, n_families: 1, recall: 1, delta_specific: 1, ungated_specificity: 1, ci95: [1,1], p_value: 0.5,
  }).status, "PASS");
  const arms = [foil, direct, panel(0.5,0.5)].map(p => ({ item_id: "arm", panels: [p] }));
  assert.equal(nativeReport("null_arena", arms, {
    target_delta: 2, null_deltas: [1], null_mean: 1, null_p95: 1, null_max: 1,
    p_value: 0.5, percentile: 100, verdict: "INDISTINGUISHABLE_FROM_NULL",
  }).status, "PASS");
  const baseline = [{ item_id: "baseline", alpha: 0, thresholds: { entropy_floor: 1, kl_ceiling: 1, repetition_ceiling: 0.5 },
    token_ids: [1,2,3,1,2,3], scores: { entropy: 18, kl: 0, nll: 0, shift: 0 } }];
  assert.equal(nativeReport("envelope", baseline, {
    points: [{ alpha: 0, mean_kl: 0, mean_entropy: 3, repetition_rate: 1, perplexity: 1,
      target_shift: 0, naturalness_dist: null, zone: "collapse" }],
    zone_counts: { safe: 0, caution: 0, collapse: 1 }, safe_max_alpha: null, caution_max_alpha: null, collapse_alpha: 0,
  }).status, "PASS");
  const canary = { item_id: "numeric_canaries", result: { status: "ok", input_ids: [[0],[1]] },
    logits: [[[1,2],[2,3]], [[1,2],[2,4]], [[1,2],[2,6]]] };
  const summary = { n_checks: 1, checks: { numeric_canaries: { ...canary.result, decode_length: 1, batch_size: 2,
    cached_vs_cold_max_abs: 1, batch_vs_singleton_max_abs: 2 } } };
  assert.equal(nativeReport("xray", [canary], summary).status, "PASS");
  canary.logits[1][1][1] = 9;
  assert.equal(nativeReport("xray", [canary], summary).status, "FAIL_RECOMPUTE_MISMATCH");

  const { setApiKey } = await load("lib/runtime/http-auth.ts");
  setApiKey("test");
  const digest = sha(archive);
  globalThis.fetch = async (path, init) => {
    assert.equal(init.headers.Authorization, "Bearer test");
    if (path === "/drowse/v1/witness/bundles/" + digest) return new Response(archive);
    assert.equal(path, "/drowse/v1/witness/audit/upload");
    assert.equal(init.method, "POST");
    assert.deepEqual(JSON.parse(init.body), { bundle_base64: "test" });
    return Response.json({ audit_id: "ticket" });
  };
  assert.equal(sha(new Uint8Array(await (await runtime.witness.download(digest)).arrayBuffer())), digest);
  assert.equal((await runtime.witness.uploadAudit({ bundle_base64: "test" })).audit_id, "ticket");
  globalThis.fetch = async () => Response.json({ detail: "No such sealed bundle" }, { status: 400 });
  await assert.rejects(runtime.witness.download(digest), /No such sealed bundle/);
  console.log("Witness room, authenticated transfers, ZIP and browser verification passed");
} finally {
  globalThis.fetch = fetchBefore;
  await server.close();
}
