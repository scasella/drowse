import assert from "node:assert/strict";
import { createServer } from "vite";

const server = await createServer({
  appType: "custom", logLevel: "error",
  server: { middlewareMode: true, watch: null, ws: false },
});
try {
  const { installRuntimeClient } = await server.ssrLoadModule("/src/lib/runtime/registry.ts");
  const client = { mode: "fake", instruments: {}, templates: {} };
  installRuntimeClient(client);
  const { render } = await server.ssrLoadModule("svelte/server");
  const { default: Slider } = await server.ssrLoadModule("/src/lib/Slider.svelte");
  const { default: Lab } = await server.ssrLoadModule("/src/drawers/TemplateLabDrawer.svelte");
  const props = { min: -1, max: 1, value: .2 };
  assert.doesNotMatch(render(Slider, { props }).body, /linear-gradient/);
  const { positiveZones, stabilityTrack } = await server.ssrLoadModule("/src/lib/stability.ts");
  const empty = positiveZones({ points: [] });
  assert.equal(empty.max, 0);
  assert.equal(stabilityTrack(empty, -1, 1), undefined);
  assert.equal(positiveZones({ points: [{ alpha: 0.8 }, { alpha: 0.2 }] }).max, 0.8);
  const zones = { min: 0, max: .8, safeMax: .2, cautionMax: .4, collapseAt: .6 };
  const track = render(Slider, { props: { ...props, zones } }).body;
  assert.match(track, /linear-gradient.*0\.5\).*var\(--deep\).*0\.6\).*var\(--ink3\).*0\.7\).*var\(--late\).*0\.8\).*0\.9\)/);
  assert.match(render(Lab).body, /require the local HTTP server/);
  assert.doesNotMatch(render(Lab).body, /Crossed S4/);
  const { HttpRuntimeClient } = await server.ssrLoadModule("/src/lib/runtime/http-client.ts");
  client.verify = new HttpRuntimeClient().verify;
  assert.equal(typeof client.verify.envelope, "function");
  assert.equal(typeof client.verify.nullTest, "function");
  assert.equal(typeof client.verify.rivals, "function");
  assert.equal(typeof client.verify.counterbalanced, "function");
  assert.match(render(Lab).body, /Crossed S4/);
  const { probeRack } = await server.ssrLoadModule("/src/lib/stores.svelte.ts");
  const { default: Inspector } = await server.ssrLoadModule("/src/drawers/ProbeInspectorDrawer.svelte");
  function inspect(selector, labels = ["calm", "excited"]) {
    const name = "alias";
    probeRack.entries.set(name, {
      request: { selector },
      info: { name, family: "geometry", manifold: "mood", layers: [1], is_affine: true,
        intrinsic_dim: 1, node_count: labels.length, node_labels: labels },
    });
    return render(Inspector, { props: { params: { name } } }).body;
  }
  const variant = "lab/mood:role-guide";
  const multi = inspect(variant);
  assert.match(multi, /data-tip="lab\/mood:role-guide%calm"/);
  assert.match(multi, /Target node/);
  assert.match(multi, /Steering scale/);
  assert.match(multi, /type="number"[^>]*value="0.25"/);
  const positioned = inspect(variant + "%excited");
  assert.match(positioned, /data-tip="lab\/mood:role-guide%excited"/);
  assert.doesNotMatch(positioned, /Target node/);
  assert.match(inspect(variant, ["calm"]), /data-tip="lab\/mood:role-guide"/);
  assert.match(inspect(""), /data-tip="mood%calm"/);
  assert.match(multi, /Test vs\. other concepts/);
  const { rivals, ...without } = client.verify;
  client.verify = without;
  assert.doesNotMatch(inspect(variant), /Test vs\. other concepts/);
  client.verify = { ...without, rivals };

  const text = html => html.replace(/<!--.*?-->/g, "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
  const { default: NullResult } = await server.ssrLoadModule("/src/drawers/NullResult.svelte");
  const nullResult = (family, rest = {}) => text(render(NullResult, { props: { busy: false, onretest() {}, result: {
    target_delta: 0.2, null_mean: 0.01, null_deltas: [0.1, 0.05], p_value: 0.01, verdict: "VERIFIED_CAUSAL", ...rest,
    family: { size: 1, adjusted_p: 0.01, level: 0.05, survives: true, nulls_needed: 19, ...family },
  } } }).body);
  const alone = nullResult({});
  assert.match(alone, /^Verified causal/);
  assert.doesNotMatch(alone, /orrected|Retest/);
  assert.match(nullResult({ size: 3, adjusted_p: 0.03 }), /^Verified causal.*p 0\.01 · corrected p 0\.03.*the 3 recorded tests/);
  const many = { size: 34, adjusted_p: 0.34, survives: false, nulls_needed: 679 };
  const lost = nullResult(many);
  assert.match(lost, /^Not significant after correction.*corrected p 0\.34.*Retest vs\. 679 randoms/);
  assert.doesNotMatch(lost, /Verified/);
  // A random direction already beat it, so more of them cannot bring p down to the bar.
  assert.doesNotMatch(nullResult(many, { null_deltas: [0.1, 0.3], verdict: "BORDERLINE" }), /Retest/);
  assert.match(nullResult(many, { verdict: "INDISTINGUISHABLE_FROM_NULL" }), /^Indistinguishable from null/);

  const { default: RivalResults } = await server.ssrLoadModule("/src/drawers/RivalResults.svelte");
  const rival = (selector, pole, lift, isolated_lift) => ({ selector, pole, lift, isolated_lift, cosine: 0.4 });
  const rivalResult = (report) => render(RivalResults, { props: { report: {
    selector: "default/formal.casual%formal", lift: 4, isolated_lift: 2, matching: 1, skipped: {}, verdict: "ENTANGLED",
    rivals: [rival("default/technical.accessible", -1, 3, null), rival("default/deceptive", -1, -0.5, 0.1)], ...report,
  } } }).body;
  const shared = rivalResult({});
  assert.match(text(shared), /^Shared, with a part of its own.*half its change at the same strength: 1 of 2\./);
  assert.match(text(shared), /formal \+4\.00 \+2\.00 accessible \+3\.00 none less deceptive −0\.50 \+0\.10/);
  assert.match(shared, /data-tip="default\/technical\.accessible, cosine −0\.40"/);
  assert.doesNotMatch(text(shared), /Show all|Left out/);
  const flat = text(rivalResult({ verdict: "NO_LIFT", lift: -1, matching: 0, skipped: { "default/stale": "refit it" },
    rivals: Array.from({ length: 7 }, (_, i) => rival(`default/c${i}`, 1, -i, null)) }));
  assert.match(flat, /^No lift It does not raise/);
  assert.match(flat, /c4.*Show all 7 Left out stale\./);
  assert.doesNotMatch(flat, /c5/);
  console.log("Verification slider, probe selectors and optional HTTP capability passed");
} finally { await server.close(); }
