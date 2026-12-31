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
  console.log("Verification slider, probe selectors and optional HTTP capability passed");
} finally { await server.close(); }
