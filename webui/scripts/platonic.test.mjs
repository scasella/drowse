import assert from "node:assert/strict";
import { createServer } from "vite";

const server = await createServer({ appType: "custom", logLevel: "error", server: { middlewareMode: true, watch: null, ws: false } });
const load = path => server.ssrLoadModule("/src/" + path);
try {
  const { installRuntimeClient } = await load("lib/runtime/registry.ts");
  const refreshes = [];
  const runtime = {
    mode: "http", instruments: {}, tree: {}, probes: {},
    manifolds: { async list() { refreshes.push("catalog"); return { manifolds: [] }; } },
    profiles: { async list() { refreshes.push("profiles"); return { profiles: [] }; } },
  };
  installRuntimeClient(runtime);
  const { onArtifactUpdate } = await load("lib/artifactUpdates.ts");
  const unsubscribe = onArtifactUpdate(area => refreshes.push(area));
  const { createServiceTools } = await load("lib/webmcp/serviceTools.ts");
  const tools = createServiceTools().filter(t => t.services.some(key => key.startsWith("platonic.")));
  assert.equal(tools.length, 4);
  assert.ok(tools.every(tool => tool.available({ runtime })));
  const { HttpRuntimeClient } = await load("lib/runtime/http-client.ts");
  runtime.platonic = new HttpRuntimeClient().platonic;
  assert.ok(tools.every(tool => !tool.available({ runtime })));
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push([url, init.method, JSON.parse(init.body)]);
    return Response.json(JSON.parse(init.body).save ? { saved_variant: "local/mood:from-source" } : { ok: true });
  };
  const run = (name, input) => tools.find(tool => tool.name === name).execute({ ...input, request_id: "test" }, { runtime });
  const pack = { name: "local/mood" };
  const source = { units: ["L1/Q0"], probe_prompts: ["Is rain wet?"] };
  const transfer = { signature: {}, contrast_items: [{ prompt: "Is ice hot?", direction: -1 }] };
  await run("drowse_export_anchors", pack);
  await run("drowse_platonic_transfer", pack);
  assert.deepEqual(refreshes, []);
  const saved = await run("drowse_platonic_transfer", { ...pack, save: true });
  assert.equal(saved.saved_variant, "local/mood:from-source");
  assert.deepEqual(refreshes, ["catalog", "profiles", "manifolds"]);
  unsubscribe();
  await run("drowse_export_circuit", source);
  await run("drowse_transfer_circuit", transfer);
  assert.deepEqual(calls, [
    ["/drowse/v1/platonic/export-anchors", "POST", pack],
    ["/drowse/v1/platonic/transfer", "POST", pack],
    ["/drowse/v1/platonic/transfer", "POST", { ...pack, save: true }],
    ["/drowse/v1/units/export-circuit", "POST", source],
    ["/drowse/v1/units/transfer-circuit", "POST", transfer],
  ]);
  const { render } = await server.ssrLoadModule("svelte/server");
  const { default: Circuit } = await load("panels/rooms/CircuitTransfer.svelte");
  const { default: Packs } = await load("drawers/ManifoldPacksDrawer.svelte");
  assert.match(render(Circuit, { props: { service: runtime.platonic, selected: "L1/Q0" } }).body, /Add L1\/Q0/);
  assert.match(render(Packs).body, /Transport to current model/);
  delete runtime.platonic;
  assert.doesNotMatch(render(Packs).body, /Transport to current model/);
} finally {
  await server.close();
}
