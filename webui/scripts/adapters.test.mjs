import assert from "node:assert/strict";
import { createServer } from "vite";

const server = await createServer({ appType: "custom", logLevel: "error", server: { middlewareMode: true, watch: null, ws: false } });
const load = path => server.ssrLoadModule("/src/" + path);
try {
  const { installRuntimeClient } = await load("lib/runtime/registry.ts");
  const client = { mode: "fake", instruments: {}, tree: {}, profiles: {}, probes: {} };
  installRuntimeClient(client);
  const { shownSections } = await load("lib/stores/rooms.svelte.ts");
  const available = () => shownSections("artifacts").some(row => row.value === "adapters");
  assert.equal(available(), false);
  const { createServiceTools } = await load("lib/webmcp/serviceTools.ts");
  const tools = createServiceTools().filter(t => t.name.startsWith("drowse_adapter_"));
  assert.equal(tools.length, 8);
  assert.ok(tools.every(t => t.available({ runtime: client })));
  const { HttpRuntimeClient } = await load("lib/runtime/http-client.ts");
  client.adapters = new HttpRuntimeClient().adapters;
  assert.ok(available());
  assert.ok(tools.every(t => !t.available({ runtime: client })));
  const calls = [];
  const info = { name: "test", format: "mlx", enabled: true, scale: 1, sha256: "c".repeat(64),
    layers: null, sites: null, positions: null, available_sites: ["o_proj"], available_layers: [1, 2] };
  globalThis.fetch = async (url, init) => {
    calls.push([url, init.method ?? "GET", init.body && JSON.parse(init.body)]);
    return Response.json(init.method ? info : { adapters: [info] });
  };
  const { refreshAdapters, colorCollisions, adapterState } = await load("lib/stores/adapters.svelte.ts");
  await refreshAdapters();
  assert.equal(adapterState.mounted[0].name, "test");
  const update = tools.find(t => t.name === "drowse_adapter_update");
  await update.execute({ name: "test", scale: -1, request_id: "changed" }, { runtime: client });
  assert.deepEqual(calls.find(c => c[1] === "PATCH"), ["/drowse/v1/adapters/test", "PATCH", { scale: -1 }]);
  const { render } = await server.ssrLoadModule("svelte/server");
  const { default: Panel } = await load("panels/rooms/artifacts/Adapters.svelte");
  const html = render(Panel).body;
  for (const label of ["Load LoRA", "o_proj", "ΔW anatomy", "Scan collisions", "Compare completions"]) assert.ok(html.includes(label), label);
  const token = { tokenId: 7 };
  assert.ok(colorCollisions([token], [{ token_id: 7, position: 0, kl: .03 }]));
  const { highlightScoreFor } = await load("lib/highlight.ts");
  assert.ok(highlightScoreFor(token, "__collision__") > 0);
  assert.equal(colorCollisions([token], [{ token_id: 8, position: 0, kl: .03 }]), false);
  assert.equal(highlightScoreFor(token, "__collision__"), undefined);
  console.log("Adapter controls, optional service, WebMCP and exact token coloring passed");
} finally { await server.close(); }
