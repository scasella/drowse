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
  const { default: Panel, peakFrobenius } = await load("panels/rooms/artifacts/Adapters.svelte");
  assert.equal(peakFrobenius([]), 0);
  assert.equal(peakFrobenius([{ frobenius: 3 }, { frobenius: 2 }]), 3);
  const html = render(Panel).body;
  for (const label of ["Load LoRA", "o_proj", "ΔW anatomy", "Scan collisions", "Compare completions"]) assert.ok(html.includes(label), label);
  for (const label of ["Nullspace leakage", "Measure leakage", "Preview site filter", "Preview input nullspace"]) assert.ok(html.includes(label), label);
  const { default: AdapterCompare } = await load("panels/workbench/AdapterCompare.svelte");
  info.available_sites = ["q_proj", "v_proj", "o_proj"];
  info.sites = ["q_proj", "o_proj"];
  await refreshAdapters();
  const comparison = render(AdapterCompare).body;
  const chips = [...comparison.matchAll(/<button[^>]*class="chip\b[^"]*"[^>]*>([^<]+)<\/button>/g)];
  assert.deepEqual(chips.map(match => match[1]), ["q_proj", "o_proj"]);
  const token = { tokenId: 7 };
  assert.ok(colorCollisions([token], [{ token_id: 7, position: 0, kl: .03 }]));
  const { highlightScoreFor } = await load("lib/highlight.ts");
  assert.ok(highlightScoreFor(token, "__collision__") > 0);
  assert.equal(adapterState.details.get(token).kl, .03);
  assert.equal(adapterState.peakKl, .03);
  assert.equal(colorCollisions([token], [{ token_id: 8, position: 0, kl: .03 }]), false);
  assert.equal(highlightScoreFor(token, "__collision__"), undefined);
  assert.equal(adapterState.details.get(token), undefined);
  assert.equal(adapterState.peakKl, 0);

  const { chatLog } = await load("lib/stores/chat.svelte.ts");
  const { default: Strip } = await load("panels/rooms/TokenStrip.svelte");
  const tokens = [{ tokenId: 7, text: "Yes", rawIndex: 0 }, { tokenId: 8, text: ".", rawIndex: 1 }];
  chatLog.turns = [{ role: "assistant", generated: true, nodeId: "a1", text: "Yes.", tokens }];
  const rows = [
    { token_id: 7, position: 0, kl: .03, js: .01, probability_drop: .1, flip: true },
    { token_id: 8, position: 1, kl: .015, js: .005, probability_drop: -.1, flip: false },
  ];
  assert.ok(colorCollisions(tokens, rows));
  assert.equal(adapterState.details.get(tokens[0]), rows[0]);
  assert.doesNotMatch(render(Strip).body, /var\(--late\)|\bflip\b|data-tip="KL/);
  const shaded = render(Strip, { props: { showCollisions: true } }).body;
  assert.match(shaded, /color-mix\(in oklch, var\(--late\) 55%, transparent\)/);
  assert.match(shaded, /var\(--late\) 27\.5%/);
  assert.match(shaded, /class="[^"]*\bflip\b[^"]*"/);
  assert.match(shaded, /data-tip="KL 0\.03000 · JS 0\.01000 · Δp 0\.1000"/);

  const { sessionState } = await load("lib/stores/session.svelte.ts");
  sessionState.info = { model_id: "m", jlens_fitted: true, instruments: [{ family: "lens", capabilities: { token_readout: true } }] };
  const { select } = await load("lib/stores/selection.svelte.ts");
  select({ kind: "token", params: { turnIdx: 0, tokenIdx: 0 } });
  const { default: LensRoom } = await load("panels/rooms/LensRoom.svelte");
  const lens = render(LensRoom).body;
  assert.match(lens, /Scan reply collisions/);
  assert.match(lens, /KL 0\.0300 · JS 0\.0100 · Δp 0\.100 · flip/);
  assert.doesNotMatch(lens, /var\(--late\) 55%/);
  await refreshAdapters();
  assert.equal(adapterState.details.get(tokens[0]), rows[0]);
  info.scale = 2;
  await refreshAdapters();
  assert.equal(adapterState.details.get(tokens[0]), undefined);
  assert.equal(adapterState.scores.get(tokens[0]), undefined);
  assert.equal(adapterState.peakKl, 0);
  console.log("Adapter controls, optional service, WebMCP and exact token coloring passed");
} finally { await server.close(); }
