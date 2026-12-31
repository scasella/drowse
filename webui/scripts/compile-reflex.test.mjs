import assert from "node:assert/strict";
import { createServer } from "vite";

const server = await createServer({ appType: "custom", logLevel: "error", server: { middlewareMode: true, watch: null, ws: false } });
const load = path => server.ssrLoadModule("/src/" + path);
try {
  const { installRuntimeClient } = await load("lib/runtime/registry.ts");
  const runtime = { mode: "http", instruments: {}, tree: {}, profiles: {}, probes: {} };
  installRuntimeClient(runtime);
  const { shownSections, goto, route } = await load("lib/stores/rooms.svelte.ts");
  const available = () => shownSections("artifacts").some(row => row.value === "compile");
  assert.equal(available(), false);
  const { createServiceTools } = await load("lib/webmcp/serviceTools.ts");
  const tools = createServiceTools().filter(t => t.services?.some(key => key.startsWith("compiler.")));
  assert.equal(tools.length, 3);
  assert.ok(tools.every(tool => tool.available({ runtime })));
  const { HttpRuntimeClient } = await load("lib/runtime/http-client.ts");
  runtime.compiler = new HttpRuntimeClient().compiler;
  assert.ok(available() && tools.every(tool => !tool.available({ runtime })));
  goto("artifacts", "compile");
  assert.equal(route.section, "compile");
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push([url, init.method, JSON.parse(init.body)]);
    return Response.json({ ok: true });
  };
  const run = (name, input) => tools.find(tool => tool.name === name).execute({ ...input, request_id: "test" }, { runtime });
  const corpus = { selector: "truth", texts: ["a","b","c","d"], domain: "trace", layer_band: "late", layers: [1, 2] };
  await run("drowse_compile_probe", corpus);
  await run("drowse_backfill_probe", { name: "local/truth", leaf_node_id: "leaf" });
  await run("drowse_probe_divergence", { probe_name: "truth", node_id: "leaf" });
  assert.deepEqual(calls, [
    ["/drowse/v1/compile/distill","POST",corpus],
    ["/drowse/v1/probes/local%2Ftruth/backfill","POST",{ leaf_node_id: "leaf" }],
    ["/drowse/v1/reflex/divergence","POST",{ probe_name: "truth", node_id: "leaf" }],
  ]);
  const { render } = await server.ssrLoadModule("svelte/server");
  const { default: Panel } = await load("panels/rooms/artifacts/Compile.svelte");
  const { default: History } = await load("panels/rack/ProbeHistory.svelte");
  const panel = render(Panel).body;
  for (const label of ["Compile a probe", "Geometry probe", "Domain", "Layer band", "Corpus", "holdout only"]) assert.ok(panel.includes(label));
  const history = render(History, { props: { name: "truth" } }).body;
  assert.match(history, /Backfill thread/);
  assert.match(history, /Confabulation Divergence/);
  const { FINISH_REASONS } = await load("lib/types.ts");
  assert.ok(FINISH_REASONS.includes("reflex_stop"));
  const { createGenerationTools } = await load("lib/webmcp/generation.ts");
  const { validateInput } = await load("lib/webmcp/validation.ts");
  const compiler = tools.find(tool => tool.name === "drowse_compile_probe").inputSchema;
  validateInput(compiler, corpus);
  assert.throws(() => validateInput(compiler, { ...corpus, layer_band: "early" }));
  assert.throws(() => validateInput(compiler, { ...corpus, layers: [1.5] }));
  const schema = createGenerationTools().find(tool => tool.name === "drowse_start_generation").inputSchema;
  const pause = { kind: "verify_pause", probe: "truth" };
  validateInput(schema, { reflexes: [pause, { kind: "anti_collapse" }] });
  assert.throws(() => validateInput(schema, { reflexes: [{ ...pause, kind: "branch_on_doubt" }] }), /verify_pause/);
  assert.throws(() => validateInput(schema, { reflexes: Array(17).fill(pause) }), /too many/);
  assert.match(schema.properties.reflexes.description, /drowse_fork_token/);
  console.log("Compiler, historical readings and optional HTTP tools passed");
} finally { await server.close(); }
