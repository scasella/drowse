import assert from "node:assert/strict";
import { createServer } from "vite";

const server = await createServer({ appType: "custom", logLevel: "error", server: { middlewareMode: true, watch: null, ws: false } });
const load = path => server.ssrLoadModule("/src/" + path);
try {
  const { installRuntimeClient } = await load("lib/runtime/registry.ts");
  const runtime = { mode: "http", instruments: {}, tree: {}, profiles: {}, probes: {}, manifolds: {} };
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

  const { default: Controls } = await load("panels/inspector/ReflexControls.svelte");
  const controls = render(Controls).body;
  for (const label of ["Reflexes", "Anti-collapse", "Verify pause", "Attach a geometry probe"]) {
    assert.ok(controls.includes(label), label);
  }
  assert.match(controls, /<fieldset[^>]*disabled/);
  const {
    reflexConfig, activeReflexSpecs, reflexEventState, clearReflexEvents, recordReflexEvents,
    applyDivergenceReport, divergenceState,
    probeRack, setHighlightTarget, chatLog, ensureRuntimeChannel, sendSubmit, sendGenerate,
    sendFork, sendTextFork, toasts,
  } = await load("lib/stores.svelte.ts");
  const { antiCollapse, verifyPause } = reflexConfig;
  assert.equal(activeReflexSpecs(["truth"]), undefined);
  antiCollapse.enabled = true;
  const stop = { kind: "anti_collapse", action: "stop", window: 32, repetition_threshold: 0.5,
    entropy_floor: 0, patience: 3, pulse_temperature: 1.5 };
  assert.deepEqual(activeReflexSpecs([]), [stop]);
  Object.assign(antiCollapse, { action: "pulse", window: 3, repetition_threshold: 2, patience: 2.9,
    entropy_floor: -1, pulse_temperature: 1.8 });
  const pulse = { ...stop, action: "pulse", window: 4, repetition_threshold: 1, patience: 2, pulse_temperature: 1.8 };
  assert.deepEqual(activeReflexSpecs([]), [pulse]);
  Object.assign(verifyPause, { enabled: true, probe: "truth", threshold: -0.2 });
  const threshold = { ...pause, action: "stop", threshold: -0.2, mu: 0, sigma: 1 };
  assert.deepEqual(activeReflexSpecs(["truth"]), [pulse, threshold]);
  Object.assign(verifyPause, { mode: "divergence", divergence_threshold: 0.7, mu: -1, sigma: 2 });
  const divergence = { ...threshold, divergence_threshold: 0.7, mu: -1, sigma: 2 };
  assert.deepEqual(activeReflexSpecs(["truth"]), [pulse, divergence]);
  assert.deepEqual(activeReflexSpecs(["other"]), [pulse]);
  antiCollapse.enabled = false;
  assert.equal(activeReflexSpecs([]), undefined);

  // Exercise the actual outgoing UI frames, including both fork paths.
  let emit;
  const sent = [];
  runtime.events = {
    isOpen: true, async open() {},
    subscribe(listener) { emit = listener; return () => {}; },
    subscribeState: () => () => {},
    send: frame => sent.push(frame),
  };
  runtime.tree.get = async () => ({
    rev: 1, root_id: "root", active_node_id: "leaf", cast: {},
    nodes: [
      { id: "root", parent_id: null, role: "system", text: "" },
      { id: "leaf", parent_id: "root", role: "assistant", text: "", recipe: {}, finish_reason: null },
    ],
    children_of: { root: ["leaf"], leaf: [] },
  });
  runtime.profiles.list = async () => ({ profiles: [] });
  runtime.manifolds.list = async () => ({ manifolds: [] });
  runtime.probes.list = async () => ({ probes: [{ name: "lens", family: "lens" }, { name: "truth", family: "geometry" }] });
  await ensureRuntimeChannel({ sessionFresh: true });
  antiCollapse.enabled = true;
  const enabled = render(Controls).body;
  for (const label of ["Temperature pulse", "Pulse temp", "Geometry probe", "Divergence", "μ", "σ"]) {
    assert.ok(enabled.includes(label), label);
  }
  const frame = async (send, events = []) => {
    await send;
    assert.equal(sent.length, 1);
    const result = sent.pop();
    const node_id = events.length ? "leaf" : null;
    emit({ type: "started", node_id, sibling_index: 0, sibling_count: 1 });
    if (events.length) {
      emit({ type: "reflex_pause", node_id, ...events.at(-1) });
      assert.equal(toasts.entries.at(-1).message, "Paused by verify_pause at token #4");
      assert.equal(reflexEventState.byNode.get(node_id).length, 1);
    }
    emit({ type: "done", node_id, sibling_index: 0, sibling_count: 1,
      result: { finish_reason: events.length ? "reflex_stop" : "stop", reflex_events: events } });
    return result;
  };
  const events = [
    { kind: "anti_collapse", action: "pulse", position: 2, repetition_rate: 0.8 },
    { kind: "verify_pause", action: "reflex_pause", position: 4, epistemic_divergence: 0.75 },
  ];
  assert.deepEqual((await frame(sendSubmit("ask", "user", "assistant"), events)).reflexes, [pulse, divergence]);
  assert.deepEqual(chatLog.turns.at(-1).reflexEvents, events);
  assert.deepEqual(reflexEventState.byNode.get("leaf"), events);
  assert.match(render(Controls).body, /gap 0.750/);
  assert.deepEqual((await frame(sendGenerate({ n: 1 }))).reflexes, [pulse, divergence]);
  verifyPause.divergence_threshold = 0;
  assert.deepEqual((await frame(sendGenerate())).reflexes, [pulse, { ...divergence, divergence_threshold: 0 }]);
  for (const send of [
    () => sendSubmit("append", "user", null),
    () => sendSubmit("ask", "user", "assistant", { n: 2 }),
    () => sendGenerate({ n: 2 }),
    () => sendGenerate({ stateless: true }),
    () => sendFork("leaf", 0, 1),
    () => sendTextFork("leaf", 0, "text"),
  ]) assert.ok(!("reflexes" in await frame(send())));
  verifyPause.probe = "lens";
  assert.deepEqual((await frame(sendGenerate())).reflexes, [pulse]);
  verifyPause.probe = "truth";
  probeRack.active = ["lens"];
  assert.deepEqual((await frame(sendGenerate())).reflexes, [pulse]);

  // WebMCP freezes explicit rules when the job is admitted. Recheck the rack at dispatch.
  const { sessionState } = await load("lib/stores.svelte.ts");
  sessionState.info = { model_id: "fixture", config: {} };
  runtime.sessions = { get: async () => sessionState.info };
  const jobs = {
    list: () => [],
    get: () => ({}),
    start: (_, run) => run({ id: "queued", signal: new AbortController().signal }),
  };
  const generate = createGenerationTools().find(tool => tool.name === "drowse_start_generation");
  probeRack.active = ["truth"];
  const job = generate.execute({ reflexes: [pause] }, { runtime, jobs });
  probeRack.active = ["lens"];
  await assert.rejects(job, /attached geometry probe/);
  assert.equal(sent.length, 0);

  const { DIVERGENCE_TARGET, HIGHLIGHT_SAT } = await load("lib/tokens.ts");
  const { highlightScoreFor, isDoubtSpanToken, doubtSpanTooltip } = await load("lib/highlight.ts");
  const score = tok => highlightScoreFor(tok, DIVERGENCE_TARGET);
  const live = { text: "live", logprob: Math.log(0.9), probes: { lens: 2, truth: 0 } };
  setHighlightTarget(DIVERGENCE_TARGET);
  assert.equal(score(live), undefined);
  probeRack.active = ["lens", "truth"];
  assert.equal(score(live), 0.4 * HIGHLIGHT_SAT);
  assert.ok(isDoubtSpanToken(live));
  assert.match(doubtSpanTooltip(live), /Confabulation divergence 0.400.*p=0.900.*z=0.000/);
  assert.equal(score({ ...live, logprob: -Infinity }), undefined);
  const tokens = [live, { text: "a" }, { text: "b" }, { text: "c" }, { text: "d" }];
  const report = {
    divergence: [0, 0.6, 0.5, -0.1, null], spans: [{ start: 1, end: 3, peak_divergence: 0.6 }],
    scored_tokens: 4, flagged_tokens: 2, mean_divergence: 0.25, peak_divergence: 0.6,
  };
  applyDivergenceReport(tokens, "truth", report);
  assert.deepEqual(tokens.map(score), [0, 0.6 * HIGHLIGHT_SAT, 0.5 * HIGHLIGHT_SAT, 0, undefined]);
  assert.deepEqual(tokens.map(isDoubtSpanToken), [false, true, true, false, false]);
  assert.equal(doubtSpanTooltip(tokens[3]), "Confabulation divergence -0.100");
  const { default: Chat } = await load("panels/Chat.svelte");
  chatLog.turns.at(-1).tokens = tokens;
  const chat = render(Chat).body;
  assert.equal(chat.match(/class="[^"]*doubt-span/g)?.length, 2);
  assert.match(chat, /data-tip="Confabulation divergence 0.600"/);
  assert.match(chat, /paused by reflex/);
  assert.match(chat, /verify_pause \(reflex_pause @ #4\)/);
  setHighlightTarget(null);
  assert.ok(isDoubtSpanToken(tokens[1]));
  assert.equal(doubtSpanTooltip(tokens[3]), undefined);
  const revision = divergenceState.revision;
  applyDivergenceReport([], "truth", report);
  assert.equal(divergenceState.revision, revision + 1);
  assert.equal(score(tokens[1]), undefined);
  assert.equal(isDoubtSpanToken(tokens[1]), false);
  clearReflexEvents();
  assert.equal(reflexEventState.byNode.size, 0);
  assert.equal(reflexEventState.last, null);
  assert.equal(chatLog.turns.at(-1).reflexEvents, undefined);
  assert.doesNotMatch(render(Controls).body, /gap 0.750/);

  // A restore from another client can reuse the entire active path.
  for (const duringRecovery of [false, true]) {
    recordReflexEvents("leaf", events);
    if (duringRecovery) emit({ type: "resync", dropped: 1 });
    emit({ type: "tree_mutated", op: "restore", rev: 1 });
    await ensureRuntimeChannel();
    assert.equal(reflexEventState.byNode.size, 0);
    assert.equal(reflexEventState.last, null);
  }
  console.log("Compiler, historical readings and optional HTTP tools passed");
} finally { await server.close(); }
