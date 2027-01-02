// Exercise the same imports as both the lazy Compare room and the offline viewer.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createServer } from "vite";

const server = await createServer({ appType: "custom", logLevel: "silent",
  server: { middlewareMode: true, watch: null, ws: false } });
const load = path => server.ssrLoadModule("/src/" + path);
const originalFetch = globalThis.fetch;
try {
  const { installRuntimeClient } = await load("lib/runtime/registry.ts");
  const { HttpRuntimeClient } = await load("lib/runtime/http-client.ts");
  const client = new HttpRuntimeClient();
  const verify = client.verify;
  client.verify = undefined;
  installRuntimeClient(client);
  const { shownRooms, shownSections, goto, route } = await load("lib/stores/rooms.svelte.ts");
  const hasCompare = () => shownRooms().some(r => r.value === "compare");
  assert.equal(hasCompare(), false);
  goto("compare");
  assert.equal(route.room, "workbench");
  client.verify = { ...verify, calibrate: undefined };
  assert.ok(hasCompare());
  assert.deepEqual(shownSections("compare").map(s => s.value), ["replies"]);
  client.verify = verify;
  assert.deepEqual(shownSections("compare").map(s => s.value), ["replies", "calibrate"]);
  goto("compare", "replies");
  const { render } = await server.ssrLoadModule("svelte/server");
  const body = (component, props = {}) => render(component, { props }).body;
  const study = await load("lib/compare/study.ts");
  const { requestConditions, studyRequest, requestText } = await load("lib/compare/requests.ts");
  const { readSetup, reportDocument } = await load("lib/compare/files.ts");
  const { openComparison, runStudy, studyJob, stopStudy } = await load("lib/stores/compare.svelte.ts");
  const { genStatus } = await load("lib/stores/chat.svelte.ts");
  const { steerRack } = await load("lib/stores/steering.svelte.ts");
  const { sessionState } = await load("lib/stores/session.svelte.ts");
  const { default: Room } = await load("panels/rooms/CompareRoom.svelte");
  const { default: Portable } = await load("report/Report.svelte");
  const { default: Blind } = await load("panels/rooms/compare/BlindReview.svelte");

  const exercise = JSON.parse(readFileSync(new URL("../../drowse/data/formal-openings.json", import.meta.url), "utf8"));
  assert.deepEqual(study.exampleCases(), exercise.cases);
  const rows = study.exampleCases();
  rows[0].prompt = "New prompt";
  assert.notEqual(study.exampleCases()[0].prompt, rows[0].prompt);
  assert.equal(study.casesProblem(rows), null);
  rows.at(-1).prompt = "   ＮＥＷ     prompt";
  assert.match(study.casesProblem(rows), /repeats/);
  assert.match(study.casesProblem(rows.filter(c => c.split === "tune")), /held-out/);
  assert.deepEqual(study.strengths(".04, -0.2, 1e-3"), [.04, -.2, .001]);
  for (const s of ["", "0", ".2,.20", "NaN", "0.2,", "1e3000", ".66666667", "0xAB", "-0", Array.from({ length: 17 }, (_, i) => i + 1).join(",")])
    assert.equal(study.strengths(s), null, s);
  assert.equal(study.recipeFor("default/bright", 0), "");
  assert.equal(study.recipeFor("test/x%foo", 0.04), "0.04 test/x%foo");
  assert.equal(study.percent(.00098), "<0.1%");
  assert.equal(study.points(-.00028), "−0.03");
  assert.equal(study.tokenLabel(" \n", 8), "·↵");
  assert.equal(study.tokenLabel("�", 9), "#9");
  for (const piece of ["", "\n", "\t", " x", "मग", "xy\n", "\n if "]) {
    const { lead, body, trail } = study.replyPiece(piece);
    assert.equal(lead + body + trail, piece);
    assert.ok(!/^\s+$/u.test(body), "never collapse a standalone newline in a button");
  }
  assert.deepEqual(study.blindOrder(3, () => 0), [1, 2, 0]);
  const originals = [" It", "'s", " a", " cat", ".", "\n", "好", "奇", "心", "!"];
  const groups = study.replyWords(originals.map(text => ({ observed: { text } })));
  assert.deepEqual(groups.map(g => g.parts.map(p => p.index)), [[0, 1], [2], [3, 4], [5], [6, 7, 8, 9]]);
  assert.equal(groups.map(g => g.lead + g.parts.map(p => p.body).join("") + g.trail).join(""), originals.join(""));
  const cold = { namespace: "default", name: "warm.clinical", fit_mode: "pca", node_labels: ["warm", "clinical"],
    node_roles: [null, null], fitted_for_session: false, stale: false, tensor_variants: { m: ["raw"] } };
  const warm = { ...cold, fitted_for_session: true };
  const frozen = [cold, { ...warm, stale: true }, { ...warm, node_roles: ["tutor", null] }];
  assert.deepEqual(study.directions(frozen, "m"), []);
  const choices = study.directions([warm, { ...warm, namespace: "local", name: "curved",
    fit_mode: "authored", tensor_variants: { m: ["raw", "role-doctor", "sae-cat"] } }], "m");
  assert.equal(choices.length, 6);
  assert.ok(choices.some(c => c.curved && c.value === "local/curved:sae-cat%warm"));
  assert.ok(!choices.some(c => c.value.includes(":role-")));
  sessionState.info = { model_id: "m", is_base_model: false };
  steerRack.catalog = [cold];
  assert.match(body(Room), /Prepare warmth/);
  steerRack.catalog = [warm];
  assert.match(body(Room), /One prompt, three replies/);
  assert.match(body(Room), /96 tokens/);
  assert.match(body(Room), /Blind review/);
  goto("compare", "calibrate");
  assert.match(body(Room), /Run calibration/);
  openComparison({ kind: "starter", example: study.FORMAL });
  assert.equal(route.section, "replies");

  const spec = { prompt: "Standalone", instruction: "Use humor", steering: "0.12 warm", max_tokens: 4, trace: "bands" };
  assert.deepEqual(readSetup(JSON.stringify(spec)), { mode: "replies", spec });
  assert.deepEqual(readSetup(JSON.stringify({ format_version: 1, spec: exercise, outcome: "made-up" })),
                   { mode: "calibrate", spec: exercise });
  for (const data of [null, [], {}, { format_version: 2, spec }, { ...spec, seed: "7" }, { ...spec, trace: true },
      { ...spec, raw: 1 }, { ...spec, max_tokens: 129 }, { ...spec, another: true }, { ...spec, steering: null },
      { ...exercise, alphas: [] }, { ...exercise, cases: rows }, { ...exercise, scan_bands: 1 },
      { ...exercise, instruction: null, min_advantage: .01 }, { ...exercise, min_advantage: 0 },
      { ...exercise, min_gain: 0 }, { ...exercise, cases: [null] }, { ...exercise, max_drop: -1 }])
    assert.throws(() => readSetup(JSON.stringify(data)));
  assert.throws(() => readSetup('<script>alert(1)</script>'));

  const model = { model_id: "m", n_layers: 4, backend: "torch", quantization: "None", fingerprint: "f1", dtype: "torch.float32", drowse_version: "test" };
  assert.equal(study.modelLabel(model), "PyTorch · float32 · 4 layers");
  assert.equal(study.modelLabel({ ...model, backend: "webgpu" }), "WebGPU · float32 · 4 layers");
  assert.equal(study.modelLabel({ ...model, backend: "mlx", quantization: "4bit" }), "MLX · float32 · 4bit · 4 layers");
  const token = (text, token_id, kl, top) => ({
    observed: { text, token_id, logprobs: [Math.log(.25), Math.log(.5)] }, ranks: [2, 1], top_ids: [7, top], kl: [0, kl],
    alternatives: [{ text: "a", token_id: 7, logprobs: [Math.log(.5), Math.log(.4)] }],
  });
  const attack = '</script><script>alert("x")</script>$&';
  const tokens = [token("\n", 1, 0.1, 7), token(attack, 2, 0.7, 2), token("!", 3, .3, 3)];
  const reply = { condition: "base", tokens, text: "\n" + attack + "!", finish_reason: "stop", shared_prefix: 3,
    prompt_tokens: 4, mean_entropy: 2, mean_kl: 0, repetition_rate: 0, zone: "safe" };
  const report = { format_version: 1, model, spec, conditions: ["base", "steered"],
    replies: [reply, { ...reply, condition: "steered" }],
    effects: [{ layers: [0, 1], without_logprobs: [.4, .1, .6].map(Math.log), without_top_ids: [7, 7, 3],
      without_top_text: ["a", "a", "!"], without_top_logprobs: [.6, .9, .6].map(Math.log) }] };
  assert.equal(study.firstDifference(report, 1), null);
  assert.equal(study.peakShift(tokens, 1), 1);
  assert.deepEqual(study.topChanges(tokens, 1), [1, 2]);
  assert.equal(study.traceRows(report)[0].peak, 1);
  assert.deepEqual(study.traceRows(report)[0].flips, [1]);
  const html = body(Portable, { report });
  assert.doesNotMatch(html, /Use in Workbench|<script>alert/);
  assert.match(html, /Layer effects/);
  assert.match(html, /Use with the API/);
  assert.match(html, /Top prediction changed/);
  assert.match(html, /Next flip for/);
  assert.match(html, /data-mark="↵"/);
  assert.match(html, /Steered · token 2 of 3/);
  const blind = body(Blind, { report, reveal() {} });
  assert.match(blind, /Choose A/);
  assert.doesNotMatch(blind, /Steered|Original|Layer effects|default\//);
  const review = body(Portable, { report, blind: true });
  assert.match(review, /Choose A/);
  assert.match(review, /No preference/);
  assert.doesNotMatch(review, /Steered|Original|Layer effects|Save JSON|Use humor|0.12 warm|Offline report/);
  const decision = { order: [1, 0], pick: 0 };
  assert.equal(study.choiceLabel(report, decision), "Answer B · Original");
  assert.equal(study.choiceLabel(report, { ...decision, pick: "tie" }), "No preference");
  const saved = study.reviewText(report, decision);
  assert.ok(saved.includes(attack));
  assert.match(saved, /Answer A · Steered[\s\S]*Answer B · Original[\s\S]*Use humor/);
  const template = "<script type=\"application/json\">__DROWSE_STUDY_DATA__</script>";
  const reviewDoc = reportDocument('<div id="viewer"></div>' + template, report, true);
  assert.match(reviewDoc, /id="viewer" data-blind/);
  assert.doesNotMatch(reviewDoc, /<script>alert/);
  assert.throws(() => reportDocument(template, report, true));
  const document = reportDocument(template, report);
  assert.equal(document.match(/<\/script>/gu).length, 1);
  assert.deepEqual(JSON.parse(document.slice(document.indexOf(">") + 1, document.indexOf("</script>"))), report);
  assert.throws(() => reportDocument(template + template, report));
  const serve = { ...report, conditions: ["base", "steered", "prompted"] };
  const demo = studyRequest(serve, "openai", "steered");
  assert.match(requestText(demo, "http://localhost:8427").curl, /localhost:8427\/v1\/chat/);
  for (const origin of ["https://example.org", "http://localhost:10@elsewhere", "http://localhost/a", "file://"]) {
    assert.match(requestText(demo, origin).curl, /127\.0\.0\.1:8000\/v1\/chat/);
  }
  assert.deepEqual(studyRequest(serve, "study", "base"), { path: "/drowse/v1/verify/compare", body: spec });
  for (const raw of [true, false]) {
    const prompt = "It's\\n$(echo $HOME)\nDROWSE_JSON\n`echo hello`\u202e";
    const sample = { ...serve, spec: { ...spec, raw, prompt } };
    for (const condition of serve.conditions) {
      const openai = studyRequest(sample, "openai", condition);
      const ollama = studyRequest(sample, "ollama", condition);
      assert.equal(openai.path, raw ? "/v1/completions" : "/v1/chat/completions");
      assert.equal(ollama.path, raw ? "/api/generate" : "/api/chat");
      const text = (condition === "prompted" ? "Use humor\n\n" : "") + prompt;
      for (const r of [openai, ollama]) {
        assert.equal(r.body.stream, false);
        assert.equal(raw ? r.body.prompt : r.body.messages[0].content, text);
        const { json, curl } = requestText(r);
        assert.match(curl, /<<'DROWSE_JSON'/u);
        assert.equal(curl.split("\n").filter(s => s === "DROWSE_JSON").length, 1);
        assert.deepEqual(JSON.parse(json), r.body);
        assert.ok(!curl.includes("\u202e"));
      }
      assert.equal(openai.body.steering, condition === "steered" ? spec.steering : "");
      assert.equal(ollama.body.options.steer, openai.body.steering);
      assert.equal(ollama.body.options.num_predict, spec.max_tokens);
      assert.equal(openai.body.thinking, false);
      assert.equal(ollama.body.think, false);
    }
  }
  const metrics = { gain: .18, advantage: -.06, improved: 3, targets: 3, controls: 2, baseline_misses: 1, passed: true,
    worst_drop: .01, regressions: 0, scores: [{ case_index: 0, base: .5, after: .68, base_log_odds: 0, log_odds: .8 }] };
  const calibration = { model, spec: exercise, candidates: [{ steering: "0.04 formal", alpha: .04, band: "late",
    layers: [3], tune: metrics }], selected: 0, holdout: metrics, outcome: "passed", prompted_holdout: { ...metrics, gain: .24, advantage: null } };
  const heldOut = body(Portable, { report: calibration });
  assert.equal(studyRequest(calibration, "study", "base").path, "/drowse/v1/verify/calibrate");
  assert.equal(studyRequest(calibration, "openai", "steered").body.steering, "0.04 formal");
  assert.deepEqual(requestConditions({ ...calibration, outcome: "failed" }), ["base", "prompted"]);
  assert.throws(() => studyRequest({ ...calibration, outcome: "failed" }, "ollama", "steered"));
  assert.throws(() => reportDocument('<div id="viewer"></div>' + template, calibration, true));
  assert.match(heldOut, /missed or tied/);
  assert.match(heldOut, /Copy instruction/);
  assert.match(heldOut, /Passed the held-out check/);
  assert.doesNotMatch(heldOut, /Use in Workbench|Try in Replies/);
  assert.match(body(Portable, { report: { ...calibration, selected: null, holdout: null, outcome: "no_match" } }), /left unused/);

  const calls = [];
  let result = report;
  globalThis.fetch = async (path, init) => {
    calls.push({ path, init });
    return init.headers.Accept === "text/event-stream"
      ? new Response('event: progress\ndata: {"message":"Replay"}\n\nevent: done\ndata: ' + JSON.stringify(result) + '\n\n',
                     { headers: { "Content-Type": "text/event-stream" } })
      : Response.json(result);
  };
  const progress = [];
  assert.deepEqual(await runStudy("replies", (emit, signal) =>
    verify.compare(spec, msg => { progress.push(msg); emit(msg); }, signal)), report);
  assert.equal(calls[0].path, "/drowse/v1/verify/compare");
  assert.ok(calls[0].init.signal instanceof AbortSignal);
  assert.deepEqual(JSON.parse(calls[0].init.body), spec);
  assert.deepEqual(progress, ["Replay"]);
  assert.equal(studyJob.mode, null);
  result = calibration;
  assert.deepEqual(await verify.calibrate(exercise), calibration);
  assert.equal(calls[1].path, "/drowse/v1/verify/calibrate");
  let release;
  const pending = runStudy("replies", (_progress, signal) => new Promise(resolve => {
    release = () => { assert.equal(signal.aborted, true); resolve(report); };
  }));
  assert.equal(studyJob.mode, "replies");
  assert.equal(await runStudy("calibrate", () => assert.fail("concurrent job admitted")), null);
  stopStudy();
  release();
  assert.equal(await pending, null);
  assert.match(studyJob.message, /Stopped/);
  genStatus.active = true;
  assert.equal(await runStudy("replies", () => assert.fail("chat busy")), null);
  genStatus.active = false;
  globalThis.fetch = async () => new Response('event: error\ndata: {"message":"Bad selector","status":400}\n\n');
  await assert.rejects(verify.calibrate(exercise, () => {}), /Bad selector/);
  globalThis.fetch = async () => new Response("");
  await assert.rejects(verify.compare(spec, () => {}), /stream ended/);

  // Native agent actions run as cancellable jobs. They do not modify a
  // conversation, capture a witness or send a request twice.
  const { WebMcpAdapter } = await load("lib/webmcp/adapter.ts");
  const { JobRegistry } = await load("lib/webmcp/jobs.ts");
  const { createServiceTools } = await load("lib/webmcp/serviceTools.ts");
  const { createWitnessTools } = await load("lib/webmcp/witnessTools.ts");
  const { INTERFACE_FAMILIES } = await load("lib/webmcp/catalogue.ts");
  const serviceTools = createServiceTools().filter(t => INTERFACE_FAMILIES.experiments.tools.includes(t.name));
  assert.equal(serviceTools.length, 2);
  const jobs = new JobRegistry();
  const runtime = { mode: "http", witness: { openAudit: () => ({ audit_id: "only-this" }) } };
  const registered = new Set();
  const adapter = new WebMcpAdapter({
    context: signal => ({ runtime, signal, jobs, session: sessionState.info, assertWorkspaceIdle() {
      if (studyJob.mode) throw new Error("Busy with a comparison");
    } }),
    revision: () => "7:abc",
    provider: { registerTool(tool, { signal }) {
      registered.add(tool.name);
      signal.addEventListener("abort", () => registered.delete(tool.name), { once: true });
    } },
  });
  await adapter.setTools([...serviceTools, ...createWitnessTools()]);
  const invoke = (name, input) => adapter.execute("drowse_" + name, input);
  assert.equal((await invoke("compare_replies", spec)).error.code, "unavailable");
  const sent = [];
  runtime.verify = {
    async compare(body, progress, signal) {
      sent.push(body);
      progress("One of three");
      return new Promise((resolve, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
    },
    async calibrate(body) { sent.push(body); return calibration; },
  };
  await adapter.refresh();
  assert.ok(registered.has("drowse_compare_replies") && registered.has("drowse_calibrate_steering"));
  for (const bad of [{ prompt: "Test" }, { ...spec, max_tokens: 129 }, { ...spec, instruction: " " }, { ...spec, capture: true }])
    assert.equal((await invoke("compare_replies", bad)).error.code, "invalid_input");
  assert.equal((await invoke("calibrate_steering", { ...exercise, cases: rows })).error.code, "invalid_input");
  assert.equal((await invoke("compare_replies", { ...spec, expected_revision: "stale" })).error.code, "stale_state");
  const setup = { ...spec, request_id: "one", expected_revision: "7:abc" };
  const owned = await invoke("compare_replies", setup);
  assert.ok(owned.ok);
  assert.equal((await invoke("compare_replies", setup)).data.id, owned.data.id);
  assert.equal(jobs.get(owned.data.id).progress.message, "One of three");
  await jobs.cancel(owned.data.id);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(jobs.get(owned.data.id).state, "cancelled");
  const calibrated = await invoke("calibrate_steering", { ...exercise, request_id: "two" });
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(jobs.get(calibrated.data.id).result, calibration);
  assert.deepEqual(sent, [spec, exercise]);
  await invoke("witness_open_audit", { workspace_revision: 7 });
  assert.equal((await invoke("compare_replies", spec)).error.code, "unavailable");
  assert.equal((await invoke("calibrate_steering", exercise)).error.code, "unavailable");
  adapter.dispose();
  console.log("Compare: cold start, directions, held-out inputs, blind review, traces, portable reports, SSE and cancellation passed");
} finally {
  globalThis.fetch = originalFetch;
  await server.close();
}
