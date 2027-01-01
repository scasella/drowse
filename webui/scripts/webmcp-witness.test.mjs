import assert from "node:assert/strict";
import { createServer } from "vite";

const server = await createServer({ appType: "custom", logLevel: "silent", server: { middlewareMode: true, watch: null, ws: false } });
try {
  const { WebMcpAdapter } = await server.ssrLoadModule("/src/lib/webmcp/adapter.ts");
  const { createWitnessTools } = await server.ssrLoadModule("/src/lib/webmcp/witnessTools.ts");
  const { INTERFACE_FAMILIES, catalogueServices } = await server.ssrLoadModule("/src/lib/webmcp/catalogue.ts");
  const tools = createWitnessTools(() => "7:abc");
  assert.deepEqual(tools.map(t => t.name).sort(), [...INTERFACE_FAMILIES.witness.tools].sort());
  assert.equal(tools.length, 8);
  for (const tool of tools) {
    assert.equal(tool.group, "witness");
    assert.ok(catalogueServices().some(s => s.id === tool.services[0] && s.tools.includes(tool.name)));
  }
  const registered = new Set();
  const schemas = new Map();
  const provider = { registerTool(tool, { signal }) {
    registered.add(tool.name);
    schemas.set(tool.name, tool.inputSchema);
    signal.addEventListener("abort", () => registered.delete(tool.name));
  } };
  const calls = [];
  const runtime = { mode: "http" };
  const adapter = new WebMcpAdapter({ provider, context: signal => ({ runtime, signal }), revision: () => "7:abc" });
  await adapter.setTools(tools);
  assert.equal(registered.size, 0);
  const execute = (name, input) => adapter.execute("drowse_" + name, input);
  const record = body => { calls.push(body); return body; };
  runtime.witness = { seal: record, openAudit: () => ({ audit_id: "ticket" }), sign: record, replay: record, verify: record, xray: record };
  runtime.verify = { nullTest: record, envelope: record };
  runtime.mode = "browser";
  await adapter.refresh();
  assert.equal(registered.size, 0);
  assert.equal((await execute("run_xray", {})).error.code, "unavailable");
  assert.equal((await execute("witness_verify", { audit_id: "ticket" })).error.code, "unavailable");
  assert.equal(calls.length, 0);
  runtime.mode = "http";
  await adapter.refresh();
  assert.equal(registered.size, 8);
  for (const name of ["drowse_witness_open_audit", "drowse_run_null_test"]) {
    const schema = schemas.get(name);
    assert.equal("properties" in schema, false);
    for (const branch of schema.anyOf) {
      assert.equal(branch.properties.request_id.type, "string");
      assert.equal(branch.properties.expected_revision.type, "string");
    }
  }
  for (const tool of tools) {
    assert.equal((await adapter.execute(tool.name, { bad: true })).error.code, "invalid_input");
  }
  assert.equal((await execute("run_xray", { expected_revision: "older" })).error.code, "stale_state");
  assert.equal((await execute("run_null_test", { selector: "x", prompts: ["p"] })).error.code, "invalid_input");
  assert.equal((await execute("run_xray", { checks: ["unknown"] })).error.code, "invalid_input");
  assert.equal((await execute("witness_seal", { audit_id: "ticket" })).error.code, "invalid_input");
  const input = { expected_revision: "7:abc", request_id: "seal" };
  await execute("witness_seal", input);
  await execute("witness_seal", input);
  assert.deepEqual(calls, [{ expected_revision: 7 }]);
  assert.equal((await execute("run_envelope", { selector: "x", prompts: ["p"] })).data.capture, true);
  for (const ratio of [0.4, null]) {
    const thresholds = { entropy_floor_ratio: ratio };
    assert.deepEqual((await execute("run_envelope", { selector: "x", prompts: ["p"], thresholds })).data.thresholds, thresholds);
  }
  assert.equal((await execute("run_null_test", { selector: "x", template: "p" })).data.capture, true);
  assert.equal((await execute("run_xray", { seed: 3 })).data.seed, 3);
  const opened = await execute("witness_open_audit", { workspace_revision: 7 });
  assert.equal(opened.data.audit_id, "ticket");
  assert.equal(registered.size, 3);
  assert.equal((await execute("witness_seal", {})).error.code, "unavailable");
  assert.equal((await execute("witness_replay", { audit_id: "another" })).error.code, "unavailable");
  assert.equal((await execute("witness_verify", { audit_id: "ticket", expected_revision: "old" })).error.code, "stale_state");
  for (const name of ["verify", "replay"]) {
    assert.equal((await execute("witness_" + name, { audit_id: "ticket" })).ok, true);
  }
  const sign = { audit_id: "ticket", model: "review", auditor_id: "peer", findings: [], verdict: "VETOED", request_id: "once" };
  const prior = calls.length;
  await execute("witness_sign", sign);
  await execute("witness_sign", sign);
  assert.equal(calls.length, prior + 1);
  adapter.dispose();
  console.log("Witness catalogue, schema, audit isolation, revision and request receipts passed");
} finally { await server.close(); }
