import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createServer } from "vite";

const vite = await createServer({ appType: "custom", logLevel: "silent", server: { middlewareMode: true, watch: null } });
try {
  const { installRuntimeClient } = await vite.ssrLoadModule("/src/lib/runtime/registry.ts");
  const client = { mode: "browser", instruments: {} };
  installRuntimeClient(client);
  const rooms = await vite.ssrLoadModule("/src/lib/stores/rooms.svelte.ts");
  for (const mode of ["browser", "fake", "http"]) {
    client.mode = mode;
    assert.ok(!rooms.shownRooms().some(row => row.value === "memory"));
    rooms.goto("memory");
    assert.equal(rooms.route.room, "workbench");
  }
  client.memory = { status: async () => ({ prefix_tokens: 8 }) };
  assert.ok(rooms.shownRooms().some(row => row.label === "Memory"));
  rooms.goto("memory");
  assert.equal(rooms.route.room, "memory");
  const { render } = await vite.ssrLoadModule("svelte/server");
  const { default: MemoryRoom, transplantSelection, fileToBase64 } = await vite.ssrLoadModule("/src/panels/rooms/MemoryRoom.svelte");
  const cleared = transplantSelection("0, ", ", 1, 2,", 0, null, null);
  assert.deepEqual(JSON.parse(JSON.stringify(cleared)), { layers: [0], kv_heads: [1, 2] });
  assert.deepEqual(transplantSelection("", " , ", 1, 3, 0), {
    layers: undefined, kv_heads: undefined, span: [1, 3], decision_cue_token: 0,
  });
  const html = render(MemoryRoom).body;
  for (const text of ["Cold replay parity", "Run transplant", "Cue token ID", "Attach sidecar",
    "Open state or RegisterLoRA v4.1 checkpoint (.safetensors)", "Open server file", "Untrained prototype"]) assert.ok(html.includes(text));
  const source = await readFile(new URL("../src/panels/rooms/MemoryRoom.svelte", import.meta.url), "utf8");
  for (const text of ["Save state", "Import state (.safetensors)", "Detach sidecar", "bank.head_occupancies",
    "bank.checkpoint_sha256", "bank.n_chunks", "bank.slot_norms"]) assert.ok(source.includes(text));
  const bytes = Buffer.alloc(2 * 1024 * 1024 + 17);
  for (let i = 0; i < bytes.length; i++) bytes[i] = i % 256;
  assert.equal(await fileToBase64(new File([bytes], "trained.safetensors")), bytes.toString("base64"));
  const { createServiceTools } = await vite.ssrLoadModule("/src/lib/webmcp/serviceTools.ts");
  const tools = createServiceTools().filter(t => t.name.startsWith("drowse_memory_"));
  assert.equal(tools.length, 8);
  assert.deepEqual(tools.map(t => t.name), ["status", "parity", "transplant", "attach", "load_state",
    "detach", "reset", "export"].map(name => "drowse_memory_" + name));
  for (const method of ["load_state", "detach"]) {
    const tool = tools.find(t => t.name === "drowse_memory_" + method);
    const payload = method === "detach" ? {} : { safetensors_base64: "AQID" };
    client.memory[method] = async body => body ?? {};
    assert.equal(tool.annotations.consequentialHint, true);
    assert.deepEqual(await tool.execute({ ...payload }, { runtime: client }), payload);
  }
  assert.ok(tools.every(t => t.available({ runtime: {} })));
  assert.deepEqual(await tools.find(t => t.name === "drowse_memory_status").execute({}, { runtime: client }), { prefix_tokens: 8 });
} finally { await vite.close(); }
