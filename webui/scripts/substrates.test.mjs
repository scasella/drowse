import assert from "node:assert/strict";
import { createServer } from "vite";

const vite = await createServer({ appType: "custom", logLevel: "silent", server: { middlewareMode: true, watch: null } });
try {
  const { installRuntimeClient } = await vite.ssrLoadModule("/src/lib/runtime/registry.ts");
  const { isRuntimeServiceMethod } = await vite.ssrLoadModule("/src/lib/runtime/contracts.ts");
  for (const name of ["info", "domainReadout", "loopedGrid"]) assert.ok(isRuntimeServiceMethod("substrates", name));
  assert.ok(!isRuntimeServiceMethod("substrates", "update"));
  const runtime = { mode: "fake", sessions: {} };
  installRuntimeClient(runtime);
  const { render } = await vite.ssrLoadModule("svelte/server");
  const { default: Health } = await vite.ssrLoadModule("/src/drawers/BackendHealth.svelte");
  const view = () => render(Health, { props: { lastAudit: null } }).body;
  assert.doesNotMatch(view(), /Domain readout/);
  runtime.substrates = { info: async () => ({ n_layers: 12, passes: 2 }) };
  for (const label of ["Domain readout", "Spectral modes", "Pathway centroids", "Read vector"]) assert.ok(view().includes(label));
} finally { await vite.close(); }
