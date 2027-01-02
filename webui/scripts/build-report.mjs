// Compile the same result panels as the dashboard into one offline document.
// No session, network requests, credentials, runtime imports or remote assets.
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { build } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";

const root = resolve(import.meta.dirname, "..");
const result = await build({
  root, configFile: false, publicDir: false, plugins: [svelte()],
  build: {
    write: false,
    sourcemap: false,
    lib: { entry: resolve(root, "src/report/main.ts"), name: "Report", formats: ["iife"] },
  },
});
const output = [result].flat().flatMap(r => r.output);
const assets = output.filter(o => o.type === "asset");
const chunks = output.filter(o => o.type === "chunk");
if (assets.length !== 1 || !assets[0].fileName.endsWith(".css") || chunks.length !== 1 ||
    chunks[0].imports.length || chunks[0].dynamicImports.length) {
  throw new Error("The report must have exactly one script and one style sheet.");
}
const css = assets[0].source;
const js = chunks[0].code;
if (Object.keys(chunks[0].modules).some(path => /\/src\/lib\/(stores|runtime|webmcp)\//u.test(path)) ||
    /<\/script|fetch\(|WebSocket|XMLHttpRequest/iu.test(js) ||
    /<\/style|url\((?!["']?data:)/iu.test(css)) {
  throw new Error("Offline report contains a runtime dependency or unexpected tag.");
}
const licenses = await Promise.all([
  "../LICENSE", "node_modules/svelte/LICENSE.md", "node_modules/@stdlogits/logprob/src/fonts/LICENSE-Wix-Madefor.txt",
].map(file => readFile(resolve(root, file), "utf8")));
const digest = createHash("sha256").update(js).digest("base64");
const template = `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-${digest}'; style-src 'unsafe-inline'; font-src data:; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drowse experiment</title>
<style>${css}</style></head>
<body><div id="viewer">Open a saved Drowse report with JavaScript enabled to inspect the results.</div>
<script type="application/json" id="report-data">__DROWSE_STUDY_DATA__</script>
<script>${js}</script>
<template id="licenses"><pre>Drowse and Logprob (AGPL-3.0), Svelte (MIT), Wix Madefor (OFL).
${licenses.join("\n").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replace(/[ \t]+$/gmu, "")}
</pre></template>
</body></html>
`;
await writeFile(resolve(root, "../drowse/web/dist/assets/drowse-report.html"), template);
console.log(`Offline report viewer (${Math.ceil(template.length / 1024)} KiB)`);
