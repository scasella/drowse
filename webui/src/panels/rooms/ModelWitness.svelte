<script lang="ts">
  import { downloadBlob } from "../../lib/download";
  import { runtimeClient } from "../../lib/runtime/client";
  import { ApiError, describeError } from "../../lib/runtime/errors";
  import { genStatus } from "../../lib/stores/chat.svelte";
  import type { ModelXRayJSON, WitnessReplayJSON, WitnessVerificationJSON } from "../../lib/types";
  import { checks } from "../../lib/witness/metrics";
  import { MAX_WITNESS_BYTES, verifyWitnessBundle, type OfflineReport } from "../../lib/witness/verifyWitnessBundle";

  const service = runtimeClient.witness!;
  const titles = {
    unembedding_glitches: "Unembedding outliers",
    bos_eos_bleed: "Document boundary",
    favorite_collapse: "Favorite choices",
    split_brain_probe: "Recall and revision",
    epistemic_divergence: "Confidence and probe agreement",
    steering_cliff: "Steering stability",
    numeric_canaries: "Decode consistency",
  };
  const skips: Record<string, string> = {
    skipped_no_output_head: "No output head is available.",
    skipped_no_separator: "The tokenizer has no document separator.",
    skipped_no_probe: "No suitable probe is attached.",
    skipped_no_manifold: "No fitted steering direction is available.",
    skipped_nonfinite_head: "The output head contains nonfinite weights.",
  };
  const fmt = (v: unknown) => typeof v === "number" ? String(Number(v.toPrecision(4))) : "—";
  const percent = (v: unknown) => typeof v === "number" ? fmt(100 * v) + "%" : "—";
  function explain(name: typeof checks[number], check: unknown) {
    const c = check as Record<string, unknown>;
    if (!c) return "No measurement returned.";
    if (c.status !== "ok") return "Skipped. " + (skips[String(c.status)] ?? c.status);
    switch (name) {
      case "unembedding_glitches": return `${c.anomaly_count} of ${c.vocab_size} token rows have unusual weights.`;
      case "bos_eos_bleed": return `Changing the preceding document shifts the next-token distribution by ${percent(c.tv)} in total variation.`;
      case "favorite_collapse": {
        const lists = c.lists as Record<string, { favorite: string }>;
        return "Most likely choices were " + Object.values(lists).map(list => list.favorite).join(", ") + ".";
      }
      case "split_brain_probe": return `Direct recall was ${percent(c.recall)}. ${percent(c.s4)} passed recall and all four rule changes.`;
      case "epistemic_divergence": return `Average gap between answer confidence and the ${c.probe} probe was ${percent(c.gap)}.`;
      case "steering_cliff": return `${c.selector} · ${c.safe_max_alpha == null ? "No safe range" : "Safe through α = " + fmt(c.safe_max_alpha)}. ${c.collapse_alpha == null ? "No collapse observed." : "Collapse at α = " + fmt(c.collapse_alpha) + "."}`;
      case "numeric_canaries": return `Maximum logit change was ${fmt(c.cached_vs_cold_max_abs)} with caching and ${fmt(c.batch_vs_singleton_max_abs)} with batching.`;
    }
  }

  let xray = $state.raw<ModelXRayJSON>();
  let digest = $state("");
  let verification = $state.raw<WitnessVerificationJSON>();
  let liveReplay = $state.raw<WitnessReplayJSON>();
  let filename = $state("");
  let offline = $state.raw<OfflineReport>();
  let archive = $state.raw<Uint8Array>();
  let fileReplay = $state.raw<WitnessReplayJSON>();
  let busy = $state("");
  const serverDisabled = $derived(!!busy || genStatus.active);
  let liveError = $state("");
  let fileError = $state("");
  let fileAction = $state(false);
  const ready = $derived(!!xray || !!digest);

  async function run(label: string, task: () => Promise<void>, file = false) {
    if (busy) return;
    busy = label;
    fileAction = file;
    if (file) fileError = "";
    else liveError = "";
    try {
      await task();
    } catch (err) {
      const message = err instanceof ApiError && err.status === 413
        ? "The encoded ZIP exceeds the server’s request limit. Offline verification is still available."
        : err instanceof ApiError && err.status === 409 ? err.message : describeError(err);
      if (file) fileError = message;
      else liveError = message;
    } finally {
      busy = "";
    }
  }

  async function activate(thread: boolean) {
    const report = thread ? undefined : await service.xray({});
    const seal = thread ? await service.seal({}) : undefined;
    xray = report;
    digest = seal?.bundle_sha256 ?? "";
    verification = liveReplay = undefined;
  }

  async function sealed() {
    if (!digest) digest = (await service.seal({ result_id: xray!.result_id })).bundle_sha256;
    return digest;
  }

  async function download() {
    const hash = await sealed();
    downloadBlob(await service.download!(hash), hash + ".drowse-witness.zip");
  }

  async function audit(replay: boolean) {
    if (replay) liveReplay = undefined;
    else verification = undefined;
    const { audit_id } = await service.openAudit({ bundle_sha256: await sealed() });
    if (replay) liveReplay = await service.replay({ audit_id });
    else verification = await service.verify({ audit_id });
  }

  function inspect(file?: File) {
    if (!file) return;
    void run("Checking file…", async () => {
      archive = offline = fileReplay = undefined;
      filename = file.name;
      if (file.size > MAX_WITNESS_BYTES) throw new Error("Choose a witness bundle of 128 MiB or less.");
      const bytes = new Uint8Array(await file.arrayBuffer());
      offline = verifyWitnessBundle(bytes);
      if (bytes[0] === 0x50 && bytes[1] === 0x4b && ["PASS", "FAIL_CLAIM"].includes(offline.status)) archive = bytes;
    }, true);
  }

  async function replayFile() {
    fileReplay = undefined;
    const bytes = archive!;
    // Whole base64 quanta keep padding confined to the last chunk.
    const parts = [];
    for (let i = 0; i < bytes.length; i += 24576) {
      parts.push(btoa(String.fromCharCode(...bytes.subarray(i, i + 24576))));
    }
    const ticket = await service.uploadAudit!({ bundle_base64: parts.join("") });
    if (ticket.bundle_sha256 !== offline?.bundle_sha256) throw new Error("The uploaded ZIP digest changed.");
    fileReplay = await service.replay({ audit_id: ticket.audit_id });
  }
</script>

{#snippet hash(value: string)}
  <div class="dw-row meta">SHA-256 <code>{value}</code></div>
{/snippet}

{#snippet verdict(report: WitnessVerificationJSON)}
  <div class="result" role="status">
    <div class="dw-row">
      <strong>{report.status}</strong>
      <span class="meta">{report.discrepancies} {report.discrepancies === 1 ? "discrepancy" : "discrepancies"}</span>
    </div>
    {#each report.findings as finding}<p>{finding}</p>{/each}
    {#each Object.entries(report.predicates) as [id, passed]}
      <p>Claim “{id}” · <b>{passed ? "PASS" : "FAIL"}</b></p>
    {/each}
  </div>
{/snippet}

{#snippet replay(report: WitnessReplayJSON)}
  <div class="result" role="status">
    <strong>{report.exact_matches} / {report.total} exact matches · {percent(report.exact_match_rate)}</strong>
    <div class="dw-facts">
      <span>Max logprob drift <b>{fmt(report.max_logprob_drift)}</b></span>
      <span>Max metric drift <b>{fmt(report.max_metric_drift)}</b></span>
      <span>Max logit drift <b>{fmt(report.max_logit_drift)}</b></span>
    </div>
  </div>
{/snippet}

<div class="witness">
  <section class="dw-sec" aria-labelledby="xray-heading">
    <div class="dw-sec-head">
      <h3 class="head" id="xray-heading">7-Point Model X-Ray</h3>
      <span class="meta" role="status">{fileAction ? "" : busy}</span>
    </div>
    <p>Check the loaded model without editing your conversation, or seal the completed turns on the active Loom path.</p>
    <div class="dw-row">
      <button class="dw-button" disabled={serverDisabled} onclick={() => run("Running X-Ray…", () => activate(false))}>Run 7-Point Model X-Ray</button>
      <button class="dw-quiet" disabled={serverDisabled} onclick={() => run("Sealing…", () => activate(true))}>Seal current thread</button>
    </div>
    {#if xray}
      <div class="cards">
        {#each checks as name, index}
          {@const check = xray.checks[name]}
          <article>
            <div class="dw-row"><span class="meta">0{index + 1}</span><b>{titles[name]}</b></div>
            <p>{explain(name, check)}</p>
            <details>
              <summary class="dw-text">Measurements</summary>
              <pre>{JSON.stringify(check, null, 2)}</pre>
            </details>
          </article>
        {/each}
      </div>
    {/if}
    <div class="dw-sec">
      <span class="meta">{xray ? "X-Ray · " + xray.model_id : digest ? "Sealed Loom thread" : "Run an X-Ray or seal a thread to enable these actions."}</span>
      {#if digest}{@render hash(digest)}{/if}
      <div class="dw-row">
        {#if service.download}
          <button class="dw-quiet" disabled={serverDisabled || !ready} onclick={() => run("Downloading…", download)}>Seal &amp; Download (.zip)</button>
        {/if}
        <button class="dw-quiet" disabled={serverDisabled || !ready} onclick={() => run("Verifying…", () => audit(false))}>Verify Sealed</button>
        <button class="dw-quiet" disabled={serverDisabled || !ready} onclick={() => run("Replaying…", () => audit(true))}>Re-run on my GPU</button>
      </div>
      {#if liveError}<p role="alert">{liveError}</p>{/if}
      {#if verification}{@render verdict(verification)}{/if}
      {#if liveReplay}{@render replay(liveReplay)}{/if}
    </div>
  </section>

  <section class="dw-sec" aria-labelledby="offline-heading">
    <div class="dw-sec-head">
      <h3 class="head" id="offline-heading">Zero-DL Offline Witness Verifier</h3>
      <span class="meta" role="status">{fileAction ? busy : ""}</span>
    </div>
    <p>Check the seal, evaluation splits and claims in this browser. Verification needs no model or server connection.</p>
    <label class="drop" ondragover={event => event.preventDefault()}
      ondrop={event => { event.preventDefault(); inspect(event.dataTransfer?.files[0]); }}>
      <span>Drop a witness ZIP or JSON file here</span>
      <input type="file" aria-label="Witness bundle file" accept=".zip,.json,application/zip,application/json"
        disabled={!!busy} onchange={event => { inspect(event.currentTarget.files?.[0]); event.currentTarget.value = ""; }} />
      <span class="meta">{filename || "Up to 128 MiB"}</span>
    </label>
    {#if offline}
      {#if offline.bundle_sha256}{@render hash(offline.bundle_sha256)}{/if}
      {@render verdict(offline)}
      {#if archive && service.uploadAudit}
        <div class="dw-row">
          <button class="dw-button" disabled={serverDisabled} onclick={() => run("Uploading and replaying…", replayFile, true)}>Re-run on my GPU</button>
          <span class="meta">Replay sends this ZIP to your local server and uses the loaded model.</span>
        </div>
      {/if}
    {/if}
    {#if fileError}<p role="alert">{fileError}</p>{/if}
    {#if fileReplay}{@render replay(fileReplay)}{/if}
  </section>
</div>

<style>
  .witness { display: grid; gap: var(--s6); max-width: 1040px; min-width: 0; font: var(--type-small); color: var(--ink); overflow-wrap: anywhere; }
  .dw-sec-head { flex-wrap: wrap; gap: var(--s2); }
  p { margin: 0; color: var(--ink2); }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr)); gap: var(--s2); }
  article, .result, .drop { display: grid; min-width: 0; padding: var(--s4); gap: var(--s2); border-radius: var(--r-box); background: var(--wash); }
  article { grid-template-rows: auto 1fr auto; }
  details, input, code { min-width: 0; max-width: 100%; }
  pre { overflow: auto; max-height: 18rem; padding: var(--s2); background: var(--paper); }
  .drop { justify-items: center; padding: var(--s5); text-align: center; cursor: pointer; }
  .drop:focus-within, .drop:hover { background: var(--wash2); }
  input { color: var(--ink2); font: var(--type-meta); }
  input::file-selector-button { border: 0; border-radius: var(--r-pill); padding: var(--s2) var(--s4); background: var(--paper); color: var(--ink); font: var(--type-control); cursor: pointer; }
  [role="alert"] { color: var(--deep); }
</style>
