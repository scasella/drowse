<script module lang="ts">
  export async function fileToBase64(file: File): Promise<string> {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const chunks: string[] = [];
    const size = 32 * 1024;
    for (let start = 0; start < bytes.length; start += size) {
      chunks.push(String.fromCharCode(...bytes.subarray(start, start + size)));
    }
    return btoa(chunks.join(""));
  }

  function indices(value: string) {
    const parts = value.split(/[,\s]+/).filter(Boolean);
    return parts.length ? parts.map(Number) : undefined;
  }

  export function transplantSelection(layers: string, heads: string, start: number,
    end: number | null | undefined, cue: number | null | undefined) {
    const span: [number, number] | undefined = end == null ? undefined : [start, end];
    return { layers: indices(layers), kv_heads: indices(heads), span, decision_cue_token: cue ?? undefined };
  }
</script>

<script lang="ts">
  import { onMount } from "svelte";
  import Bar from "../../lib/charts/Bar.svelte";
  import HeatmapCell from "../../lib/charts/HeatmapCell.svelte";
  import { downloadBlob } from "../../lib/download";
  import { runtimeClient } from "../../lib/runtime/client";
  import type { MemoryComponent } from "../../lib/runtime/contracts";
  import { userFacingError } from "../../lib/runtime/userFacingError";
  import { chatLog, genStatus } from "../../lib/stores/chat.svelte";
  import type { MemoryStatus, ReplayParity, TransplantResult } from "../../lib/types";

  const service = runtimeClient.memory!;
  const modes: [MemoryComponent, string][] = [
    ["pre_rope_K", "Keys · pre-RoPE"], ["V", "Values"], ["full_KV", "Keys and values"],
    ["deltanet_recurrent", "DeltaNet · recurrent"], ["deltanet_conv", "DeltaNet · convolution"],
    ["factorial", "2 × 2 · KV × recurrence"],
  ];
  const labels: Record<string, string> = {
    S_00: "Recipient", S_10: "Donor KV", S_01: "Donor recurrence", S_11: "Both",
  };
  let status = $state<MemoryStatus>();
  let parity = $state<ReplayParity>();
  let result = $state<TransplantResult>();
  let pollError = $state("");
  let actionError = $state("");
  let busy = $state("");
  let prefix = $state("The capital of France");
  let suffix = $state(" is");
  let donor = $state("The capital of France is");
  let recipient = $state("The capital of Canada is");
  let component = $state<MemoryComponent>("full_KV");
  let layers = $state("");
  let heads = $state("");
  let start = $state(0);
  let end = $state<number | null>();
  let followers = $state(0);
  let cue = $state<number | null>();
  let before = $state(true);
  let slots = $state<16 | 32>(16);
  let checkpointPath = $state("");
  let refreshing = false;
  const bank = $derived(status?.sidecar);
  const disabled = $derived(!!busy || genStatus.active);
  const turns = $derived(chatLog.turns.filter(turn => turn.text.trim()));
  const fmt = (x: number | null) => x === null ? "—" : x === 0 ? "0" : x.toPrecision(4);

  async function refresh() {
    if (refreshing || disabled) return;
    refreshing = true;
    try {
      const next = await service.status();
      pollError = "";
      if (!busy) status = next;
    } catch (err) { pollError = userFacingError(err); }
    finally { refreshing = false; }
  }

  onMount(() => {
    void refresh();
    const timer = window.setInterval(() => { if (!document.hidden) void refresh(); }, 3000);
    return () => window.clearInterval(timer);
  });

  async function run(label: string, task: () => Promise<void>) {
    if (disabled) return;
    busy = label;
    actionError = "";
    try { await task(); }
    catch (err) { actionError = userFacingError(err); }
    finally { busy = ""; }
  }

  function upload(input: HTMLInputElement, kind: "checkpoint" | "state") {
    const file = input.files?.[0];
    input.value = "";
    if (!file) return;
    void run(kind === "checkpoint" ? "Opening register file…" : "Importing state…", async () => {
      const encoded = await fileToBase64(file);
      status = kind === "checkpoint"
        ? await service.attach({ checkpoint_base64: encoded })
        : await service.load_state({ safetensors_base64: encoded });
    });
  }

  async function save() {
    const file = await service.export();
    const bytes = Uint8Array.from(atob(file.safetensors_base64), ch => ch.charCodeAt(0));
    downloadBlob(new Blob([bytes], { type: "application/octet-stream" }),
      `register-${file.sha256.slice(0, 12)}.safetensors`);
  }
</script>

<div class="dw-room memory">
  <div class="dw-room-head">
    <h2 class="dw-title">Memory</h2>
    <span class="meta" role="status">{busy || (genStatus.active ? "Generating…" : "")}</span>
    <button class="dw-text" {disabled} onclick={refresh}>Refresh</button>
  </div>
  {#if actionError}<p role="alert">{actionError}</p>{/if}
  {#if pollError}<p role="alert">{pollError}</p>{/if}
  <section class="dw-sec">
    <div class="dw-sec-head">
      <h3 class="head">State lineage &amp; parity</h3>
      {#if status}<span class="meta">RoPE · {status.rope.passed === null ? "unavailable" : status.rope.passed ? "matched" : "mismatch"}</span>{/if}
    </div>
    {#if status}
      <div class="dw-facts">
        <span><b>{status.prefix_tokens}</b> cached tokens</span><span><b>{status.hits}</b> hits</span>
        <span><b>{status.misses}</b> misses</span><span><b>{status.lineage_mismatches}</b> lineage mismatches</span>
        <span><b>{status.aborts}</b> aborts</span>
      </div>
      <div class="hash"><span>SHA-256</span><code>{status.lineage_key}</code></div>
      {#if status.prefix_lineage_key && status.prefix_lineage_key !== status.lineage_key}
        <p>Cached prefix has a different lineage. Reuse is disabled.</p>
      {/if}
    {/if}
    <form class="line" oninput={() => parity = undefined} onsubmit={event => {
      event.preventDefault();
      void run("Checking replay…", async () => { parity = await service.parity({ prompt_prefix: prefix, suffix }); });
    }}>
      <label>Prefix<input {disabled} required bind:value={prefix} /></label>
      <label>Suffix<input {disabled} required bind:value={suffix} /></label>
      <button class="dw-quiet" {disabled}>Cold replay parity</button>
    </form>
    {#if parity}
      <output>Top prediction {parity.top1_match ? "matched" : "changed"} · max |Δ logit| {fmt(parity.max_abs_logit_diff)}</output>
    {/if}
  </section>

  <section class="dw-sec">
    <h3 class="head">K vs V &amp; KV × recurrence</h3>
    <p class="meta">MLX supports attention transplants with pre_rope_K, V or full_KV. DeltaNet, factorial experiments and the register sidecar require PyTorch.</p>
    <form class="dw-sec" oninput={() => result = undefined} onsubmit={event => {
      event.preventDefault();
      void run("Running transplant…", async () => {
        result = await service.transplant({
          donor_input: donor, recipient_input: recipient, component, followers, write_mask_before: before,
          ...transplantSelection(layers, heads, start, end, cue),
        });
      });
    }}>
      <div class="pair">
        {#each ["Donor", "Recipient"] as title, i}
          <div class="dw-sec">
            <div class="dw-sec-head">
              <label for={"prompt-" + i}>{title}</label>
              {#if turns.length}
                <select {disabled} aria-label={title + " turn"} onchange={event => {
                  const text = turns[Number(event.currentTarget.value)].text;
                  if (i) recipient = text; else donor = text;
                  event.currentTarget.selectedIndex = 0;
                }}>
                  <option value="" disabled selected>Use turn…</option>
                  {#each turns as turn, j}<option value={j}>{j + 1} · {turn.role} · {turn.text.slice(0, 32)}</option>{/each}
                </select>
              {/if}
            </div>
            <textarea {disabled} id={"prompt-" + i} rows="2" required value={i ? recipient : donor}
              oninput={event => { if (i) recipient = event.currentTarget.value; else donor = event.currentTarget.value; }}></textarea>
          </div>
        {/each}
      </div>
      <div class="line">
        <label>Component<select {disabled} bind:value={component}>{#each modes as [mode, title]}<option value={mode}>{title}</option>{/each}</select></label>
        <label>Layers<input {disabled} placeholder="All · e.g. 0, 3" pattern="[0-9, ]*" bind:value={layers} /></label>
        <label>KV heads<input {disabled} placeholder="All · e.g. 0, 1" pattern="[0-9, ]*" bind:value={heads} /></label>
      </div>
      <div class="line">
        <label>Start<input {disabled} type="number" min="0" required bind:value={start} /></label>
        <label>End (exclusive)<input {disabled} type="number" min={start + 1} required={!!start || !!followers} placeholder="Auto" bind:value={end} /></label>
        <label>Followers<input {disabled} type="number" min="0" required bind:value={followers} /></label>
        <label>Cue token ID<input {disabled} type="number" min="0" placeholder="None" bind:value={cue} /></label>
      </div>
      <p class="meta">Use zero-based token positions. Auto stops before the final query. A cue adds one token to both prompts.</p>
      <div class="dw-row">
        <button class="dw-button" {disabled}>Run transplant</button>
        <label class="check"><input {disabled} type="checkbox" bind:checked={before} /> Mask before write</label>
      </div>
    </form>
    {#if result}
      <div class="dw-facts">
        <span>Query <b>#{result.query_position}</b> · ID {result.query_token_id}</span>
        <span>Span [{result.span.join(", ")})</span>
        <span>Margin · token {result.margin_tokens[0]} − {result.margin_tokens[1]}</span>
      </div>
      <div class="matrix">
        <table aria-label="Transplant results">
          <thead><tr><th>Arm</th><th>Margin</th><th>Δ margin</th><th>K MSE</th><th>Projected MSE</th><th>Recovery</th><th>Continuation</th></tr></thead>
          <tbody>
            {#each Object.entries(result.arms) as [id, arm]}
              <tr><th>{labels[id] ? id + " · " + labels[id] : id}</th>
                <td>{fmt(arm.logit_margin)}</td>
                <td><HeatmapCell value={arm.margin_delta} scale={Math.max(...Object.values(result.arms).map(a => Math.abs(a.margin_delta)), 1e-8)} /> {fmt(arm.margin_delta)}</td>
                <td>{fmt(arm.k_mse)}</td><td>{fmt(arm.projected_mse)}</td>
                <td>{arm.projected_recovery === null ? "—" : (100 * arm.projected_recovery).toFixed(1) + "%"}</td>
                <td>{arm.text || "—"}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      <p class="meta">Recovery measures the reduction in centered attention logit error at the recipient query. A dash means no measurable baseline or no keys selected.</p>
    {/if}
  </section>

  <section class="dw-sec">
    <div class="dw-sec-head"><h3 class="head">Register working memory</h3>
      {#if bank}<span class="meta">{(bank.state_bytes / 1024).toFixed(2)} KiB · {bank.state_bytes.toLocaleString()} bytes</span>{/if}
    </div>
    {#if bank}
      {#if bank.mode === "v41"}
        <div class="dw-facts">
          <b>RegisterLoRA v4.1</b>
          {#if bank.checkpoint_name}<span>{bank.checkpoint_name}</span>{/if}
          <span>tap L{bank.tap_layer}</span>
          <span>readbacks {bank.readback_layers.map(layer => "L" + layer).join(", ")}</span>
          <span>{bank.n_chunks} chunks</span>
          <code title={bank.checkpoint_sha256 ?? undefined}>{bank.checkpoint_sha256?.slice(0, 12)}</code>
        </div>
      {:else}
        <b>Untrained prototype</b>
      {/if}
      <div class="hash"><span>State SHA-256</span><code>{bank.sha256}</code></div>
      {#if bank.head_occupancies.length}
        <p class="meta">Associative occupancy per head</p>
        <div class="dw-facts">
          {#each bank.head_occupancies as value, i}
            <span>H{i} <b>{fmt(value)}</b></span>
          {/each}
        </div>
      {/if}
      {@const registerMax = Math.max(1, ...bank.register_values.map(Math.abs))}
      <div class="registers">
        {#each bank.register_values as value, i}
          <div class="register" class:writing={bank.write_gate_activity[i]}>
            <span>R{i}</span><Bar {value} max={registerMax} bipolar width={92} /><span>{value.toFixed(3)}</span>
          </div>
        {/each}
      </div>
      <p class="meta">Highlighted registers were active on the last write. Slot norms are scaled to the largest slot.</p>
      <div class="dw-row">
        {#each bank.slot_norms as value, i}
          <HeatmapCell {value} size={24} scale={Math.max(...bank.slot_norms, 1e-8)} title={`Slot ${i} · ${fmt(value)}`} />
        {/each}
      </div>
      <div class="dw-row">
        <button class="dw-quiet" {disabled} onclick={() => run("Saving…", save)}>Save state</button>
        <label class="file">Import state
          <input type="file" accept=".safetensors" aria-label="Import state (.safetensors)"
            {disabled} onchange={event => upload(event.currentTarget, "state")} />
        </label>
        <button class="dw-text" {disabled} onclick={() => run("Resetting…", async () => { status = await service.reset(); })}>Reset registers and slots</button>
        <button class="dw-text" {disabled} onclick={() => run("Detaching…", async () => { status = await service.detach(); })}>Detach sidecar</button>
      </div>
    {:else if status?.sidecar_unavailable}
      <p class="meta">{status.sidecar_unavailable}. Load a supported PyTorch model to open saved memory.</p>
    {:else}
      <p class="meta">Memory is shared across this server session. Save state before detaching to keep it.</p>
      <b>Open saved memory</b>
      <p class="meta">A saved prototype reopens on the same model with its original bank size. For trained memory, open the RegisterLoRA v4.1 checkpoint first, then choose Import state.</p>
      <div class="line">
        <label class="file">Open state or checkpoint
          <input type="file" accept=".safetensors" aria-label="Open state or RegisterLoRA v4.1 checkpoint (.safetensors)"
            disabled={disabled || !status} onchange={event => upload(event.currentTarget, "checkpoint")} />
        </label>
      </div>
      <form class="line" onsubmit={event => {
        event.preventDefault();
        void run("Opening register file…", async () => {
          status = await service.attach({ checkpoint_path: checkpointPath.trim() });
        });
      }}>
        <label>Server path to state or checkpoint
          <input name="checkpoint_path" type="text" required maxlength="4096" placeholder="/path/to/memory.safetensors"
            bind:value={checkpointPath} {disabled} />
        </label>
        <button class="dw-quiet" disabled={disabled || !status || !checkpointPath.trim()}>Open server file</button>
      </form>
      <b>Untrained prototype</b>
      <p class="meta">The prototype starts with zero readback and leaves logits unchanged.</p>
      <div class="dw-row">
        <select {disabled} aria-label="Bank size" bind:value={slots}><option value={16}>16 slots · 16.04 KiB</option><option value={32}>32 slots · 32.04 KiB</option></select>
        <button class="dw-quiet" disabled={disabled || !status} onclick={() => run("Attaching…", async () => { status = await service.attach({ n_slots: slots }); })}>Attach sidecar</button>
      </div>
    {/if}
  </section>
</div>

<style>
  .memory { margin: auto; max-width: 1040px; grid-template-columns: minmax(0, 1fr); font: var(--type-small); }
  .memory :is(p, h3) { margin: 0; }
  .dw-room-head .dw-text { margin-left: auto; }
  .dw-sec-head { flex-wrap: wrap; gap: var(--s2); }
  section + section { padding-top: var(--s5); }
  .hash, .register { display: flex; align-items: center; gap: var(--s3); padding: var(--s2) var(--s3); background: var(--wash); border-radius: var(--r-row); }
  .hash { flex-wrap: wrap; color: var(--ink3); }
  code { overflow-wrap: anywhere; color: var(--ink); }
  .pair, .registers { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr)); gap: var(--s3); }
  .registers { grid-template-columns: repeat(auto-fit, minmax(min(100%, 180px), 1fr)); gap: var(--s1); }
  .register { justify-content: space-between; font-variant-numeric: tabular-nums; }
  .writing { background: color-mix(in oklch, var(--tint) 16%, var(--wash)); }
  .line { display: flex; align-items: end; gap: var(--s3); flex-wrap: wrap; }
  label { display: grid; gap: var(--s1); min-width: 0; flex: 1 1 140px; color: var(--ink2); }
  input, textarea, select { min-width: 0; border: 0; padding: var(--s2) var(--s3); border-radius: var(--r-row); background: var(--field); color: var(--ink); font: var(--type-small); }
  textarea { resize: vertical; }
  .file { flex-basis: 240px; }
  .file input { max-width: 100%; }
  .check { display: flex; align-items: center; flex: none; }
  .matrix { overflow: auto; }
  table { width: 100%; text-align: left; font-variant-numeric: tabular-nums; white-space: nowrap; }
  td, th { padding: var(--s2); }
  th { font-weight: 500; }
  thead { color: var(--ink3); }
  tbody tr:nth-child(odd) { background: var(--wash); }
</style>
