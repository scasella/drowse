<script lang="ts">
  import { onMount } from "svelte";
  import { Switch } from "@stdlogits/logprob";
  import Select from "../../lib/Select.svelte";
  import { runtimeClient } from "../../lib/runtime/client";
  import { userFacingError } from "../../lib/runtime/userFacingError";
  import { goto } from "../../lib/stores/rooms.svelte";
  import { adapterState, colorCollisions, promptLines, refreshAdapters } from "../../lib/stores/adapters.svelte";
  import { chatLog, genStatus } from "../../lib/stores/chat.svelte";
  import { setHighlightTarget } from "../../lib/stores/probes.svelte";
  import { COLLISION_TARGET } from "../../lib/tokens";
  import type { AdapterComparison, CollisionReport } from "../../lib/types";

  let { embedded = false }: { embedded?: boolean } = $props();
  const service = runtimeClient.adapters;
  let prompt = $state("");
  let left = $state("");
  let right = $state("");
  let stack = $state(false);
  let busy = $state(false);
  const disabled = $derived(busy || genStatus.active);
  let error = $state("");
  let comparison = $state<AdapterComparison>();
  let scan = $state<CollisionReport>();
  let selected = $state<number[]>([]);
  let alignment = $state("");
  const options = $derived(adapterState.mounted.map(a => ({ label: a.name, value: a.name })));
  const reference = $derived(options.some(o => o.value === left) ? left : "");
  const candidates = $derived(options.filter(o => o.value !== reference));
  const adapter = $derived(candidates.find(o => o.value === right)?.value ?? candidates[0]?.value ?? "");
  const selectedAdapter = $derived(adapterState.mounted.find(a => a.name === adapter));
  const activeSites = $derived(selectedAdapter?.sites ?? selectedAdapter?.available_sites ?? []);
  let repairSites = $state<string[]>([]);
  $effect(() => {
    repairSites = activeSites.slice(0, Math.max(1, activeSites.length - 1));
  });
  let protectedPrompts = $state("The capital of France is Paris.\n1 + 2 = 3.");
  let basisRank = $state(4);
  type RepairMode = "mask_positions" | "shift_centroid" | "site_filter" | "input_nullspace";
  let lastRepairMode = $state<RepairMode>();
  const latest = $derived(chatLog.turns.at(-1));
  const peak = $derived(scan?.top[0]?.kl ?? 0);
  const key = $derived(JSON.stringify([adapterState.revision, prompt, reference, adapter, stack]));
  let resultKey = $state("");

  async function run(work: () => Promise<void>) {
    busy = true;
    error = "";
    try { await work(); }
    catch (err) { error = userFacingError(err); }
    finally { busy = false; }
  }
  onMount(() => {
    if (!embedded) void run(refreshAdapters);
  });

  function evaluate(action: "compare" | "scan" | RepairMode) {
    if (!service || disabled || !prompt) return;
    const current = key;
    const pair = { adapter_old: reference || undefined, adapter_new: adapter };
    void run(async () => {
      if (resultKey !== current) { comparison = undefined; scan = undefined; }
      resultKey = current;
      if (action === "compare") {
        const result = await service.compare({ ...pair, prompt, seed: 0 });
        if (current !== key) return;
        comparison = result;
        return;
      }
      const repair = action === "scan" ? {}
        : action === "site_filter" ? { mode: action, sites: repairSites }
        : action === "input_nullspace" ? { mode: action, protected_texts: promptLines(protectedPrompts), basis_rank: basisRank }
        : { mode: action, collision_positions: selected };
      const result = await service.collide({ ...pair, texts: [prompt], stack, ...repair });
      if (current !== key) return;
      if (!scan || action === "scan") selected = result.top.slice(0, 1).map(t => t.position);
      scan = result;
      lastRepairMode = action === "scan" ? undefined : action;
      const turn = [...chatLog.turns].reverse().find(t => t.text === prompt);
      if (colorCollisions(turn?.tokens ?? [], result.tokens)) {
        setHighlightTarget(COLLISION_TARGET);
        alignment = "Matching turn colored in Workbench.";
      } else alignment = "Showing the raw scan here. No exact turn alignment.";
    });
  }

  function toggle(position: number) {
    selected = selected.includes(position) ? selected.filter(i => i !== position) : [...selected, position];
  }
  const pct = (v: number) => (v * 100).toFixed(1) + "%";
</script>

{#if service}
  <section class="dw-sec" aria-label="Adapter comparison">
    <div class="dw-row">
      {#if options.length}
        <Select value={reference} options={[{ value: "", label: "Base" }, ...options]} ariaLabel="Reference" onchange={v => left = v} />
        <span class="meta">vs.</span>
        <Select value={adapter} options={candidates} ariaLabel="New adapter" onchange={v => right = v} placeholder="Choose a different LoRA" />
      {:else}
        <span class="meta">Load a LoRA to compare raw prompts.</span>
      {/if}
      {#if !embedded}
        <button class="dw-text" onclick={() => goto("artifacts", "adapters")}>Manage adapters</button>
        <button class="dw-text" {disabled} onclick={() => run(refreshAdapters)}>Refresh</button>
      {/if}
    </div>
    {#if adapter}
      <textarea bind:value={prompt} aria-label="Raw probe text" placeholder="Enter a raw prompt or a passage to inspect" rows="3"></textarea>
      <div class="dw-row">
        <button class="dw-button" disabled={disabled || !prompt} onclick={() => evaluate("scan")}>Scan collisions</button>
        <button class="dw-quiet" disabled={disabled || !prompt} onclick={() => evaluate("compare")}>Compare completions</button>
        {#if latest?.text}<button class="dw-text" onclick={() => prompt = latest?.text ?? ""}>Use latest turn</button>{/if}
      </div>
      {#if reference}
        <Switch label="Stack both LoRAs for the collision scan" checked={stack} onchange={v => stack = v} />
      {/if}
    {/if}
    {#if busy}<span class="meta" role="status">Running…</span>{/if}
    {#if error}<span role="alert">{error}</span>{/if}
    {#if resultKey === key && comparison}
      <div class="replies">
        {#each [[reference || "Base", comparison.left], [adapter, comparison.right]] as [label, text]}
          <div><b>{label}</b><p>{text || "No completion"}</p></div>
        {/each}
      </div>
    {/if}
    {#if resultKey === key && scan}
      <div class="dw-sec-head"><span class="head">Token collision</span><span class="meta">{scan.flips} flips · {scan.total_kl.toPrecision(4)} KL</span></div>
      <div class="dw-facts">
        <span>KL in top 1% <b>{pct(scan.concentration.top_1pct)}</b></span>
        <span>Top 5% <b>{pct(scan.concentration.top_5pct)}</b></span>
        <span>Top {scan.top.length} <b>{pct(scan.concentration.top_k)}</b></span>
      </div>
      <div class="tokens">{#each scan.tokens as t}<button
        style:background-color="color-mix(in oklch, var(--late) {peak ? 55 * t.kl / peak : 0}%, transparent)"
        class:flip={t.flip} aria-pressed={selected.includes(t.position)} aria-label={`Position ${t.position}, KL ${t.kl}`}
        title={`#${t.position} · KL ${t.kl.toPrecision(4)} · JS ${t.js.toPrecision(4)} · Δp ${t.probability_drop.toPrecision(4)} · ${t.old_top1} → ${t.new_top1}`}
        onclick={() => toggle(t.position)}>{t.token || "·"}</button>{/each}</div>
      <p class="meta">Darker tokens have higher KL. Underlines mark flips. {alignment}</p>
      <div class="dw-row">
        <span class="meta">{selected.length} selected</span>
        <button class="dw-quiet" disabled={disabled || !selected.length} onclick={() => evaluate("mask_positions")}>Preview mask</button>
        <button class="dw-quiet" disabled={disabled || !selected.length} onclick={() => evaluate("shift_centroid")}>Remove mean shift</button>
      </div>
    {/if}
    {#if selectedAdapter}
      <div class="dw-row">
        <span class="meta">Keep sites</span>
        {#each activeSites as site}
          <button class="chip" aria-pressed={repairSites.includes(site)} disabled={busy}
            onclick={() => repairSites = repairSites.includes(site) ? repairSites.filter(s => s !== site) : [...repairSites, site]}>{site}</button>
        {/each}
        <button class="dw-quiet" disabled={disabled || !prompt || !repairSites.length} onclick={() => evaluate("site_filter")}>Preview site filter</button>
      </div>
      <details>
        <summary>Input nullspace repair</summary>
        <div class="dw-row">
          <label class="protected">Protected prompts
            <textarea bind:value={protectedPrompts} disabled={busy} rows="2" placeholder="One prompt per line"></textarea>
          </label>
          <label>Rank <input type="number" min="1" max="64" disabled={busy} bind:value={basisRank} /></label>
          <button class="dw-quiet" disabled={disabled || !prompt || !protectedPrompts.trim()
            || !Number.isInteger(basisRank) || basisRank < 1 || basisRank > 64}
            onclick={() => evaluate("input_nullspace")}>Preview input nullspace</button>
        </div>
      </details>
    {/if}
    {#if resultKey === key && scan?.after_kl !== undefined && lastRepairMode}
      <p role="status">After {lastRepairMode}: KL {scan.after_kl.toPrecision(4)} · ΔKL {scan.kl_reduction?.toPrecision(4)} · {scan.rescued} rescued · {scan.regressed} regressed · retention {pct(scan.retention_delta ?? 0)}</p>
    {/if}
  </section>
{/if}

<style>
  section { padding-block: var(--s2); font: var(--type-small); }
  input, textarea, .replies > div { padding: var(--s3); border: 0; border-radius: var(--r-box); background: var(--wash); color: var(--ink); min-width: 0; font: var(--type-body); resize: vertical; }
  summary, .chip { cursor: pointer; color: var(--ink2); }
  details .dw-row { margin-top: var(--s2); }
  .protected { flex: 1 1 280px; display: grid; gap: var(--s1); min-width: 0; }
  .chip { padding: var(--s1) var(--s2); border-radius: var(--r-row); font: var(--type-meta); border: 0; background: var(--wash); }
  .chip[aria-pressed="true"] { background: var(--ink); color: var(--paper); }
  .replies { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(200px, 100%), 1fr)); gap: var(--s2); }
  .replies p, .tokens { overflow-wrap: anywhere; white-space: pre-wrap; }
  .tokens { line-height: 2; }
  .tokens button { font: var(--type-body); white-space: pre-wrap; color: var(--ink); cursor: pointer; padding: 1px; min-width: 4px; border: 0; }
  .tokens .flip { text-decoration: underline; }
  .tokens [aria-pressed="true"] { outline: 1px solid var(--ink); }
</style>
