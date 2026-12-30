<script lang="ts">
  import { onMount } from "svelte";
  import { Switch } from "@stdlogits/logprob";
  import Select from "../../lib/Select.svelte";
  import { runtimeClient } from "../../lib/runtime/client";
  import { userFacingError } from "../../lib/runtime/userFacingError";
  import { goto } from "../../lib/stores/rooms.svelte";
  import { adapterState, colorCollisions, refreshAdapters } from "../../lib/stores/adapters.svelte";
  import { chatLog } from "../../lib/stores/chat.svelte";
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
  let error = $state("");
  let comparison = $state<AdapterComparison>();
  let scan = $state<CollisionReport>();
  let selected = $state<number[]>([]);
  let alignment = $state("");
  const options = $derived(adapterState.mounted.map(a => ({ label: a.name, value: a.name })));
  const reference = $derived(options.some(o => o.value === left) ? left : "");
  const candidates = $derived(options.filter(o => o.value !== reference));
  const adapter = $derived(candidates.find(o => o.value === right)?.value ?? candidates[0]?.value ?? "");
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

  function evaluate(action: "compare" | "scan" | "mask_positions" | "shift_centroid") {
    if (!service) return;
    const current = key;
    const pair = { adapter_old: reference || undefined, adapter_new: adapter };
    void run(async () => {
      if (resultKey !== current) { comparison = undefined; scan = undefined; }
      resultKey = current;
      if (action === "compare") {
        comparison = await service.compare({ ...pair, prompt, seed: 0 });
        return;
      }
      const result = await service.collide({
        ...pair, texts: [prompt], stack, ...(action === "scan" ? {} : { mode: action, collision_positions: selected }),
      });
      if (current !== key) return;
      scan = result;
      if (action === "scan") selected = result.top.slice(0, 1).map(t => t.position);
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
        <button class="dw-text" disabled={busy} onclick={() => run(refreshAdapters)}>Refresh</button>
      {/if}
    </div>
    {#if adapter}
      <textarea bind:value={prompt} aria-label="Raw probe text" placeholder="Enter a raw prompt or a passage to inspect" rows="3"></textarea>
      <div class="dw-row">
        <button class="dw-button" disabled={!prompt || busy} onclick={() => evaluate("scan")}>Scan collisions</button>
        <button class="dw-quiet" disabled={!prompt || busy} onclick={() => evaluate("compare")}>Compare completions</button>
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
        <button class="dw-quiet" disabled={busy || !selected.length} onclick={() => evaluate("mask_positions")}>Preview mask</button>
        <button class="dw-quiet" disabled={busy || !selected.length} onclick={() => evaluate("shift_centroid")}>Remove mean shift</button>
      </div>
      {#if scan.after_kl !== undefined}
        <p>KL after repair {scan.after_kl.toPrecision(4)} · {scan.rescued} rescued · {scan.regressed} regressed · retention change {pct(scan.retention_delta ?? 0)}</p>
      {/if}
    {/if}
  </section>
{/if}

<style>
  section { padding-block: var(--s2); font: var(--type-small); }
  textarea, .replies > div { padding: var(--s3); border: 0; border-radius: var(--r-box); background: var(--wash); color: var(--ink); min-width: 0; font: var(--type-body); resize: vertical; }
  .replies { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(200px, 100%), 1fr)); gap: var(--s2); }
  .replies p, .tokens { overflow-wrap: anywhere; white-space: pre-wrap; }
  .tokens { line-height: 2; }
  .tokens button { font: var(--type-body); white-space: pre-wrap; color: var(--ink); cursor: pointer; padding: 1px; min-width: 4px; border: 0; }
  .tokens .flip { text-decoration: underline; }
  .tokens [aria-pressed="true"] { outline: 1px solid var(--ink); }
</style>
