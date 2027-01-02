<script lang="ts">
  import { runtimeClient } from "../lib/runtime/client";
  import { describeError } from "../lib/runtime/errors";
  import { genStatus } from "../lib/stores/chat.svelte";
  import Select from "../lib/Select.svelte";
  import NullResult from "./NullResult.svelte";
  import RivalResults from "./RivalResults.svelte";
  import type { GeometryProbeInfo, NullArenaJSON, RivalReportJSON } from "../lib/types";

  let { probe, selector }: { probe: GeometryProbeInfo; selector: string } = $props();
  let node = $state("");
  let alpha = $state(0.25);
  let prompt = $state("");
  let positive = $state("");
  let negative = $state("");
  let busy = $state<"test" | "rivals" | null>(null);
  let result = $state<NullArenaJSON | null>(null);
  let rivals = $state<RivalReportJSON | null>(null);
  let error = $state("");
  const chooseNode = $derived(probe.node_count > 1 && !selector.includes("%"));
  const target = $derived(chooseNode ? `${selector}%${node || probe.node_labels[0]}` : selector);
  const ready = $derived(prompt.trim() && positive.trim() && negative.trim() && positive !== negative && alpha >= 0.01 && alpha <= 2);
  const body = $derived({ selector: target, prompts: [prompt], positive, negative, alpha });
  const inputs = $derived(JSON.stringify(body));
  let tested = $state("");

  async function run(kind: "test" | "rivals", nulls = 99) {
    const verify = runtimeClient.verify;
    if (!verify || busy || genStatus.active || !ready) return;
    if (tested !== inputs) result = rivals = null;
    tested = inputs;
    busy = kind;
    error = "";
    try {
      if (kind === "test") result = await verify.nullTest({ ...body, n_nulls: nulls });
      else rivals = await verify.rivals!(body);
    } catch (e) {
      error = describeError(e);
    } finally {
      busy = null;
    }
  }
</script>

<section class="dw-sec" aria-label="Behavioral test">
  <div class="dw-sec-head"><span class="head" data-tip={target}>Behavioral test</span></div>
  {#if chooseNode}
    <Select ariaLabel="Target node" value={node || probe.node_labels[0]} disabled={!!busy}
      options={probe.node_labels.map(value => ({ value, label: value }))} onchange={v => node = v} />
  {/if}
  <p class="meta">Compare the change in preference for the first answer over the second.
    {#if !probe.is_affine} Tests the straight direction from the neutral point to this node.{/if}</p>
  <label class="scale">Steering scale (α)
    <input class="input" type="number" min="0.01" max="2" step="0.01" bind:value={alpha} disabled={!!busy} />
  </label>
  <p class="meta">Results depend on scale. Check the stability envelope first, especially on quantized models.</p>
  <input class="input" aria-label="Test prompt" placeholder="Prompt" bind:value={prompt} disabled={!!busy} />
  <div class="answers">
    <input class="input" aria-label="Preferred answer" placeholder="First answer" bind:value={positive} disabled={!!busy} />
    <input class="input" aria-label="Contrast answer" placeholder="Second answer" bind:value={negative} disabled={!!busy} />
  </div>
  <div class="dw-row">
    <button type="button" class="dw-quiet" disabled={!ready || !!busy || genStatus.active} onclick={() => run("test")}>{busy === "test" ? "Testing…" : "Test vs. 99 randoms"}</button>
    {#if runtimeClient.verify?.rivals}
      <button type="button" class="dw-quiet" disabled={!ready || !!busy || genStatus.active} onclick={() => run("rivals")}
        data-tip="Steers with each of your other fitted concepts at the same strength">{busy === "rivals" ? "Comparing…" : "Test vs. other concepts"}</button>
    {/if}
  </div>
  {#if tested === inputs}
    {#if result}<NullResult {result} busy={!!busy || genStatus.active} onretest={n => run("test", n)} />{/if}
    {#if rivals}<RivalResults report={rivals} />{/if}
    {#if error}<p class="meta" role="alert">{error}</p>{/if}
  {/if}
</section>

<style>
  .scale { display: grid; grid-template-columns: 1fr 6em; align-items: center; gap: var(--s2); }
  .answers { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--s2); }
  input { width: 100%; min-width: 0; }
</style>
