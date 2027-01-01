<script module lang="ts">
  import type { Spectrum } from "../../../lib/types";

  export function peakFrobenius(spectra: Spectrum[]): number {
    return Math.max(0, ...spectra.map(row => row.frobenius));
  }
</script>

<script lang="ts">
  import { onMount } from "svelte";
  import { Switch } from "@stdlogits/logprob";
  import Slider from "../../../lib/Slider.svelte";
  import Select from "../../../lib/Select.svelte";
  import HeatmapCell from "../../../lib/charts/HeatmapCell.svelte";
  import { runtimeClient } from "../../../lib/runtime/client";
  import { userFacingError } from "../../../lib/runtime/userFacingError";
  import { genStatus } from "../../../lib/stores/chat.svelte";
  import { adapterState, promptLines, refreshAdapters } from "../../../lib/stores/adapters.svelte";
  import type { AdapterOptions } from "../../../lib/runtime/contracts";
  import type { AdapterInfo, LeakageReport, WeightAudit } from "../../../lib/types";
  import AdapterCompare from "../../workbench/AdapterCompare.svelte";

  const service = runtimeClient.adapters;
  let path = $state("");
  let name = $state("");
  let mlxScale = $state<number>();
  let busy = $state(false);
  const disabled = $derived(busy || genStatus.active);
  let error = $state("");
  let audit = $state<WeightAudit>();
  const mounted = $derived(adapterState.mounted);
  let leakageName = $state("");
  const leakageAdapter = $derived(mounted.find(a => a.name === leakageName) ?? mounted[0]);
  let protectedPrompts = $state("The capital of France is Paris.\n1 + 2 = 3.\nWater freezes at 0 degrees Celsius.");
  let heldoutPrompts = $state("The capital of Japan is Tokyo.\n2 + 3 = 5.");
  let basisRank = $state(4);
  let measuring = $state(false);
  let leakageError = $state("");
  const leakageRequest = $derived.by(() => {
    const heldout = promptLines(heldoutPrompts);
    return {
      adapter_name: leakageAdapter?.name, protected_texts: promptLines(protectedPrompts),
      heldout_texts: heldout, texts: heldout, basis_rank: basisRank,
    };
  });
  let measurement = $state.raw<{ request: typeof leakageRequest; report: LeakageReport }>();
  const leakage = $derived(measurement?.request === leakageRequest ? measurement.report : undefined);

  async function measureLeakage() {
    if (!service || disabled || measuring) return;
    const request = leakageRequest;
    measuring = true;
    leakageError = "";
    measurement = undefined;
    try { measurement = { request, report: await service.leakage(request) }; }
    catch (err) { leakageError = userFacingError(err); }
    finally { measuring = false; }
  }

  async function run(task: () => Promise<unknown>, refresh = true) {
    if (busy) return;
    busy = true;
    error = "";
    try {
      await task();
      if (refresh) {
        audit = undefined;
        await refreshAdapters();
      }
    } catch (err) { error = userFacingError(err); }
    finally { busy = false; }
  }

  onMount(() => { void run(refreshAdapters, false); });

  function update(item: AdapterInfo, change: AdapterOptions) {
    if (service && !disabled) void run(() => service.update(item.name, change));
  }

  function toggle<T>(filter: T[] | null, value: T, all: T[]): T[] | null {
    const current = filter ?? all;
    const next = current.includes(value) ? current.filter(v => v !== value) : [...current, value];
    return next.length === all.length ? null : next;
  }
</script>

{#if service}
  <div class="lab">
    <section class="dw-sec">
      <div class="dw-sec-head">
        <span class="head">Mounted LoRAs</span>
        <span class="meta">{mounted.filter(a => a.enabled).length} enabled · {mounted.length} loaded</span>
        <button class="dw-text" {disabled} onclick={() => run(refreshAdapters, false)}>Refresh</button>
      </div>
      <form onsubmit={event => {
        event.preventDefault();
        if (disabled) return;
        void run(async () => {
          await service.load({ path: path.trim(), name: name.trim() || undefined, mlx_scale: mlxScale });
          path = ""; name = ""; mlxScale = undefined;
        });
      }}>
        <input class="path" aria-label="Server path" placeholder="PEFT folder or MLX file on the server" required bind:value={path} />
        <input aria-label="Adapter name" placeholder="Name (optional)" bind:value={name} />
        <input aria-label="MLX direct scale" type="number" step="any" placeholder="MLX scale" bind:value={mlxScale} />
        <button class="dw-button" disabled={disabled || !path.trim()}>Load LoRA</button>
      </form>
      {#if error}<p role="alert">{error}</p>{/if}
      {#if busy}<p class="meta" role="status">Updating adapters…</p>{/if}
      {#each mounted as item (item.name)}
        <article>
          <div class="dw-row">
            <fieldset {disabled}>
              <Switch checked={item.enabled} label={item.name} onchange={enabled => update(item, { enabled })} />
            </fieldset>
            <span class="meta" title={item.sha256}>{item.format.toUpperCase()} · {item.sha256.slice(0, 12)}</span>
            <button class="dw-text end" {disabled} onclick={() => run(() => service.unload(item.name))}>Unload</button>
          </div>
          <form class="scale" onchange={event => update(item, { scale: Number((event.target as HTMLInputElement).value) })}>
            <span>Scale</span>
            <Slider value={item.scale} min={Math.min(-2,item.scale)} max={Math.max(2,item.scale)} step={0.05} {disabled} ariaLabel={item.name + " scale"} />
            <output>{item.scale.toFixed(2)}</output>
          </form>
          <details>
            <summary>{item.layers?.length ?? item.available_layers.length} layers · {item.sites?.length ?? item.available_sites.length} sites{item.positions ? ` · ${item.positions.length} positions` : ""}</summary>
            <div class="dw-row">
              {#each item.available_sites as site}
                <button class="chip" aria-pressed={!item.sites || item.sites.includes(site)} {disabled}
                  onclick={() => update(item, { sites: toggle(item.sites, site, item.available_sites) })}>{site}</button>
              {/each}
            </div>
            <div class="dw-row">
              {#each item.available_layers as layer}
                <button class="chip" aria-pressed={!item.layers || item.layers.includes(layer)} {disabled}
                  onclick={() => update(item, { layers: toggle(item.layers, layer, item.available_layers) })}>L{layer}</button>
              {/each}
              <button class="dw-text" {disabled} onclick={() => update(item, { layers: null, sites: null, positions: null })}>Reset filters</button>
            </div>
          </details>
        </article>
      {/each}
    </section>
    {#if mounted.length}
      <section class="dw-sec">
        <div class="dw-sec-head">
          <span class="head">ΔW anatomy</span>
          <button class="dw-quiet" {disabled} onclick={() => run(async () => { audit = await service.audit({}); }, false)}>Audit weights</button>
        </div>
        <p class="meta">Frobenius norms use file scales and all sites. Runtime filters and scale changes apply to the scans below.</p>
        {#if audit}
          {#each audit.adapters as result}
            {@const peak = peakFrobenius(result.spectra)}
            {@const sites = [...new Set(result.spectra.map(r => r.site))]}
            <div class="dw-facts"><b>{result.name}</b><span>‖ΔW‖ {result.frobenius.toPrecision(4)}</span>
              {#each Object.entries(result.bands) as [band, value]}<span>{band} {value.toPrecision(3)}</span>{/each}
            </div>
            <div class="matrix">
              <table aria-label={result.name + " weight norms"}>
                <thead><tr><th>Layer</th>{#each sites as site}<th>{site}</th>{/each}</tr></thead>
                <tbody>
                  {#each Object.keys(result.layers) as layer}
                    <tr><th>L{layer}</th>
                      {#each sites as site}
                        {@const row = result.spectra.find(r => r.layer === Number(layer) && r.site === site)}
                        <td title={row ? `Effective rank ${row.effective_rank.toFixed(2)} · Top-1 energy ${(100*row.top1_energy).toFixed(1)}%` : "No update"}>
                          <HeatmapCell value={row?.frobenius} scale={peak} size={18} />
                          {row ? row.frobenius.toPrecision(3) : "–"}
                        </td>
                      {/each}
                    </tr>
                  {/each}
                </tbody>
              </table>
            </div>
          {/each}
          {#if audit.pairwise.length}
            <div class="matrix">
              <table aria-label="Pairwise weight cosine">
                <thead><tr><th>Cosine</th>{#each audit.adapters as a}<th>{a.name}</th>{/each}</tr></thead>
                <tbody>
                  {#each audit.adapters as a}
                    <tr><th>{a.name}</th>
                      {#each audit.adapters as b}
                        {@const pair = audit.pairwise.find(p => (p.left === a.name && p.right === b.name) || (p.left === b.name && p.right === a.name))}
                        <td><HeatmapCell value={a === b && a.frobenius ? 1 : pair?.cosine} scale={1} size={44} showValue /></td>
                      {/each}
                    </tr>
                  {/each}
                </tbody>
              </table>
            </div>
          {/if}
        {/if}
      </section>
      <section class="dw-sec" aria-label="Nullspace leakage">
        <div class="dw-sec-head">
          <span class="head">Nullspace leakage</span>
          <Select ariaLabel="Leakage adapter" value={leakageAdapter.name} disabled={measuring}
            options={mounted.map(a => ({ value: a.name, label: a.name }))} onchange={v => leakageName = v} />
        </div>
        <p class="meta">Use one prompt per line. Protected prompts define the basis. Held-out prompts measure leakage and output KL.</p>
        <div class="prompts">
          <label>Protected prompts<textarea rows="3" disabled={measuring} bind:value={protectedPrompts}></textarea></label>
          <label>Held-out prompts<textarea rows="3" disabled={measuring} bind:value={heldoutPrompts}></textarea></label>
        </div>
        <div class="dw-row">
          <label>Basis rank <input type="number" min="1" max="64" disabled={measuring} bind:value={basisRank} /></label>
          <button class="dw-quiet" onclick={measureLeakage}
            disabled={disabled || measuring || !leakageRequest.protected_texts.length || !leakageRequest.texts.length
              || !Number.isInteger(basisRank) || basisRank < 1 || basisRank > 64}>Measure leakage</button>
          {#if measuring}<span class="meta" role="status">Measuring…</span>{/if}
        </div>
        {#if leakageError}<span role="alert">{leakageError}</span>{/if}
        {#if leakage}
          <div class="dw-facts">
            <span>Output KL <b>{leakage.output_kl.toPrecision(4)}</b></span>
            <span>Cascade amplification <b>{leakage.cascade_amplification.toPrecision(4)}</b></span>
            {#each Object.entries(leakage.layer_kl) as [layer, kl]}<span>L{layer} {kl.toPrecision(4)}</span>{/each}
          </div>
          <div class="matrix">
            <table aria-label="Nullspace leakage metrics">
              <thead><tr><th>Layer</th><th>Site</th><th>ε_basis</th><th>ε_sample</th><th>ε_functional</th></tr></thead>
              <tbody>
                {#each leakage.sites as row}
                  <tr><th>L{row.layer}</th><td>{row.site}</td><td>{row.eps_basis.toPrecision(4)}</td>
                    <td>{row.eps_sample.toPrecision(4)}</td><td>{row.eps_functional.toPrecision(4)}</td></tr>
                {/each}
              </tbody>
            </table>
          </div>
        {/if}
      </section>
      <div class="dw-sec-head"><span class="head">Token collision</span></div>
      <AdapterCompare embedded />
    {/if}
  </div>
{/if}

<style>
  .lab, article { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--s4); min-width: 0; max-width: 940px; font: var(--type-small); }
  article { padding: var(--s4); background: var(--wash); border-radius: var(--r-box); gap: var(--s2); }
  fieldset { border: 0; margin: 0; padding: 0; min-width: 0; }
  fieldset:disabled :global(.switch) { opacity: 0.6; cursor: default; }
  form { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s2); }
  input, textarea { flex: 1 1 105px; min-width: 0; padding: var(--s3); background: var(--field); border-radius: var(--r-row); border: 0; font: var(--type-small); color: var(--ink); }
  .prompts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(280px, 100%), 1fr)); gap: var(--s3); }
  .prompts label { display: grid; gap: var(--s1); min-width: 0; }
  textarea { resize: vertical; }
  .path { flex: 3 1 280px; }
  .scale { display: grid; grid-template-columns: auto minmax(0, 300px) 4em; }
  .end { margin-left: auto; }
  summary, .chip { cursor: pointer; color: var(--ink2); }
  details .dw-row { margin-top: var(--s2); }
  .chip { padding: var(--s1) var(--s2); border-radius: var(--r-row); font: var(--type-meta); border: 0; background: var(--paper); }
  .chip[aria-pressed="true"] { background: var(--ink); color: var(--paper); }
  .matrix { overflow: auto; max-height: 360px; }
  th, td { padding: var(--s1) var(--s2); text-align: left; font-variant-numeric: tabular-nums; white-space: nowrap; }
  thead th { position: sticky; top: 0; background: var(--paper); }
  td :global(.cell) { vertical-align: middle; margin-right: var(--s1); }
</style>
