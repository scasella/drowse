<script lang="ts">
  import { onMount } from "svelte";
  import { Switch } from "@stdlogits/logprob";
  import Slider from "../../../lib/Slider.svelte";
  import HeatmapCell from "../../../lib/charts/HeatmapCell.svelte";
  import { runtimeClient } from "../../../lib/runtime/client";
  import { userFacingError } from "../../../lib/runtime/userFacingError";
  import { adapterState, refreshAdapters } from "../../../lib/stores/adapters.svelte";
  import type { AdapterOptions } from "../../../lib/runtime/contracts";
  import type { AdapterInfo, WeightAudit } from "../../../lib/types";
  import AdapterCompare from "../../workbench/AdapterCompare.svelte";

  const service = runtimeClient.adapters;
  let path = $state("");
  let name = $state("");
  let mlxScale = $state<number>();
  let busy = $state(false);
  let error = $state("");
  let audit = $state<WeightAudit>();
  const mounted = $derived(adapterState.mounted);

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
    if (service) void run(() => service.update(item.name, change));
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
        <button class="dw-text" disabled={busy} onclick={() => run(refreshAdapters, false)}>Refresh</button>
      </div>
      <form onsubmit={event => {
        event.preventDefault();
        void run(async () => {
          await service.load({ path: path.trim(), name: name.trim() || undefined, mlx_scale: mlxScale });
          path = ""; name = ""; mlxScale = undefined;
        });
      }}>
        <input class="path" aria-label="Server path" placeholder="PEFT folder or MLX file on the server" required bind:value={path} />
        <input aria-label="Adapter name" placeholder="Name (optional)" bind:value={name} />
        <input aria-label="MLX direct scale" type="number" step="any" placeholder="MLX scale" bind:value={mlxScale} />
        <button class="dw-button" disabled={busy || !path.trim()}>Load LoRA</button>
      </form>
      {#if error}<p role="alert">{error}</p>{/if}
      {#if busy}<p class="meta" role="status">Updating adapters…</p>{/if}
      {#each mounted as item (item.name)}
        <article>
          <div class="dw-row">
            <Switch checked={item.enabled} label={item.name} onchange={enabled => update(item, { enabled })} />
            <span class="meta" title={item.sha256}>{item.format.toUpperCase()} · {item.sha256.slice(0, 12)}</span>
            <button class="dw-text end" disabled={busy} onclick={() => run(() => service.unload(item.name))}>Unload</button>
          </div>
          <form class="scale" onchange={event => update(item, { scale: Number((event.target as HTMLInputElement).value) })}>
            <span>Scale</span>
            <Slider value={item.scale} min={Math.min(-2,item.scale)} max={Math.max(2,item.scale)} step={0.05} disabled={busy} ariaLabel={item.name + " scale"} />
            <output>{item.scale.toFixed(2)}</output>
          </form>
          <details>
            <summary>{item.layers?.length ?? item.available_layers.length} layers · {item.sites?.length ?? item.available_sites.length} sites{item.positions ? ` · ${item.positions.length} positions` : ""}</summary>
            <div class="dw-row">
              {#each item.available_sites as site}
                <button class="chip" aria-pressed={!item.sites || item.sites.includes(site)} disabled={busy}
                  onclick={() => update(item, { sites: toggle(item.sites, site, item.available_sites) })}>{site}</button>
              {/each}
            </div>
            <div class="dw-row">
              {#each item.available_layers as layer}
                <button class="chip" aria-pressed={!item.layers || item.layers.includes(layer)} disabled={busy}
                  onclick={() => update(item, { layers: toggle(item.layers, layer, item.available_layers) })}>L{layer}</button>
              {/each}
              <button class="dw-text" disabled={busy} onclick={() => update(item, { layers: null, sites: null, positions: null })}>Reset filters</button>
            </div>
          </details>
        </article>
      {/each}
    </section>
    {#if mounted.length}
      <section class="dw-sec">
        <div class="dw-sec-head">
          <span class="head">ΔW anatomy</span>
          <button class="dw-quiet" disabled={busy} onclick={() => run(async () => { audit = await service.audit({}); }, false)}>Audit weights</button>
        </div>
        <p class="meta">Frobenius norms use file scales and all sites. Runtime filters and scale changes apply to the scans below.</p>
        {#if audit}
          {#each audit.adapters as result}
            {@const peak = Math.max(...result.spectra.map(r => r.frobenius))}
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
      <div class="dw-sec-head"><span class="head">Token collision</span></div>
      <AdapterCompare embedded />
    {/if}
  </div>
{/if}

<style>
  .lab, article { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--s4); min-width: 0; max-width: 940px; font: var(--type-small); }
  article { padding: var(--s4); background: var(--wash); border-radius: var(--r-box); gap: var(--s2); }
  form { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s2); }
  input { flex: 1 1 105px; min-width: 0; padding: var(--s3); background: var(--field); border-radius: var(--r-row); border: 0; font: var(--type-small); color: var(--ink); }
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
