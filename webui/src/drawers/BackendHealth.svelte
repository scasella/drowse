<script lang="ts">
  import { runtimeClient } from "../lib/runtime/client";
  import { userFacingError } from "../lib/runtime/userFacingError";
  import type { BackendHealth, DomainEntry, SubstrateInfo } from "../lib/types";
  import Button from "../lib/ui/Button.svelte";

  let { lastAudit }: { lastAudit: number | null } = $props();
  const substrates = runtimeClient.substrates;
  let health = $state<BackendHealth>();
  let info = $state<SubstrateInfo>();
  let failure = $state("");
  let error = $state("");
  let busy = $state(false);
  let kind = $state<"spectral" | "pathway" | "vocab">("spectral");
  let vector = $state("[3, 4]");
  let matrix = $state("[[1, 0], [0, 1]]");
  let labels = $state("Mode 1, Mode 2");
  let ids = $state("");
  let entries = $state<DomainEntry[]>([]);
  const memory = (n: number | null) => n === null ? "—" : (n / 2 ** 30).toFixed(2) + " GiB";

  $effect(() => {
    void lastAudit;
    let active = true;
    failure = "";
    runtimeClient.sessions?.health?.().then(h => { if (active) health = h; })
      .catch(e => { if (active) failure = userFacingError(e); });
    substrates?.info().then(i => { if (active) info = i; })
      .catch(e => { if (active) failure = userFacingError(e); });
    return () => { active = false; };
  });

  async function read() {
    if (!substrates || busy) return;
    busy = true;
    error = "";
    entries = [];
    const names = (text: string) => text.split(",").map(v => v.trim());
    try {
      const useHead = kind === "vocab" && info?.model_vocab;
      const result = await substrates.domainReadout({
        kind, h_transported: JSON.parse(vector),
        ...(!useHead && { matrix: JSON.parse(matrix), labels: names(labels) }),
        ...(kind === "pathway" && { ontology_ids: names(ids) }),
      });
      entries = result.entries;
    } catch (e) {
      error = e instanceof SyntaxError ? "Enter the vector and matrix as JSON arrays." : userFacingError(e);
    } finally { busy = false; }
  }
</script>

{#if failure}<p role="alert">{failure}</p>{/if}
{#if health}
  <section class="dw-sec" aria-label="Backend">
    <div class="dw-sec-head"><strong>{health.backend} · {health.device}</strong><span>{health.kv_policy} KV</span></div>
    <div>Active {memory(health.active_ram_bytes)} · Peak {memory(health.peak_ram_bytes)}</div>
    <div class="meta">
      RoPE {health.rope_canary_ok === null ? "unavailable" : health.rope_canary_ok ? "matched" : "mismatch"}
      {health.rope_guard ? " (guarded)" : ""}
      {#if health.swap_delta_mb !== null} · System swap change {health.swap_delta_mb.toFixed(1)} MB{/if}
    </div>
  </section>
{/if}
{#if substrates}
  <details>
    <summary>Domain readout
      {#if info}<span class="meta">{info.passes} × {info.n_layers} layers</span>{/if}
    </summary>
    <form oninput={() => { entries = []; error = ""; }} onsubmit={e => { e.preventDefault(); void read(); }}>
      <fieldset disabled={busy}>
        <label>Dictionary
          <select bind:value={kind}>
            <option value="spectral">Spectral modes</option>
            <option value="pathway">Pathway centroids</option>
            <option value="vocab">Vocabulary</option>
          </select>
        </label>
        {#if kind === "pathway"}<span class="meta">Use whitened coordinates for both inputs.</span>{/if}
        <label>Transported vector<textarea rows="2" bind:value={vector} required></textarea></label>
        {#if kind === "vocab" && info?.model_vocab}
          <span class="meta">Uses the loaded model’s final readout. Enter {info.hidden_dim} values.</span>
        {:else}
          <label>Matrix · one row per label<textarea rows="3" bind:value={matrix} required></textarea></label>
          <label>Labels, comma separated<input bind:value={labels} required /></label>
        {/if}
        {#if kind === "pathway"}
          <label>Ontology IDs, comma separated<input bind:value={ids} required /></label>
        {/if}
        <Button type="submit" {busy}>Read vector</Button>
      </fieldset>
    </form>
    {#if error}<p role="alert">{error}</p>{/if}
    <div aria-live="polite">
      {#each entries as e}
        <div class="result"><span>{e.label} {e.ontology_id ?? ""}</span>
          <span>{e.unit === "energy_fraction" ? (100 * e.score).toFixed(2) + "% energy" :
            e.unit === "probability" ? (100 * e.score).toPrecision(4) + "%" : e.score.toFixed(3) + " z"}</span>
        </div>
      {/each}
    </div>
  </details>
{/if}

<style>
  summary, .result { display: flex; align-items: baseline; justify-content: space-between; gap: var(--s4); }
  summary { cursor: pointer; font: var(--type-head); }
  summary::before { content: "+"; }
  details[open] summary::before { content: "−"; }
  summary span { margin-left: auto; }
  fieldset, label { display: grid; min-width: 0; gap: var(--s2); }
  fieldset { padding: var(--s3) 0; border: none; margin: 0; gap: var(--s3); }
  input, textarea, select { min-width: 0; padding: var(--s2); color: inherit; background: var(--wash); border: none; border-radius: var(--r-row); }
  .result { font-variant-numeric: tabular-nums; overflow-wrap: anywhere; padding-block: var(--s1); }
</style>
