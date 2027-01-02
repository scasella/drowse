<script lang="ts">
  import type { NullArenaJSON } from "../lib/types";

  let { result, busy, onretest }: { result: NullArenaJSON; busy: boolean; onretest: (nulls: number) => void } = $props();
  const family = $derived(result.family);
  const title = $derived(
    result.verdict === "INDISTINGUISHABLE_FROM_NULL" ? "Indistinguishable from null"
      : !family.survives ? "Not significant after correction"
        : result.verdict === "VERIFIED_CAUSAL" ? "Verified causal" : "Borderline",
  );
  // More randoms only sharpen a p-value that is already as low as this many allow.
  const retest = $derived(
    !family.survives && result.target_delta > 0 && family.nulls_needed > result.null_deltas.length
      && result.null_deltas.every(d => d < result.target_delta),
  );
  const p = (value: number) => String(Number(value.toPrecision(2)));
</script>

<div role="status" class="verdict">
  <b>{title}</b>
  <span class="meta">Δ {result.target_delta.toFixed(3)} · random mean {result.null_mean.toFixed(3)} · p {p(result.p_value)}{#if family.size > 1}{" · "}corrected p {p(family.adjusted_p)}{/if}</span>
  {#if family.size > 1}
    <span class="meta">Corrected for the {family.size} recorded tests that share this concept or this question.</span>
  {/if}
  {#if retest}
    <button type="button" class="dw-quiet" disabled={busy} onclick={() => onretest(family.nulls_needed)}>Retest vs. {family.nulls_needed} randoms</button>
  {/if}
</div>

<style>
  .verdict { display: grid; justify-items: start; gap: var(--s1); padding: var(--s3); border-radius: var(--r-box); background: var(--wash); font: var(--type-small); }
  .verdict .dw-quiet { margin-top: var(--s2); background: var(--wash2); }
  /* The phone's sheet is a wash itself. */
  :global(.sheet) .verdict { background: var(--wash2); }
  :global(.sheet) .verdict .dw-quiet { background: var(--paper); }
</style>
