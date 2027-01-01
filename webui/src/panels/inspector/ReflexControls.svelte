<script lang="ts">
  import { Switch } from "@stdlogits/logprob";
  import NumberInput from "../../lib/NumberInput.svelte";
  import Select from "../../lib/Select.svelte";
  import { reflexConfig, reflexEventState } from "../../lib/stores/reflex.svelte";
  import { attachedGeometryProbes } from "../../lib/stores/ws.svelte";

  const anti = $derived(reflexConfig.antiCollapse);
  const verify = $derived(reflexConfig.verifyPause);
  const last = $derived(reflexEventState.last);
  const geometryProbes = $derived(attachedGeometryProbes());

  $effect(() => {
    if (!geometryProbes.includes(verify.probe)) verify.probe = geometryProbes[0] ?? "";
    if (!geometryProbes.length) verify.enabled = false;
  });
</script>

<section class="dw-sec" id="instrument-reflexes" aria-labelledby="instrument-reflexes-head">
  <div class="dw-sec-head"><span class="head" id="instrument-reflexes-head">Reflexes</span></div>
  <div class="dw-row">
    <Switch label="Anti-collapse" checked={anti.enabled} onchange={on => anti.enabled = on} />
  </div>
  {#if anti.enabled}
    <div class="fields">
      <div class="wide">Action
        <Select ariaLabel="Action" bind:value={anti.action} options={[
          { value: "stop", label: "Stop on collapse" },
          { value: "pulse", label: "Temperature pulse" },
        ]} />
      </div>
      <div>Repetition
        <NumberInput ariaLabel="Repetition" min={0} max={1} step={0.05} bind:value={anti.repetition_threshold} />
      </div>
      <div>Window
        <NumberInput ariaLabel="Window" min={4} bind:value={anti.window} />
      </div>
      <div>Patience
        <NumberInput ariaLabel="Patience" min={1} bind:value={anti.patience} />
      </div>
      <div>Entropy floor
        <NumberInput ariaLabel="Entropy floor" min={0} step={0.05} bind:value={anti.entropy_floor} />
      </div>
      {#if anti.action === "pulse"}
        <div>Pulse temp
          <NumberInput ariaLabel="Pulse temp" min={0.05} step={0.1} bind:value={anti.pulse_temperature} />
        </div>
      {/if}
    </div>
  {/if}

  <!-- Logprob's Switch renders a button without a disabled prop. -->
  <fieldset disabled={geometryProbes.length === 0}>
    <Switch label="Verify pause" checked={verify.enabled} onchange={on => verify.enabled = on} />
  </fieldset>
  {#if geometryProbes.length === 0}
    <span class="meta">Attach a geometry probe to enable verify pause.</span>
  {:else if verify.enabled}
    <div class="fields">
      <div class="wide">Geometry probe
        <Select ariaLabel="Geometry probe" bind:value={verify.probe}
          options={geometryProbes.map(name => ({ value: name, label: name }))} />
      </div>
      <div class="wide">Trigger
        <Select ariaLabel="Trigger" bind:value={verify.mode} options={[
          { value: "threshold", label: "Probe score < threshold" },
          { value: "divergence", label: "Divergence gap > threshold" },
        ]} />
      </div>
      {#if verify.mode === "threshold"}
        <div>Threshold
          <NumberInput ariaLabel="Threshold" step={0.05} bind:value={verify.threshold} />
        </div>
      {:else}
        <div class="wide">Divergence
          <NumberInput ariaLabel="Divergence" step={0.05} bind:value={verify.divergence_threshold} />
        </div>
        <div>μ
          <NumberInput ariaLabel="μ" step={0.05} bind:value={verify.mu} />
        </div>
        <div>σ
          <NumberInput ariaLabel="σ" min={1e-6} step={0.05} bind:value={verify.sigma} />
        </div>
      {/if}
    </div>
  {/if}
  {#if last}
    <span class="meta" role="status">
      {last.kind} · {last.action} @ #{last.position}
      {#if last.epistemic_divergence != null} · gap {last.epistemic_divergence.toFixed(3)}{/if}
      {#if last.repetition_rate != null} · repetition {last.repetition_rate.toFixed(3)}{/if}
    </span>
  {/if}
</section>

<style>
  fieldset { margin: 0; padding: 0; border: 0; min-width: 0; }
  fieldset:disabled { opacity: 0.6; }
  fieldset:disabled :global(.switch) { cursor: default; }
  .fields {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--s2) var(--s3);
    color: var(--ink2);
    font: var(--type-meta);
  }
  .fields > div { display: grid; gap: var(--s1); min-width: 0; }
  .wide { grid-column: 1 / -1; }
  @media (max-width: 720px), (pointer: coarse) {
    section :global(.switch) { height: 44px; }
  }
</style>
