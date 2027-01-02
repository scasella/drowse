<script lang="ts">
  import { readingText } from "../lib/charts/depth";
  import { polesOf } from "../lib/concepts";
  import { bareName } from "../lib/steering/terms";
  import type { RivalReportJSON } from "../lib/types";

  const FIRST = 5;
  let { report }: { report: RivalReportJSON } = $props();
  let all = $state(false);
  const title = $derived({
    SPECIFIC: "Specific to this concept",
    ENTANGLED: "Shared, with a part of its own",
    NONSPECIFIC: "Not specific to this concept",
    NO_LIFT: "No lift",
  }[report.verdict]);
  const why = $derived({
    SPECIFIC: "No other concept reaches half its change.",
    ENTANGLED: "The part only it has still leads two to one.",
    NONSPECIFIC: "The part only it has does not stand out either.",
    NO_LIFT: "It does not raise the odds of the first answer.",
  }[report.verdict]);
  const rows = $derived(all ? report.rivals : report.rivals.slice(0, FIRST));
  const skipped = $derived(Object.entries(report.skipped));

  /** What a push along one sign of a concept steers toward. */
  function toward(selector: string, pole = 1): string {
    const node = selector.split("%")[1];
    if (node) return node;
    const poles = polesOf(bareName(selector));
    return pole > 0 ? poles.positive : poles.negative ?? `less ${poles.positive}`;
  }
  const change = (value: number | null) => value === null ? "none" : readingText(value, { signed: true });
</script>

<div role="status" class="rivals">
  <b>{title}</b>
  <span class="meta">{#if report.matching}Concepts reaching half its change at the same strength: {report.matching} of {report.rivals.length}.{" "}{/if}{why}</span>
  <table aria-label="Change in log odds of the first answer">
    <thead><tr>
      <th scope="col">Steering toward</th>
      <th scope="col" class="num" data-tip="Change in the log odds of the first answer">Change</th>
      <th scope="col" class="num" data-tip="The change left after removing what the other concepts explain, at the same strength">Own part</th>
    </tr></thead>
    <tbody>
      <tr class="target"><th scope="row" data-tip={report.selector}>{toward(report.selector)}</th><td class="num">{change(report.lift)}</td><td class="num">{change(report.isolated_lift)}</td></tr>
      {#each rows as rival (rival.selector)}
        <tr><th scope="row" data-tip={`${rival.selector}, cosine ${readingText(rival.cosine * rival.pole)}`}>{toward(rival.selector, rival.pole)}</th><td class="num">{change(rival.lift)}</td><td class="num">{change(rival.isolated_lift)}</td></tr>
      {/each}
    </tbody>
  </table>
  {#if report.rivals.length > FIRST}
    <button type="button" class="dw-text" aria-expanded={all} onclick={() => all = !all}>{all ? "Show fewer" : `Show all ${report.rivals.length}`}</button>
  {/if}
  {#if skipped.length}
    <span class="meta" data-tip={skipped.map(([name, reason]) => `${name}: ${reason}`).join("\n")}>Left out {skipped.map(([name]) => bareName(name)).join(", ")}.</span>
  {/if}
</div>

<style>
  .rivals { display: grid; justify-items: start; gap: var(--s1); min-width: 0; padding: var(--s3); border-radius: var(--r-box); background: var(--wash); font: var(--type-small); }
  table { width: 100%; margin-top: var(--s2); border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th, td { padding: var(--s1) 0; color: var(--ink2); font: var(--type-small); text-align: start; }
  tbody th { max-width: 0; width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  thead th { color: var(--ink3); font: var(--type-meta); white-space: nowrap; }
  .num { padding-left: var(--s4); text-align: end; white-space: nowrap; }
  :global(.sheet) .rivals { background: var(--wash2); }
  .target th, .target td { color: var(--ink); font-weight: 500; }
</style>
