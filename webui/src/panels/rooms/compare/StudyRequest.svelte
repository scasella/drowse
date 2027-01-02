<script lang="ts">
  import { untrack } from "svelte";
  import { Segmented } from "@stdlogits/logprob";
  import { CONDITION } from "../../../lib/compare/study";
  import { requestConditions, requestText, studyRequest, type Condition, type Protocol } from "../../../lib/compare/requests";
  import type { CalibrationReport, ComparisonReport } from "../../../lib/types";

  let { report, live }: { report: ComparisonReport | CalibrationReport; live: boolean } = $props();
  const choices = $derived(requestConditions(report));
  const protocols = [
    { value: "openai", label: "OpenAI" }, { value: "ollama", label: "Ollama" },
    { value: "study", label: "Full study" },
  ] as const;
  let protocol = $state<Protocol>(untrack(() => "replies" in report || report.outcome === "passed" ? "openai" : "study"));
  let condition = $state<Condition>(untrack(() => choices[1] ?? "base"));
  const request = $derived(studyRequest(report, protocol, condition));
  const code = $derived(requestText(request, live && typeof window !== "undefined" ? window.location.origin : ""));
  let open = $state(false);
  let message = $state("");
  let snippet = $state<HTMLElement>();

  async function copy(kind: "json" | "curl"): Promise<void> {
    const text = code[kind];
    try {
      await navigator.clipboard.writeText(text);
      if (text === code[kind]) message = kind === "json" ? "JSON copied" : "Command copied";
    } catch {
      if (text !== code[kind] || !snippet?.firstChild) return;
      // Local files and plain HTTP can lack clipboard permission.
      const start = code.curl.indexOf(code.json);
      const range = document.createRange();
      range.selectNodeContents(snippet);
      if (kind === "json") {
        range.setStart(snippet.firstChild, start);
        range.setEnd(snippet.firstChild, start + code.json.length);
      }
      const selection = window.getSelection();
      selection?.removeAllRanges();
      selection?.addRange(range);
      message = "Use Copy on the selected text.";
    }
  }
</script>

<details bind:open>
  <summary>Use with the API <span class="meta">OpenAI · Ollama · Full study</span></summary>
  {#if open}
    <div class="dw-sec">
      <div class="dw-row choices">
        <Segmented label="Request format" value={protocol} options={[...protocols]}
          onchange={p => { protocol = p; message = ""; }} />
        {#if protocol !== "study" && choices.length > 1}
          <Segmented label="Request condition" value={condition} options={choices.map(value => ({ value, label: CONDITION[value] }))}
            onchange={c => { condition = c; message = ""; }} />
        {/if}
      </div>
      {#if protocol === "study"}
        <p>Repeat the entire experiment on a Drowse server with the same model, fitted directions and probes.</p>
      {:else}
        <p>{#if "cases" in report.spec}This example generates a reply to the first tuning target. {/if}Send one prompt to Drowse’s {protocol === "openai" ? "OpenAI" : "Ollama"} endpoint. Active adapters, server defaults and system prompts can affect replies. Choose Full study for the isolated test.</p>
      {/if}
      <p class="meta">Check the local address and model name. Add a bearer header if your server requires one. The example never reads your API key.</p>
      <pre dir="ltr"><code bind:this={snippet}>{code.curl}</code></pre>
      <div class="dw-row">
        <button type="button" class="dw-quiet" onclick={() => copy("curl")}>Copy cURL</button>
        <button type="button" class="dw-text" onclick={() => copy("json")}>Copy JSON body</button>
        <span role="status" class="meta">{message}</span>
      </div>
    </div>
  {/if}
</details>

<style>
  details { min-width: 0; }
  summary { cursor: pointer; font: var(--type-control); color: var(--ink); }
  summary .meta { margin-inline-start: var(--s2); }
  .dw-sec { margin-top: var(--s4); min-width: 0; }
  .choices { gap: var(--s3); }
  .choices :global(.seg) { min-width: 0; max-width: 100%; overflow-x: auto; }
  p:not(.meta) { font: var(--type-small); color: var(--ink2); max-width: 80ch; }
  pre { margin: 0; min-width: 0; white-space: pre-wrap; overflow-wrap: anywhere; overflow-y: auto;
        max-height: min(380px, 55dvh); padding: var(--s4); background: var(--wash); border-radius: var(--r-box); }
  code { font: 13px/1.6 ui-monospace, monospace; color: var(--ink); }
  @media print { details { display: none; } }
</style>
