import { SvelteMap } from "svelte/reactivity";
import { HIGHLIGHT_SAT } from "../tokens";
import type { DivergenceReport, ReflexEvent, ReflexSpec, TokenScore } from "../types";

export const reflexConfig = $state({
  antiCollapse: {
    enabled: false,
    action: "stop" as "stop" | "pulse",
    window: 32,
    repetition_threshold: 0.5,
    entropy_floor: 0,
    patience: 3,
    pulse_temperature: 1.5,
  },
  verifyPause: {
    enabled: false,
    probe: "",
    mode: "threshold" as "threshold" | "divergence",
    threshold: 0,
    divergence_threshold: 0.5,
    mu: 0,
    sigma: 1,
  },
});

const finite = (value: unknown, fallback: number): number => {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
};

/** Recheck attachments at dispatch, including for a queued submission. */
export function activeReflexSpecs(attachedGeometryProbes: readonly string[]): ReflexSpec[] | undefined {
  const { antiCollapse, verifyPause } = reflexConfig;
  const specs: ReflexSpec[] = [];
  if (antiCollapse.enabled) {
    specs.push({
      kind: "anti_collapse",
      action: antiCollapse.action,
      window: Math.max(4, Math.trunc(antiCollapse.window || 32)),
      repetition_threshold: Math.min(1, Math.max(0, finite(antiCollapse.repetition_threshold, 0))),
      entropy_floor: Math.max(0, finite(antiCollapse.entropy_floor, 0)),
      patience: Math.max(1, Math.trunc(antiCollapse.patience || 1)),
      pulse_temperature: Math.max(0.05, finite(antiCollapse.pulse_temperature, 1.5)),
    });
  }
  if (verifyPause.enabled && verifyPause.probe && attachedGeometryProbes.includes(verifyPause.probe)) {
    specs.push({
      kind: "verify_pause",
      probe: verifyPause.probe,
      action: "stop",
      threshold: finite(verifyPause.threshold, 0),
      mu: finite(verifyPause.mu, 0),
      sigma: Math.max(1e-6, finite(verifyPause.sigma, 1)),
      ...(verifyPause.mode === "divergence"
        ? { divergence_threshold: finite(verifyPause.divergence_threshold, 0.5) }
        : {}),
    });
  }
  return specs.length ? specs : undefined;
}

export const reflexEventState = $state({
  byNode: new SvelteMap<string, ReflexEvent[]>(),
  last: null as ReflexEvent | null,
});

export function recordReflexEvents(nodeId: string | null, events: ReflexEvent[]): void {
  if (!events.length) return;
  // The done receipt includes the live pause, so replace it with the complete list.
  if (nodeId !== null) reflexEventState.byNode.set(nodeId, events);
  reflexEventState.last = events[events.length - 1];
}

export const divergenceState = $state({
  nodeId: null as string | null,
  probeName: null as string | null,
  report: null as DivergenceReport | null,
  mu: 0,
  sigma: 1,
  confFloor: 0.8,
  doubtCeiling: 0,
  revision: 0,
  scores: new WeakMap<TokenScore, number>(),
  rawGap: new WeakMap<TokenScore, number>(),
  flagged: new WeakSet<TokenScore>(),
});

export function divergenceGap(p: number, z: number, mu = 0, sigma = 1): number {
  return p - (0.5 + 0.5 * Math.tanh((z - mu) / sigma / 2));
}

export function applyDivergenceReport(
  tokens: TokenScore[],
  nodeId: string,
  probeName: string,
  report: DivergenceReport,
): void {
  const scores = new WeakMap<TokenScore, number>();
  const rawGap = new WeakMap<TokenScore, number>();
  const flagged = new WeakSet<TokenScore>();
  tokens.forEach((tok, i) => {
    const v = report.divergence[i];
    if (v == null) return;
    rawGap.set(tok, v);
    scores.set(tok, Math.max(0, v) * HIGHLIGHT_SAT);
  });
  for (const span of report.spans) {
    for (let i = Math.max(0, span.start); i < Math.min(span.end, tokens.length); i++) {
      flagged.add(tokens[i]);
    }
  }
  Object.assign(divergenceState, { nodeId, probeName, report, scores, rawGap, flagged });
  divergenceState.revision++;
}

export function tokenDivergenceInfo(
  tok: TokenScore,
  fallbackProbe?: string | null,
): { gap: number; flagged: boolean; p: number | null; z: number | null } | null {
  const gap = divergenceState.rawGap.get(tok);
  const probeName = divergenceState.probeName || fallbackProbe;
  const z = probeName ? tok.probes?.[probeName] ?? null : null;
  if (gap !== undefined) {
    const p = tok.logprob != null ? Math.exp(Math.min(0, tok.logprob)) : null;
    return { gap, flagged: divergenceState.flagged.has(tok), p, z };
  }
  if (tok.logprob == null || !Number.isFinite(tok.logprob) || z == null || !Number.isFinite(z)) {
    return null;
  }
  const { mu, sigma, confFloor, doubtCeiling } = divergenceState;
  const p = Math.exp(Math.min(0, tok.logprob));
  return { gap: divergenceGap(p, z, mu, sigma), flagged: p >= confFloor && z <= doubtCeiling, p, z };
}
