import type { AdapterInfo, CollisionToken, TokenScore } from "../types";
import { HIGHLIGHT_SAT } from "../tokens";
import { getRuntimeClient } from "../runtime/registry";
import { invalidateTokenReadoutCache } from "../runtime/tokenReadoutCache";

export const adapterState = $state({
  mounted: [] as AdapterInfo[],
  scores: new WeakMap<TokenScore, number>(),
  revision: 0,
});

export async function refreshAdapters(): Promise<void> {
  const service = getRuntimeClient().adapters;
  if (!service) return;
  const { adapters } = await service.list();
  if (JSON.stringify(adapters) === JSON.stringify(adapterState.mounted)) return;
  adapterState.mounted = adapters;
  adapterState.scores = new WeakMap();
  adapterState.revision++;
  invalidateTokenReadoutCache();
}

/** A scan is a standalone raw sequence. Never paint approximate token alignments. */
export function colorCollisions(tokens: TokenScore[], rows: CollisionToken[]): boolean {
  const scores = new WeakMap<TokenScore, number>();
  const aligned = tokens.length > 0 && tokens.length === rows.length
    && tokens.every((token, i) => token.tokenId === rows[i].token_id && rows[i].position === i);
  if (aligned) {
    const peak = rows.reduce((best, row) => Math.max(best, row.kl), 0);
    tokens.forEach((token, i) => scores.set(token, peak ? HIGHLIGHT_SAT * rows[i].kl / peak : 0));
  }
  adapterState.scores = scores;
  return aligned;
}
