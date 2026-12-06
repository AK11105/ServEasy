import type { Act } from './types';

/** wrap a factual sentence in a claim marker (checked by verify.py, never shown to readers) */
export const c = (ids: string, text: string) => `<span data-claim='${ids}'>${text}</span>`;

/** a request that fails at a gate: spawns at `from`, rides `edge`, is rejected, a badge pops */
export function bounce(tok: string, from: string, edge: string, badge: string, label: string, t = 0): Act[] {
  return [
    { do: 'spawn', tok, node: from, t },
    { do: 'go', tok, edge, dur: 0.7, t: t + 0.3 },
    { do: 'reject', tok, label, t: t + 1.05 },
    { do: 'badge', id: badge, fade: 1.5, t: t + 1.05 },
  ];
}
