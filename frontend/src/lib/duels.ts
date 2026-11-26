// A duel as the table shows it: the challenger's lead over the king, as a share of the king's KL.

import type { Duel } from "../types/feed";

export type Verdict = "crowned" | "lost";

export interface DuelRow extends Duel {
  lead: number | null;
  // the lead this duel needed to crown, in % of the king's KL; the margin has changed over time
  needed: number | null;
  verdict: Verdict;
}

// lower KL is closer, so the lead is king − challenger; a challenger with no finite KL has none
export const lead = (d: Duel) =>
  d.score_king && d.score_challenger != null ? (100 * (d.score_king - d.score_challenger)) / d.score_king : null;

export const needed = (d: Duel) => (d.score_king && d.margin != null ? (100 * d.margin) / d.score_king : null);

export const duelRows = (history: Duel[]): DuelRow[] =>
  history.filter((d) => d.won != null).map((d) => ({ ...d, lead: lead(d), needed: needed(d), verdict: d.won ? "crowned" : "lost" }));
