// The kings paid now, as slots: per open competition its newest kings, as many as it pays, when the feed sends
// competitions, else the newest kings overall.

import type { FeedState, Quant, ReignRow } from "../types/feed";
import { roundOf } from "./kings";
import { openRounds, slotsPerRound } from "./rounds";

export interface EarningSlot {
  key: string;
  round: Quant | null;
  king: ReignRow | null;
}

export function earningSlots(feed: FeedState): { slots: EarningSlot[]; perRound: number | null } {
  const { reign } = feed;
  if (!feed.competitions?.length) {
    const slots = Array.from({ length: reign.slots }, (_, i) => ({ key: `slot-${i}`, round: null, king: reign.kings[i] ?? null }));
    return { slots, perRound: null };
  }
  const open = openRounds(feed);
  const slots = open.flatMap((q) => {
    const own = reign.kings
      .filter((k) => k.quant != null && roundOf({ family: k.family, quant: k.quant }) === q)
      .sort((a, b) => Date.parse(b.crowned_at) - Date.parse(a.crowned_at));
    return Array.from({ length: slotsPerRound(feed, q) }, (_, i) => ({ key: `${q}-${i}`, round: q, king: own[i] ?? null }));
  });
  return { slots, perRound: open.length ? slotsPerRound(feed, open[0]) : null };
}
