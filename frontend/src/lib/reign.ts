// The kings paid now, as slots: per open competition its newest kings, as many as it pays, when the feed sends
// competitions, else the newest kings overall. A king is paid from its coronation for the feed's reign_days, while
// it is among its competition's newest paid kings and its uid is still its hotkey's; the feed's reign.kings are the
// ones paid now.

import model from "../content/model.json";
import type { FeedState, King, Quant, ReignRow } from "../types/feed";
import { roundOf } from "./kings";
import { openRounds, slotsPerRound } from "./rounds";

export interface EarningSlot {
  key: string;
  round: Quant | null;
  king: ReignRow | null;
  // why nobody is paid in the slot: the competition's i-th newest crowned king, whose pay has ended (a king is paid
  // for reign_days from its coronation) or whose uid changed hands; null while the genesis holds the place
  unpaid: King | null;
  // the paid king is from before its competition was set back to genesis: still paid, no longer in the line
  earlier?: boolean;
  // the paid king is the last of the closed competition this one replaced: it keeps the slot until this one's first
  standIn?: Quant;
}

const REPLACES = Object.fromEntries(
  Object.entries(model.rounds as Record<string, { replaces?: string }>).flatMap(([q, r]) =>
    r.replaces ? [[q, r.replaces]] : [],
  ),
) as Record<string, Quant>;

export function earningSlots(feed: FeedState): { slots: EarningSlot[]; perRound: number | null } {
  const { reign } = feed;
  if (!feed.competitions?.length) {
    const slots = Array.from({ length: reign.slots }, (_, i) => ({
      key: `slot-${i}`,
      round: null,
      king: reign.kings[i] ?? null,
      unpaid: null,
    }));
    return { slots, perRound: null };
  }
  const open = openRounds(feed);
  const slots = open.flatMap((q) => {
    const own = reign.kings.filter((k) => k.quant != null && roundOf({ family: k.family, quant: k.quant }) === q);
    // a slot is the place of the competition's i-th newest crowned king, paid or not
    const newest = feed.kings.filter((k) => k.submission_id && roundOf(k) === q).reverse();
    // before its first king, a competition that replaced a closed one leaves its slots to that one's paid kings
    const before = REPLACES[q];
    const standIns =
      before && !newest.length
        ? reign.kings.filter((k) => k.quant != null && roundOf({ family: k.family, quant: k.quant }) === before)
        : [];
    return Array.from({ length: slotsPerRound(feed, q) }, (_, i) => {
      if (standIns[i]) return { key: `${q}-${i}`, round: q, king: standIns[i], unpaid: null, standIn: before };
      const paid = newest[i] ? own.find((k) => k.name === newest[i].name) : own[i];
      return {
        key: `${q}-${i}`,
        round: q,
        king: paid ?? null,
        unpaid: paid ? null : (newest[i] ?? null),
        earlier: !newest[i] && !!paid,
      };
    });
  });
  return { slots, perRound: open.length ? slotsPerRound(feed, open[0]) : null };
}
