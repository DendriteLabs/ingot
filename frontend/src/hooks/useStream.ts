import { useMemo } from "react";
import { duelRows } from "../lib/duels";
import { roundOf } from "../lib/kings";
import { stream } from "../lib/stream";
import type { Quant } from "../types/feed";
import { useFeed } from "./useFeed";

// the duels as rows and duels plus failures as one stream, shared by 02 and 03; with a round, only that round's
// duels (against its kings) and failures, so a round that has just opened starts empty
export function useStream(round?: Quant) {
  const { state } = useFeed();
  const feed = state.data;
  return useMemo(() => {
    if (!feed) return { feed, duels: [], events: [] };
    const ids = round ? new Set(feed.kings.filter((k) => roundOf(k) === round).map((k) => k.id)) : null;
    const history = ids ? feed.history.filter((d) => ids.has(d.king_id)) : feed.history;
    const fails = round ? feed.fails.filter((f) => roundOf(f) === round) : feed.fails;
    const duels = duelRows(history);
    return { feed, duels, events: stream(duels, fails) };
  }, [feed, round]);
}
