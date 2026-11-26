import { useCallback } from "react";
import { openRounds, roundOfSlug, roundSlug } from "../lib/rounds";
import type { Quant } from "../types/feed";
import { useFeed } from "./useFeed";
import { useQueryParam } from "./useQueryParam";

// the dashboard's round: the one ?round= names when it is open, else the first open round; pick() switches it
export function useRound() {
  const { state } = useFeed();
  const [slug, setSlug] = useQueryParam("round");
  const open = openRounds(state.data);
  const asked = roundOfSlug(slug);
  const round: Quant = asked && open.includes(asked) ? asked : open[0];
  const pick = useCallback((q: Quant) => setSlug(q === open[0] ? "" : roundSlug(q)), [open, setSlug]);
  return { round, open, pick };
}
