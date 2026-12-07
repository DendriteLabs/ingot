import { useCallback, useEffect, useSyncExternalStore } from "react";
import { onPickedRound, openRounds, pickedRound, rememberRound, roundOfSlug, roundSlug } from "../lib/rounds";
import type { Quant } from "../types/feed";
import { useFeed } from "./useFeed";
import { useQueryParam } from "./useQueryParam";

// the competition every page shows: the one ?round= names when it is open, else the one last picked, else the first
// open one. One selection for the start page, the dashboard and the header's menu; pick() switches it everywhere
export function useRound() {
  const { state } = useFeed();
  const [slug, setSlug] = useQueryParam("round");
  const kept = useSyncExternalStore(onPickedRound, pickedRound);
  const open = openRounds(state.data);
  const asked = roundOfSlug(slug);
  const named = asked && open.includes(asked) ? asked : null;
  const round: Quant = named ?? open.find((q) => q === kept) ?? open[0];
  // a round named in the address is the pick from then on, so the next page shows it too
  useEffect(() => {
    if (named) rememberRound(named);
  }, [named]);
  const pick = useCallback(
    (q: Quant) => {
      rememberRound(q);
      setSlug(q === open[0] ? "" : roundSlug(q));
    },
    [open, setSlug],
  );
  return { round, open, pick };
}
