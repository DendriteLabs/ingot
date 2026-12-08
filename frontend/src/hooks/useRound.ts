import { useCallback, useEffect, useSyncExternalStore } from "react";
import model from "../content/model.json";
import { onPickedRound, openRounds, pickedRound, rememberRound, roundOfSlug, roundSlug } from "../lib/rounds";
import type { Quant } from "../types/feed";
import { useFeed } from "./useFeed";
import { useQueryParam } from "./useQueryParam";

// the competition every page shows: the one ?round= names when it is open, else the one last picked, else the default
// (model.json's round; the first open one if it is closed). One selection for the start page, the dashboard and the
// header's menu; pick() switches it everywhere, and the default's address names no round
export function useRound() {
  const { state } = useFeed();
  const [slug, setSlug] = useQueryParam("round");
  const kept = useSyncExternalStore(onPickedRound, pickedRound);
  const open = openRounds(state.data);
  const asked = roundOfSlug(slug);
  const named = asked && open.includes(asked) ? asked : null;
  const fallback = open.find((q) => q === model.round) ?? open[0];
  const round: Quant = named ?? open.find((q) => q === kept) ?? fallback;
  // a round named in the address is the pick from then on, so the next page shows it too
  useEffect(() => {
    if (named) rememberRound(named);
  }, [named]);
  const pick = useCallback(
    (q: Quant) => {
      rememberRound(q);
      setSlug(q === fallback ? "" : roundSlug(q));
    },
    [fallback, setSlug],
  );
  return { round, open, pick };
}
