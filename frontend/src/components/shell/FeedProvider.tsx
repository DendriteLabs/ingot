import { useMemo, type ReactNode } from "react";
import { usePoll } from "../../hooks/usePoll";
import { useQueryParam } from "../../hooks/useQueryParam";
import { withExtraRounds } from "../../fixtures/extra-rounds.dev";
import { withV8Kings } from "../../fixtures/v8-kings.dev";
import { PREVIEW_PARAM, withDatasets } from "../../lib/datasets";
import model from "../../content/model.json";
import { loadBench, loadDownloads, loadHeldout, loadLadders, loadNoise, loadState } from "../../lib/feed";
import { FeedContext } from "../../lib/feedContext";
import { withHeldout } from "../../lib/heldout";
import { withAnnounced } from "../../lib/launch";
import { withOpenRounds } from "../../lib/upcoming";
import type { Quant } from "../../types/feed";

// every open round is on the page even before the feed has a king of it, and before the validator lists it
const loadFeed = (signal: AbortSignal) =>
  loadState(signal).then((f) => withOpenRounds(withAnnounced(f, new Date().toISOString()), new Date().toISOString()));

// one poll per feed for the whole page; each keeps its last good answer in the browser
export function FeedProvider({ children }: { children: ReactNode }) {
  const polled = usePoll(loadFeed, 15_000, "state");
  // the dataset's versions ride on the feed, so every figure reads them from one place
  const [asked] = useQueryParam(PREVIEW_PARAM);
  const state = useMemo(
    () =>
      polled.data
        ? { ...polled, data: withV8Kings(withDatasets(withExtraRounds(polled.data), asked, Date.now())) }
        : polled,
    [polled, asked],
  );
  const bench = usePoll(loadBench, 120_000, "bench");
  const noise = usePoll(loadNoise, 600_000, "noise");
  const downloads = usePoll(loadDownloads, 600_000, "downloads");
  const lines = usePoll(loadLadders, 600_000, "ladders");
  const heldout = usePoll(loadHeldout, 600_000, "heldout");
  // each distance line with the kings the held-out watcher has scored since the line was drawn
  const ladders = useMemo(() => {
    const feed = state.data;
    const held = heldout.data;
    if (!lines.data || !feed || !held) return lines;
    const data = Object.fromEntries(
      Object.entries(lines.data).map(([q, l]) => [
        q,
        withHeldout(l, held, feed, q as Quant, (model.rounds as Record<string, { versus: string }>)[q]?.versus ?? ""),
      ]),
    );
    return { ...lines, data };
  }, [lines, heldout.data, state.data]);
  return (
    <FeedContext.Provider value={{ state, bench, noise, downloads, ladders, heldout }}>{children}</FeedContext.Provider>
  );
}
