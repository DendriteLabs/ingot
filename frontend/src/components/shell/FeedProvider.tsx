import { useMemo, type ReactNode } from "react";
import { usePoll } from "../../hooks/usePoll";
import { useQueryParam } from "../../hooks/useQueryParam";
import { withExtraRounds } from "../../fixtures/extra-rounds.dev";
import { withV8Kings } from "../../fixtures/v8-kings.dev";
import { PREVIEW_PARAM, withDatasets } from "../../lib/datasets";
import { loadBench, loadDownloads, loadHeldout, loadLadders, loadNoise, loadState } from "../../lib/feed";
import { FeedContext } from "../../lib/feedContext";
import { withAnnounced } from "../../lib/launch";
import { withOpenRounds } from "../../lib/upcoming";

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
  const downloads = usePoll(loadDownloads, 600_000, "downloads");
  const ladders = usePoll(loadLadders, 600_000, "ladders");
  const heldout = usePoll(loadHeldout, 600_000, "heldout");
  const noise = usePoll(loadNoise, 600_000, "noise");
  return (
    <FeedContext.Provider value={{ state, bench, downloads, ladders, heldout, noise }}>{children}</FeedContext.Provider>
  );
}
