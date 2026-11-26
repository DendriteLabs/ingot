import type { ReactNode } from "react";
import { usePoll } from "../../hooks/usePoll";
import { loadBench, loadDownloads, loadLadder, loadLadder9b, loadNoise, loadState } from "../../lib/feed";
import { FeedContext } from "../../lib/feedContext";
import { withOpenRounds } from "../../lib/upcoming";

// every open round is on the page even before the feed has a king of it
const loadFeed = (signal: AbortSignal) => loadState(signal).then((f) => withOpenRounds(f, new Date().toISOString()));

// one poll per feed for the whole page
export function FeedProvider({ children }: { children: ReactNode }) {
  const state = usePoll(loadFeed, 15_000);
  const bench = usePoll(loadBench, 120_000);
  const noise = usePoll(loadNoise, 600_000);
  const downloads = usePoll(loadDownloads, 600_000);
  const ladder = usePoll(loadLadder, 600_000);
  const ladder9b = usePoll(loadLadder9b, 600_000);
  return <FeedContext.Provider value={{ state, bench, noise, downloads, ladder, ladder9b }}>{children}</FeedContext.Provider>;
}
