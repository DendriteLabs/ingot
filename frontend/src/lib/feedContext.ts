import { createContext } from "react";
import type { Polled } from "../hooks/usePoll";
import type { BenchFeed, Downloads, FeedState } from "../types/feed";
import type { KlLadder } from "./ladder";

export interface Feed {
  state: Polled<FeedState>;
  bench: Polled<BenchFeed>;
  noise: Polled<Record<string, number>>;
  downloads: Polled<Downloads>;
  ladder: Polled<KlLadder>;
  ladder9b: Polled<KlLadder>;
}

export const FeedContext = createContext<Feed | null>(null);
