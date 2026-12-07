import { createContext } from "react";
import type { Polled } from "../hooks/usePoll";
import type { BenchFeed, Downloads, FeedState } from "../types/feed";
import type { KlLadder } from "./ladder";

export interface Feed {
  state: Polled<FeedState>;
  bench: Polled<BenchFeed>;
  noise: Polled<Record<string, number>>;
  downloads: Polled<Downloads>;
  // the distance lines by round key, for the rounds that have one
  ladders: Polled<Record<string, KlLadder>>;
}

export const FeedContext = createContext<Feed | null>(null);
