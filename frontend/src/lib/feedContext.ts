import { createContext } from "react";
import type { Polled } from "../hooks/usePoll";
import type { BenchFeed, Downloads, FeedState } from "../types/feed";
import type { HeldoutFeed } from "./heldout";
import type { KlLadder } from "./ladder";

export interface Feed {
  state: Polled<FeedState>;
  bench: Polled<BenchFeed>;
  noise: Polled<Record<string, number>>;
  downloads: Polled<Downloads>;
  // the distance lines by round key, for the rounds that have one, with the held-out results in
  ladders: Polled<Record<string, KlLadder>>;
  heldout: Polled<HeldoutFeed>;
}

export const FeedContext = createContext<Feed | null>(null);
