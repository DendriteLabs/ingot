// Loaders for the feed; module-level so the polling hooks keep them stable.

import { getDownloads, getJson } from "./api";
import type { BenchFeed, Downloads, FeedState, NoiseFeed } from "../types/feed";
import type { KlLadder } from "./ladder";
import type { KlDemo } from "./tokens";

export const loadState = (signal: AbortSignal) => getJson<FeedState>("/api/state.json", signal);

export const loadBench = (signal: AbortSignal) => getJson<BenchFeed>("/api/benchmarks.json", signal);

export async function loadNoise(signal: AbortSignal): Promise<Record<string, number>> {
  const doc = await getJson<NoiseFeed>("/api/noise.json", signal);
  return Object.fromEntries(doc.benchmarks.map((b) => [b.benchmark, b.noise_pp]));
}

export const loadLadder = (signal: AbortSignal) => getJson<KlLadder>("/data/kl-ladder.json", signal);

// the 9B round's line, against Qwen3.5-9B
export const loadLadder9b = (signal: AbortSignal) => getJson<KlLadder>("/data/kl-ladder-qwen35_9b.json", signal);

// the token by token figure's passages; a fixed file, read once
export const loadKlDemo = (signal: AbortSignal) => getJson<KlDemo>("/data/kl-demo.json", signal);

export const loadDownloads = (signal: AbortSignal): Promise<Downloads> => getDownloads(signal);
