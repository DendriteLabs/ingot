// Loaders for the feed; module-level so the polling hooks keep them stable.

import model from "../content/model.json";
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

// every round's distance line, by the round's key: the files model.json names; one that fails leaves its round
// without a line and the others as they are
const LADDERS = Object.entries(model.rounds as Record<string, { ladder?: string }>).flatMap(([q, r]) => (r.ladder ? [[q, r.ladder] as const] : []));
export async function loadLadders(signal: AbortSignal): Promise<Record<string, KlLadder>> {
  const got = await Promise.allSettled(LADDERS.map(([, url]) => getJson<KlLadder>(url, signal)));
  if (got.length && got.every((g) => g.status === "rejected")) throw (got[0] as PromiseRejectedResult).reason;
  return Object.fromEntries(got.flatMap((g, i) => (g.status === "fulfilled" ? [[LADDERS[i][0], g.value]] : [])));
}

// the token by token figure's passages; a fixed file, read once
export const loadKlDemo = (signal: AbortSignal) => getJson<KlDemo>("/data/kl-demo.json", signal);

export const loadDownloads = (signal: AbortSignal): Promise<Downloads> => getDownloads(signal);
