// Held-out next-token KL, keyed by each release’s Hugging Face repository.

import type { FeedState, King, Quant } from "../types/feed";
import { numeral, roundOf } from "./kings";
import type { Work } from "./ladder";
import type { DemoSummary, KlDemo } from "./tokens";

export interface HeldoutResult {
  model: string;
  // The published KL and the individual benchmark results.
  kl: number;
  benchmarks: Record<string, number>;
  // the steps it was scored on per benchmark, where they differ from the benchmark's own count
  steps?: Record<string, number>;
  measured_at: string;
}

export interface HeldoutFeed {
  measured_on: string;
  benchmarks: Record<string, { name: string; steps: number }>;
  updated_at: string | null;
  // by Hugging Face repo
  models: Record<string, HeldoutResult>;
}

// a king's own result: one measured after its crowning, so a name used again after a reset does not take its
// predecessor's
export const resultOf = (held: HeldoutFeed, k: King) => {
  const r = held.models[k.hf_repo];
  return r && (k.submission_id == null || Date.parse(r.measured_at) >= Date.parse(k.crowned_at)) ? r : null;
};

// a king's KL by kind of work, as the public files' are split: coding is the SWE-bench steps, agentic the terminal and
// personal-agent steps together, each benchmark weighed by its steps; null until both kinds are measured
export function workOf(held: HeldoutFeed, k: King): Record<Work, number> | null {
  const r = resultOf(held, k);
  if (!r) return null;
  const { "swe-ml": coding, tb21, assist } = r.benchmarks;
  if (coding == null || tb21 == null || assist == null) return null;
  const steps = (id: string) => r.steps?.[id] ?? held.benchmarks[id].steps;
  const [t, a] = [steps("tb21"), steps("assist")];
  return { coding, agentic: (tb21 * t + assist * a) / (t + a) };
}

const kingsOf = (feed: FeedState, round: Quant) => feed.kings.filter((k) => roundOf(k) === round);

// the round's genesis on the held-out steps, and its kings that have a result, oldest first
export function heldoutOf(held: HeldoutFeed, feed: FeedState, round: Quant) {
  const rows = kingsOf(feed, round);
  const base = rows.filter((k) => k.submission_id == null).at(-1);
  const genesis = base ? resultOf(held, base) : null;
  const kings = rows.flatMap((k) => {
    const r = k.submission_id != null ? resultOf(held, k) : null;
    return r ? [{ king: k, result: r }] : [];
  });
  return { genesis, kings };
}

// the token summary from the held-out results: per benchmark the newest scored king and genesis, keyed as the token
// figure keys its readers ("xix", "genesis"); a benchmark's box holds the readers scored on it
export function heldoutSummary(
  held: HeldoutFeed,
  feed: FeedState,
  round: Quant,
): Pick<KlDemo, "summary" | "summary_models"> | null {
  const { genesis, kings } = heldoutOf(held, feed, round);
  const newest = kings.at(-1);
  if (!genesis || !newest) return null;
  const key = numeral(newest.king.name).toLowerCase();
  const summary: DemoSummary[] = Object.entries(held.benchmarks).flatMap(([id, b]) => {
    const g = genesis.benchmarks[id];
    const kl = newest.result.benchmarks[id];
    return g != null && kl != null
      ? [{ domain: b.name, n: newest.result.steps?.[id] ?? b.steps, kl: { [key]: kl, genesis: g } }]
      : [];
  });
  return summary.length ? { summary, summary_models: [key, "genesis"] } : null;
}
