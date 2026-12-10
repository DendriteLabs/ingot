// The held-out KLs (/api/heldout.json): every king the held-out watcher has scored on the agent steps held out from
// the eval, against the original's saved answers, with genesis on the same answers. They replace the distance line's
// estimates and give the token summary its newest king.

import type { FeedState, King, Quant } from "../types/feed";
import { numeral, roundOf } from "./kings";
import type { KlLadder } from "./ladder";
import type { DemoSummary, KlDemo } from "./tokens";

export interface HeldoutResult {
  model: string;
  // mean KL per step over all the held-out steps, and per benchmark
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
const resultOf = (held: HeldoutFeed, k: King) => {
  const r = held.models[k.hf_repo];
  return r && (k.submission_id == null || Date.parse(r.measured_at) >= Date.parse(k.crowned_at)) ? r : null;
};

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

// the distance line with the held-out results in: each scored king at its own KL and genesis (the line's `versus`
// mark) at its KL on the same answers, so the king's gain over it compares like with like
export function withHeldout(
  ladder: KlLadder,
  held: HeldoutFeed,
  feed: FeedState,
  round: Quant,
  versus: string,
): KlLadder {
  const { genesis, kings } = heldoutOf(held, feed, round);
  if (!genesis && !kings.length) return ladder;
  return {
    ...ladder,
    models: ladder.models.map((m) => (genesis && m.label === versus ? { ...m, kl: genesis.kl } : m)),
    kings: { ...ladder.kings, ...Object.fromEntries(kings.map(({ king, result }) => [king.name, result.kl])) },
  };
}

// the token summary from the held-out results: per benchmark the newest scored king, the best scored king (by the
// headline KL) when it is another, and genesis, keyed as the token figure keys its readers ("xix", "genesis"); a
// benchmark's box holds the readers scored on it
export function heldoutSummary(
  held: HeldoutFeed,
  feed: FeedState,
  round: Quant,
): (Pick<KlDemo, "summary" | "summary_models"> & { best: string | null }) | null {
  const { genesis, kings } = heldoutOf(held, feed, round);
  const newest = kings.at(-1);
  if (!genesis || !newest) return null;
  const top = kings.reduce((a, b) => (b.result.kl < a.result.kl ? b : a));
  const shown = top === newest ? [newest] : [newest, top];
  const key = (k: (typeof kings)[number]) => numeral(k.king.name).toLowerCase();
  const summary: DemoSummary[] = Object.entries(held.benchmarks).flatMap(([id, b]) => {
    const g = genesis.benchmarks[id];
    const kl = Object.fromEntries(
      shown.flatMap((k) => (k.result.benchmarks[id] != null ? [[key(k), k.result.benchmarks[id]]] : [])),
    );
    return g != null && Object.keys(kl).length
      ? [{ domain: b.name, n: newest.result.steps?.[id] ?? b.steps, kl: { ...kl, genesis: g } }]
      : [];
  });
  return summary.length
    ? { summary, summary_models: [...shown.map(key), "genesis"], best: top === newest ? null : key(top) }
    : null;
}
