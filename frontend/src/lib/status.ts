// The one-line live status: the king, its KL and how far it has come.

import type { FeedState, King, Quant } from "../types/feed";
import { kl, pct } from "./format";
import { datasetWords } from "./datasets";
import { baselineOf, numeral, roundOf, standingOf, withGains } from "./kings";

// a round's reigning king when a round is named, else the feed's king (the start page's round)
export function statusParts(feed: FeedState, round?: Quant) {
  const own = round ? feed.kings.filter((k) => roundOf(k) === round) : [];
  const current: King | null = round ? (own.filter((k) => k.submission_id).at(-1) ?? own.at(-1) ?? null) : feed.king;
  const q = current ? roundOf(current) : round;
  // the reigning king's KL below its round's starting point, chained duel by duel on the dataset live now
  const standing = current?.submission_id && q ? standingOf(withGains(feed.kings, q, feed.datasets), q, feed.datasets) : null;
  return {
    king: current ? numeral(current.name, q) : "—",
    crowned: current?.submission_id != null,
    kl: kl(standing ? standing.kl : current?.score),
    gain: standing ? pct(standing.gain) : current ? pct(0) : null,
    // the dataset the figure is on, where the round has started again on one
    dataset: standing?.dataset ? datasetWords(standing.dataset) : null,
    genesis: baselineOf(q),
  };
}
