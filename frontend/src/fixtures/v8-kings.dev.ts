// DEV-ONLY FIXTURE, not data. With the dev server and ?fixture=v8kings in the address (beside ?dataset=v8), each
// competition that started again on the newest dataset gets three made-up kings and a few made-up lost challenges
// after the switch, to see how the lineage chart and the bar grow. Every KL in it is invented. A production build
// never turns it on: the switch below is false there, and the bundler drops what hangs on it.

import type { FeedState, King, Loser } from "../types/feed";

const on = import.meta.env.DEV && new URLSearchParams(window.location.search).get("fixture")?.split(",").includes("v8kings");

const ROMAN: [number, string][] = [
  [100, "C"],
  [90, "XC"],
  [50, "L"],
  [40, "XL"],
  [10, "X"],
  [9, "IX"],
  [5, "V"],
  [4, "IV"],
  [1, "I"],
];
const roman = (n: number) => {
  let out = "";
  for (const [v, r] of ROMAN)
    while (n >= v) {
      out += r;
      n -= v;
    }
  return out;
};
// each made-up king's KL as a share of the king before it, and when it is crowned, as a share of the time since the switch
const STEPS: [number, number][] = [
  [0.981, 0.22],
  [0.979, 0.47],
  [0.984, 0.78],
];

export function withV8Kings(feed: FeedState): FeedState {
  if (!import.meta.env.DEV) return feed;
  const dataset = feed.datasets?.at(-1);
  if (!on || !dataset?.started_at || !dataset.baselines.length) return feed;
  const from = Date.parse(dataset.started_at);
  const span = Date.now() - from;
  const kings: King[] = [];
  const losers: Loser[] = [];
  dataset.baselines.forEach((b, i) => {
    const own = feed.kings.filter((k) => k.family === b.family && k.quant === b.quant && k.submission_id);
    const last = own.at(-1);
    if (!last) return;
    const tail = last.name.split("-").slice(2).join("-");
    let kl = b.king_kl;
    let king = last.id;
    STEPS.forEach(([step, when], n) => {
      const at = from + span * when;
      // two challengers that fell short of the king reigning then
      [0.35, 0.75].forEach((f, j) =>
        losers.push({
          id: -2000 - 100 * i - 10 * n - j,
          finished_at: new Date(at - span * 0.2 * f).toISOString(),
          king_id: king,
          score_challenger: kl * (1 - 0.004 * (j + 1)),
          score_king: kl,
          uid: 0,
          king: "fixture",
          family: b.family,
          quant: b.quant,
        }),
      );
      const next = kl * step;
      king = -3000 - 100 * i - n;
      kings.push({
        id: king,
        submission_id: `fixture-v8-${i}-${n}`,
        hotkey: "5FixtureFixtureFixtureFixtureFixtureFixtureFixtu",
        uid: 0,
        hf_repo: last.hf_repo,
        crowned_at: new Date(at).toISOString(),
        family: b.family,
        quant: b.quant,
        ordinal: own.length + n + 1,
        score: next,
        duel_challenger: next,
        duel_king: kl,
        eval_id: null,
        name: `Ingot-${roman(own.length + n + 1)}-${tail}`,
      });
      kl = next;
    });
  });
  return { ...feed, kings: [...feed.kings, ...kings], losers: [...feed.losers, ...losers] };
}
