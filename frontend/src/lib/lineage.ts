// The lineage chart's columns for uPlot: one shared time axis, the kings as a stepped series,
// the challengers that lost as points, and what each point is for the readout.

import type { Chapter } from "./datasets";
import { relIn, type RankedKing } from "./kings";
import type { Loser } from "../types/feed";

export type Metric = "gain" | "kl";

export interface LineagePoint {
  // start: where a dataset's chapter opens, the king reigning then at the level measured on the new samples
  kind: "king" | "challenger" | "end" | "start";
  label: string;
  uid: number | null;
  // the eval behind the point: the duel that crowned the king, or the one the challenger lost
  evalId: number | null;
}

export interface Lineage {
  x: number[];
  king: (number | null)[];
  challengers: (number | null)[];
  points: LineagePoint[];
  // how many kings were crowned in the chapter shown
  crowned: number;
  // what a challenger has to reach to take the crown now, in the chart's measure (from the genesis before the first
  // king); null without a margin, or where the reigning model has no KL yet
  target: number | null;
}

// x in unix seconds, as uPlot wants; KL is each eval's own and does not compare across evals.
// The king's value holds at every row, so any window shows who reigned; the line runs on to now in an open round
// and to the last event in a closed one. Figures compare within one dataset only, so in a round that started again
// on a new dataset the chart is the newest chapter alone (or the one asked for): it opens with the king reigning at
// the switch, at the level its baseline gives it, and the chapters before it are closed ones, shown on their own.
export function lineage(
  kings: RankedKing[],
  losers: Loser[],
  metric: Metric,
  now: number | null,
  chapters: Chapter[] = [],
  only?: number,
  margin?: number | null,
  // kings and challengers before this time (ms) are left out: a competition whose rules changed shows what came after
  since: number = -Infinity,
): Lineage {
  const rows: { t: number; king: number | null; challenger: number | null; point: LineagePoint }[] = [];
  const byId = new Map(kings.map((k) => [k.id, k]));
  const shown = only ?? Math.max(0, chapters.length - 1);
  const from = chapters[shown]?.from ?? -Infinity;
  const to = chapters[shown + 1]?.from ?? Infinity;
  const own = kings.filter((k) => k.chapter === shown && Date.parse(k.crowned_at) >= since);

  // the chapter opens with the king reigning then, at its baseline
  const base = chapters[shown]?.base;
  const opener = base && since <= from ? kingAt(kings, from / 1000) : null;
  if (base && opener)
    rows.push({
      t: from / 1000,
      king: metric === "gain" ? 100 * (1 - base.rel) : base.kl,
      challenger: null,
      point: { kind: "start", label: opener.name, uid: opener.uid, evalId: null },
    });
  for (const k of own) {
    const value = metric === "gain" ? k.gain : k.score;
    rows.push({
      t: Date.parse(k.crowned_at) / 1000,
      king: value,
      challenger: null,
      point: { kind: "king", label: k.name, uid: k.uid, evalId: k.eval_id },
    });
  }
  for (const l of losers) {
    const king = byId.get(l.king_id);
    const t = Date.parse(l.finished_at);
    if (!king || !(l.score_king > 0) || t < from || t < since || t >= to) continue;
    const value = metric === "gain" ? 100 * (1 - relIn(king, chapters, shown) * (l.score_challenger / l.score_king)) : l.score_challenger;
    if (!Number.isFinite(value)) continue;
    rows.push({
      t: t / 1000,
      king: null,
      challenger: value,
      point: { kind: "challenger", label: king.name, uid: l.uid, evalId: l.id },
    });
  }
  rows.sort((a, b) => a.t - b.t);
  const last = own.at(-1) ?? opener;
  if (last && rows.length) {
    const lastAt = Math.max(rows[rows.length - 1].t, Date.parse(last.crowned_at) / 1000);
    rows.push({
      t: Math.max(now != null && to === Infinity ? now / 1000 : rows[rows.length - 1].t, lastAt + 1),
      king: null,
      challenger: null,
      point: { kind: "end", label: last.name, uid: last.uid, evalId: null },
    });
  }
  let reigning: number | null = null;
  for (const r of rows) {
    if (r.point.kind === "king" || r.point.kind === "start") reigning = r.king;
    else r.king = reigning;
  }
  // the crown goes to a KL lower than the king's by the margin: in KL that is the king's times (1 − margin), and
  // the same factor on its KL relative to genesis
  const reign = own.at(-1) ?? opener ?? kings.at(-1);
  const rel = reign ? relIn(reign, chapters, shown) : null;
  const kl = reign ? (reign.chapter === shown ? reign.score : (base?.kl ?? reign.score)) : null;
  const target =
    margin == null || !reign || to !== Infinity
      ? null
      : metric === "gain"
        ? rel != null
          ? 100 * (1 - rel * (1 - margin))
          : null
        : kl != null
          ? kl * (1 - margin)
          : null;
  return {
    x: rows.map((r) => r.t),
    king: rows.map((r) => r.king),
    challengers: rows.map((r) => r.challenger),
    points: rows.map((r) => r.point),
    crowned: own.filter((k) => k.submission_id).length,
    target,
  };
}

// the reigning king at time t: the last coronation at or before it
export function kingAt(kings: RankedKing[], t: number) {
  let found: RankedKing | null = null;
  for (const k of kings) if (Date.parse(k.crowned_at) / 1000 <= t) found = k;
  return found;
}
