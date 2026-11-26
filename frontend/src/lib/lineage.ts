// The lineage chart's columns for uPlot: one shared time axis, the kings as a stepped series,
// the challengers that lost as points, and what each point is for the readout.

import type { RankedKing } from "./kings";
import type { Loser } from "../types/feed";

export type Metric = "gain" | "kl";

export interface LineagePoint {
  kind: "king" | "challenger" | "end";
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
}

// x in unix seconds, as uPlot wants; KL is each eval's own and does not compare across evals.
// The king's value holds at every row, so any window shows who reigned; the line runs on to now in an open round
// and to the last event in a closed one.
export function lineage(kings: RankedKing[], losers: Loser[], metric: Metric, now: number | null): Lineage {
  const rows: { t: number; king: number | null; challenger: number | null; point: LineagePoint }[] = [];
  const byId = new Map(kings.map((k) => [k.id, k]));

  for (const k of kings) {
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
    if (!king || !(l.score_king > 0)) continue;
    const value = metric === "gain" ? 100 * (1 - king.rel * (l.score_challenger / l.score_king)) : l.score_challenger;
    if (!Number.isFinite(value)) continue;
    rows.push({
      t: Date.parse(l.finished_at) / 1000,
      king: null,
      challenger: value,
      point: { kind: "challenger", label: king.name, uid: l.uid, evalId: l.id },
    });
  }
  rows.sort((a, b) => a.t - b.t);
  const last = kings.at(-1);
  if (last && rows.length) {
    rows.push({
      t: Math.max(now != null ? now / 1000 : rows[rows.length - 1].t, Date.parse(last.crowned_at) / 1000 + 1),
      king: null,
      challenger: null,
      point: { kind: "end", label: last.name, uid: last.uid, evalId: null },
    });
  }
  let reigning: number | null = null;
  for (const r of rows) {
    if (r.point.kind === "king") reigning = r.king;
    else r.king = reigning;
  }
  return {
    x: rows.map((r) => r.t),
    king: rows.map((r) => r.king),
    challengers: rows.map((r) => r.challenger),
    points: rows.map((r) => r.point),
  };
}

// the reigning king at time t: the last coronation at or before it
export function kingAt(kings: RankedKing[], t: number) {
  let found: RankedKing | null = null;
  for (const k of kings) if (Date.parse(k.crowned_at) / 1000 <= t) found = k;
  return found;
}
