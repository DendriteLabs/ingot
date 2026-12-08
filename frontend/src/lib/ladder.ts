// The distance line: common quantizations and measured kings by KL to the original, on the same held-out steps.

import { numeral, romanValue } from "./kings";

export interface KlLadder {
  measured_on: string;
  models: { label: string; repo: string | null; gb: number; kl: number }[];
  kings: Record<string, number>;
}

export interface LadderMark {
  label: string;
  repo: string | null;
  gb: number;
  kl: number;
  king: boolean;
  // position on the line, 0 is the original, in %
  pos: number;
}

// a king not measured yet takes the newest measured king's KL, marked as an estimate
export function ladderMarks(
  ladder: KlLadder,
  king: { name: string; hf_repo: string } | null,
  kingLabel: string,
  gb: number,
) {
  const from = measuredKing(ladder);
  const measured = from ? ladder.kings[from] : undefined;
  const own = king ? ladder.kings[king.name] : undefined;
  const estimated = own == null;
  const kl = own ?? measured;
  const marks = [
    ...ladder.models.map((m) => ({ ...m, king: false })),
    ...(king && kl != null ? [{ label: kingLabel, repo: king.hf_repo, gb, kl, king: true }] : []),
  ].sort((a, b) => a.kl - b.kl);
  const top = 1.06 * (marks.at(-1)?.kl ?? 1);
  // top is the line's right end in KL, so a position reads back as KL = pos * top / 100
  return { marks: marks.map<LadderMark>((m) => ({ ...m, pos: (100 * m.kl) / top })), kl: kl ?? null, estimated, top };
}

// the measured king whose KL stands in for one not measured yet: the newest of them, the one it took the crown from
// or the closest before that
export function measuredKing(ladder: KlLadder): string | null {
  return Object.keys(ladder.kings).sort((a, b) => romanValue(numeral(b)) - romanValue(numeral(a)))[0] ?? null;
}

// how much closer the king is than a named baseline, in %
export function closerThan(ladder: KlLadder, baseline: string, kl: number | null) {
  const base = ladder.models.find((m) => m.label === baseline)?.kl;
  return base && kl != null ? (100 * (base - kl)) / base : null;
}

// where a mark's label sits along the line: centred on it, or running inwards from either end
export const labelCentre = (pos: number, minGap: number) =>
  pos < START ? pos + minGap / 2 : pos > END ? pos - minGap / 2 : pos;
export const START = 6;
export const END = 88;

// labels go above the line and the king's below; one that would touch the last label on its side moves to the
// other side, or, when both sides are crowded, to the one with more room. minGap is a label's width in % of the line.
export function placeLabels(marks: LadderMark[], minGap: number) {
  let above = -Infinity;
  let below = -Infinity;
  return marks.map((m) => {
    const c = labelCentre(m.pos, minGap);
    const down = m.king || (c - above < minGap && c - below > c - above);
    if (down) below = c;
    else above = c;
    return down;
  });
}
