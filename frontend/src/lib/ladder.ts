// The distance line: common quantizations and measured kings by KL to the original, on the same held-out steps.

export interface KlLadder {
  measured_on: string;
  models: { label: string; repo: string | null; gb: number; kl: number }[];
  kings: Record<string, number>;
  // the public files by size and KL on two kinds of work, for the size chart; a ladder without it has the line only
  quants?: { steps: Record<Work, number>; files: QuantFile[] };
}

export type Work = "agentic" | "coding";
export interface QuantFile extends Record<Work, number> {
  label: string;
  // who published it
  source: string;
  repo: string;
  gb: number;
  // the file the competition started from
  genesis?: boolean;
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

// a king is on the line once it has its own measurement: another king's KL says nothing about it
export function ladderMarks(
  ladder: KlLadder,
  king: { name: string; hf_repo: string } | null,
  kingLabel: string,
  gb: number,
) {
  const kl = king ? ladder.kings[king.name] : undefined;
  const marks = [
    ...ladder.models.map((m) => ({ ...m, king: false })),
    ...(king && kl != null ? [{ label: kingLabel, repo: king.hf_repo, gb, kl, king: true }] : []),
  ].sort((a, b) => a.kl - b.kl);
  const top = 1.06 * (marks.at(-1)?.kl ?? 1);
  // top is the line's right end in KL, so a position reads back as KL = pos * top / 100
  return { marks: marks.map<LadderMark>((m) => ({ ...m, pos: (100 * m.kl) / top })), kl: kl ?? null, top };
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

// where a label sits: above or below the line, and in the row next to the line or the one beyond it
export interface LabelSlot {
  below: boolean;
  far: boolean;
}

// labels go above the line and the king's below, in the row next to the line; one that would touch the last label
// there takes the other side, then the far row of its own side, then the far row of the other. minGap is a label's
// width in % of the line.
export function placeLabels(marks: LadderMark[], minGap: number): LabelSlot[] {
  const last = new Map<string, number>();
  const key = (s: LabelSlot) => `${s.below ? "b" : "a"}${s.far ? 1 : 0}`;
  return marks.map((m) => {
    const c = labelCentre(m.pos, minGap);
    const order: LabelSlot[] = [
      { below: m.king, far: false },
      { below: !m.king, far: false },
      { below: m.king, far: true },
      { below: !m.king, far: true },
    ];
    const room = (s: LabelSlot) => c - (last.get(key(s)) ?? -Infinity);
    const slot = order.find((s) => room(s) >= minGap) ?? order.reduce((best, s) => (room(s) > room(best) ? s : best));
    last.set(key(slot), c);
    return slot;
  });
}

// the largest quantization that a file is both smaller than and closer to the original than
export const beaten = (ladder: KlLadder | undefined, gb: number, kl: number) =>
  ladder?.models.filter((m) => m.gb > gb && m.kl > kl).sort((a, b) => b.gb - a.gb)[0] ?? null;
