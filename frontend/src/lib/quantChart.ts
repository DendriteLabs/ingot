// The size chart's geometry: a log scale for file size, a linear one for KL cut off at the top, and where names go.

import type { Work } from "./ladder";

export interface ChartMark extends Record<Work, number> {
  key: string;
  name: string;
  // the name beside the mark
  label: string;
  source: string;
  repo: string;
  gb: number;
  kind: "file" | "genesis" | "king";
}
export interface Placed extends ChartMark {
  x: number;
  y: number;
  kl: number;
  // above the axis: drawn at its top with the value written out
  off: boolean;
}
export interface Box {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

// one axis for both kinds of work, so switching moves the marks and not the scale; the few files far above it would
// press all the others flat
const TOP = 0.07;
export const Y_TICKS = [0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];
const SIZES = [2, 3, 4, 5, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 70, 100];
// the least room for a size on the axis, in pixels
const TICK = 38;

export function chartScale(sizes: number[], box: Box) {
  const [from, to] = [0.93 * Math.min(...sizes), 1.07 * Math.max(...sizes)];
  const x = (gb: number) => box.left + (Math.log(gb / from) / Math.log(to / from)) * (box.right - box.left);
  const y = (kl: number) => box.bottom - (Math.min(kl, TOP) / TOP) * (box.bottom - box.top);
  const ticks = SIZES.filter((s) => s >= from && s <= to).reduce<number[]>(
    (kept, s) => (kept.length && x(s) - x(kept[kept.length - 1]) < TICK ? kept : [...kept, s]),
    [],
  );
  return { x, y, ticks, off: (kl: number) => kl > TOP };
}

// a name's height, the width of one letter, and how far around its mark it may stand
const LINE = 16;
const LETTER = 7;
const REACH = [15, 19, 24, 34];
const ANGLES = {
  file: [-30, 0, 30, -60, 60, 180, 150, -150, -90, 90],
  // the king stands at the limit: its name is inside it, and past it only without room there
  king: [180, 0, 30],
};
// what a series line running through a name costs, against a pixel of distance: little for the king's, which stays close
const CROSSED = { file: 2, king: 0.1 };
// what a name costs that stands nearer to another mark than to its own
const STRAY = 40;

const meet = (a: Box, b: Box) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;

// where each name goes: its middle, and its left edge or, left of its mark, its right one; the king's first. The
// starting file has a callout of its own. A name stays on its mark's side of the size limit, off every other name and
// mark, and off the lines where it can; one without room is left to the tooltip
export function placeLabels(marks: Placed[], lines: Placed[][], taken: Box[], box: Box, limit: number, named: (m: Placed) => boolean) {
  const out = new Map<string, { x: number; y: number; end: boolean }>();
  const around = (m: Placed) => ({ left: m.x - 8, right: m.x + 8, top: m.y - 8, bottom: m.y + 8 });
  const full = [...taken, ...marks.map(around)];
  const along = lines.flatMap((l) =>
    l.slice(1).flatMap((b, i) =>
      Array.from({ length: 41 }, (_, k) => [l[i].x + (k / 40) * (b.x - l[i].x), l[i].y + (k / 40) * (b.y - l[i].y)]),
    ),
  );
  const first = (m: Placed) => Number(m.kind !== "king");
  for (const m of marks.filter((p) => !p.off && named(p)).sort((a, b) => first(a) - first(b) || a.x - b.x)) {
    const kind = m.kind === "king" ? "king" : "file";
    const w = m.label.length * (kind === "king" ? LETTER + 1 : LETTER);
    let best: { x: number; y: number; end: boolean; b: Box; cost: number } | null = null;
    for (const r of REACH)
      for (const a of ANGLES[kind]) {
        const cos = Math.cos((a * Math.PI) / 180);
        const cx = m.x + r * cos;
        const y = m.y + r * Math.sin((a * Math.PI) / 180);
        const left = cos > 0.3 ? cx : cos < -0.3 ? cx - w : cx - w / 2;
        const b = { left, right: left + w, top: y - LINE / 2, bottom: y + LINE / 2 };
        const right = kind === "king" ? cos > 0 : m.x > limit;
        if (b.left < box.left || b.right > box.right || b.top < box.top || b.bottom > box.bottom - 1) continue;
        if (right ? b.left < limit + 5 : b.right > limit - 5) continue;
        if (full.some((o) => meet(b, o))) continue;
        const gap = (p: Placed) => Math.hypot(Math.max(b.left - p.x, p.x - b.right, 0), Math.max(b.top - p.y, p.y - b.bottom, 0));
        const stray = marks.some((p) => p !== m && gap(p) < gap(m) - 1) ? STRAY : 0;
        const cost = r + stray + CROSSED[kind] * along.filter(([px, py]) => px > b.left && px < b.right && py > b.top && py < b.bottom).length;
        if (!best || cost < best.cost) best = { x: cos < -0.3 ? left + w : left, y, end: cos < -0.3, b, cost };
      }
    if (!best) continue;
    out.set(m.key, best);
    full.push(best.b);
  }
  return out;
}
