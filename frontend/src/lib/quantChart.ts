// The size chart's geometry: a log scale for file size, a linear one for KL cut off at the top, and where names go.

import type { Work } from "./ladder";

export interface ChartMark extends Record<Work, number> {
  key: string;
  name: string;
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
export const Y_TICKS = [0, 0.02, 0.04, 0.06];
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

// files that share a place on the chart, in pixels: they stand side by side there, SIDE to either side of it
export const SAME = 5;
const SIDE = 6;
export function nudge(marks: Placed[]): Placed[] {
  return marks.map((m) => {
    const group = marks.filter((p) => p.kind === "file" && !p.off && Math.hypot(p.x - m.x, p.y - m.y) < SAME);
    return m.kind === "file" && group.length > 1 ? { ...m, x: m.x + SIDE * (2 * group.indexOf(m) - group.length + 1) } : m;
  });
}

// a name's height and the width of one of its letters
const LINE = 16;
const LETTER = 7;
// how far a name's near edge stands from its mark's middle, beside it and over or under it
const BESIDE = 13;
const OVER = 10;

export interface Label {
  text: string;
  x: number;
  y: number;
  // inside the limit a name stands before its mark, past it under or over it
  before?: boolean;
}
const meet = (a: Box, b: Box) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;

// the middle of each name: the first of its places that touches no mark, no line and no other name; one without such
// a place is left to the tooltip
export function placeLabels(labels: Label[], marks: Placed[], lines: Placed[][], taken: Box[], box: Box) {
  const full = [...taken, ...marks.map((m) => ({ left: m.x - 8, right: m.x + 8, top: m.y - 8, bottom: m.y + 8 }))];
  const along = lines.flatMap((l) =>
    l.slice(1).flatMap((b, i) =>
      Array.from({ length: 101 }, (_, k) => [l[i].x + (k / 100) * (b.x - l[i].x), l[i].y + (k / 100) * (b.y - l[i].y)]),
    ),
  );
  return labels.flatMap(({ text, x, y, before }) => {
    const half = (text.length * LETTER) / 2;
    const [side, over] = [BESIDE + half, OVER + LINE / 2];
    const corner = half + 4;
    const places = before
      ? [[-side, 0]]
      : [[0, over], [-corner, over], [corner, -over], [0, -over], [side, 0], [corner, over]];
    for (const [dx, dy] of places) {
      const b = { left: x + dx - half, right: x + dx + half, top: y + dy - LINE / 2, bottom: y + dy + LINE / 2 };
      if (b.left < box.left || b.right > box.right || b.top < box.top || b.bottom > box.bottom - 1) continue;
      if (full.some((o) => meet(b, o)) || along.some(([px, py]) => px > b.left && px < b.right && py > b.top && py < b.bottom)) continue;
      full.push(b);
      return [{ text, x: x + dx, y: y + dy }];
    }
    return [];
  });
}
