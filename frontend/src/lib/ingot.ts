// The king ingot: the live round's kings, one slice each, in one bar that ends in the BF16 original. Each slice has
// the original's section of CELLS blocks and fills as many as its king has closed of the way from genesis to the
// original, always the same blocks first, so every king holds its predecessor's blocks and a few more.
// The geometry, the places along the bar, the view and the pointer.

import type { King, Quant } from "../types/feed";
import { numeral, roundOf } from "./kings";

export interface Slice {
  name: string;
  numeral: string;
  genesis: boolean;
  // when it was crowned, in ms
  at: number;
  // how much lower its KL is than genesis, chained duel by duel, in %
  gain: number;
  // how many of the section's blocks it fills
  cells: number;
  evalId: number | null;
}

export const DEPTH = 10;
export const HEIGHT = 10;
// how far a pointed king slides out of the bar toward the eye, in blocks
export const PULL = 4;

// the section's rows: full at the foot, the top three drawn in like a cast ingot
export function profile(z: number): [number, number] {
  const inset = z === 0 ? 0 : Math.max(0, z - (HEIGHT - 4));
  return [inset, DEPTH - inset];
}

// every block of the section as [depth, height], bottom row first
export const SECTION: readonly (readonly [number, number])[] = Array.from({ length: HEIGHT }, (_, z) => {
  const [from, to] = profile(z);
  return Array.from({ length: to - from }, (_, k) => [from + k, z] as const);
}).flat();
export const CELLS = SECTION.length;

// a fixed number in [0, 1) for a few integers, the same on every load
export const hash = (a: number, b: number, c = 0) => {
  let h = (a * 668265263 + b * 1274126177 + c * 374761393) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};

// the order blocks fill in, scattered across the section; a king's blocks are a head of it
export const ORDER = [...SECTION].sort(([ya, za], [yb, zb]) => hash(ya, za) - hash(yb, zb));

// where each block comes in the fill order, by [depth][height]
const RANK: number[][] = Array.from({ length: DEPTH }, () => Array<number>(HEIGHT).fill(-1));
ORDER.forEach(([y, z], k) => (RANK[y][z] = k));
// whether a slice filling `cells` blocks holds the block at (y, z)
export const holds = (cells: number, y: number, z: number) =>
  y >= 0 && y < DEPTH && z >= 0 && z < HEIGHT && RANK[y][z] >= 0 && RANK[y][z] < cells;

// genesis fills one block; a king as many as it has closed of the way, never all, which only the original does
export const cellsFor = (gain: number) => Math.max(1, Math.min(CELLS - 1, Math.round((CELLS * gain) / 100)));

// a round's kings from its genesis on: the live round, the last king's, unless another is asked for
export function slicesOf(kings: King[], round?: Quant): Slice[] {
  const live = round ?? (kings.length ? roundOf(kings[kings.length - 1]) : null);
  let rel = 1;
  return kings
    .filter((k) => roundOf(k) === live)
    .map((k) => {
      if (k.submission_id && k.duel_challenger != null && k.duel_king) rel *= k.duel_challenger / k.duel_king;
      const gain = 100 * (1 - rel);
      return {
        name: k.name,
        numeral: numeral(k.name, roundOf(k)),
        genesis: !k.submission_id,
        at: Date.parse(k.crowned_at),
        gain,
        cells: k.submission_id ? cellsFor(gain) : 1,
        evalId: k.eval_id,
      };
    });
}

// along the bar: slice i stands at x = i, then the next king's mould, a gap, and the original; `end` is where
// the scan stops, at the original
export const placesOf = (n: number) => ({ mould: n + 0.3, original: n + 1.6, end: n + 1.6, length: n + 2.6 });

// an oblique view: x along the bar, the depth y up and to the right by a and b, the height z up by c; in units of s
export interface View {
  s: number;
  ox: number;
  oy: number;
  a: number;
  b: number;
  c: number;
}
export const SHAPE = { a: 0.62, b: 0.42, c: 0.95 };

export const project = (v: View, x: number, y: number, z: number): [number, number] => [
  v.ox + v.s * (x + v.a * y),
  v.oy - v.s * (v.b * y + v.c * z),
];

// larger is further from the eye; faces are painted far to near
export const depthOf = (v: View, x: number, y: number, z: number) => -v.a * x + y - (v.b / v.c) * z;

// the section's blocks far to near within one slice; slices themselves are painted in order along the bar, each
// nearer than the one before
export const FAR_FIRST = [...SECTION].sort(([ya, za], [yb, zb]) => yb - (SHAPE.b / SHAPE.c) * zb - (ya - (SHAPE.b / SHAPE.c) * za));

// the largest view of a bar `length` slices long that fits a column (left, width) and a height, with room in front
// for a king pulled out
export function fitView(left: number, width: number, height: number, length: number, pad = 18): View {
  const { a, b, c } = SHAPE;
  const deep = DEPTH + PULL;
  const s = Math.max(1, Math.min(width / (length + deep * a), (height - 2 * pad) / (deep * b + HEIGHT * c)));
  return { a, b, c, s, ox: left + PULL * a * s, oy: height - pad - PULL * b * s };
}

// how tall a canvas the bar needs when it fills a column `width` wide, within MIN_H and MAX_H
export const MIN_H = 160;
export const MAX_H = 420;
export function heightFor(width: number, length: number, pad = 18) {
  const { a, b, c } = SHAPE;
  const deep = DEPTH + PULL;
  const s = width / (length + deep * a);
  return Math.round(Math.min(MAX_H, Math.max(MIN_H, s * (deep * b + HEIGHT * c) + 2 * pad)));
}

// the place under a point: of the places (an id and where it starts along the bar), the one whose whole section
// covers the point nearest the eye
export function pick(v: View, px: number, py: number, places: { id: number; x: number }[]): number | null {
  let best: { id: number; depth: number } | null = null;
  for (let y = 0; y <= DEPTH; y += 0.5) {
    const X = (px - v.ox) / v.s - v.a * y;
    const z = ((v.oy - py) / v.s - v.b * y) / v.c;
    if (z < 0 || z > HEIGHT) continue;
    const hit = places.find((p) => X >= p.x && X < p.x + 1);
    const depth = depthOf(v, X, y, z);
    if (hit && (!best || depth < best.depth)) best = { id: hit.id, depth };
  }
  return best?.id ?? null;
}
