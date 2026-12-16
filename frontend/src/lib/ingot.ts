// The king ingot: one bar of blocks per round, in the shape of a cast ingot. All of the bar's blocks are the way from
// the round's genesis to the BF16 original; as many are filled as the reigning king's KL is below the genesis's, in
// one fixed order along the bar, and each king owns the blocks it added. The first blocks stand for the genesis.
// The slices, the bar's blocks, the view and the pointer.

import type { Dataset, King, Quant } from "../types/feed";
import { chaptersOf, roundStart } from "./datasets";
import { numeral, roundOf, withGains } from "./kings";

export interface Slice {
  name: string;
  numeral: string;
  genesis: boolean;
  // when it was crowned, in ms
  at: number;
  // how much lower its KL is than genesis, chained duel by duel, in %
  gain: number;
  evalId: number | null;
  // one slice for all the kings of a closed dataset chapter: their gain is inside the next chapter's starting point,
  // so they are cast together, as far as the last of them stands on the next dataset
  era?: { first: string; last: string; kings: number };
}

// a round's kings from its genesis on: the live round, the last king's, unless another is asked for. In a round that
// started again on a new dataset the bar is on the newest one: the kings of each chapter before it are one slice
export function slicesOf(kings: King[], round?: Quant, datasets?: Dataset[]): Slice[] {
  const live = round ?? (kings.length ? roundOf(kings[kings.length - 1]) : null);
  if (!live) return [];
  const ranked = withGains(kings, live, datasets);
  const chapters = chaptersOf(datasets, live, roundStart(ranked));
  const newest = Math.max(0, chapters.length - 1);
  const slice = (k: (typeof ranked)[number]): Slice => ({
    name: k.name,
    numeral: numeral(k.name, live),
    genesis: !k.submission_id,
    at: Date.parse(k.crowned_at),
    gain: k.gain,
    evalId: k.eval_id,
  });
  const out = ranked.filter((k) => !k.submission_id || k.chapter === newest).map(slice);
  for (let c = newest - 1; c >= 0; c--) {
    const own = ranked.filter((k) => k.submission_id && k.chapter === c);
    const next = chapters[c + 1];
    if (!own.length || !next.base) continue;
    const [first, last] = [numeral(own[0].name, live), numeral(own[own.length - 1].name, live)];
    const era: Slice = {
      name: `era-${chapters[c].dataset.id}`,
      numeral: first === last ? first : `${first}–${last}`,
      genesis: false,
      at: next.from,
      gain: 100 * (1 - next.base.rel),
      evalId: null,
      era: { first, last, kings: own.length },
    };
    // after the genesis, before every slice already placed: the chapters are walked newest first
    const at = out.findIndex((x) => !x.genesis);
    out.splice(at < 0 ? out.length : at, 0, era);
    // the bar's time begins where its dataset does: the genesis and the kings before stand at the switch
    for (const x of out) if (x.genesis) x.at = Math.max(x.at, era.at);
  }
  return out;
}

// the bar's section in blocks: how deep its foot is, how many rows high, and how far each row is drawn in from the
// row under the foot's edge, on every side, so the bar narrows upward like a cast ingot and its top edges are bevelled
export const DEPTH = 10;
export const HEIGHT = 6;
const INSET = [0, 0, 1, 1, 2, 2];
// the columns at the bar's start that are the genesis, and how many blocks past the filled ones stand for the next king
const STUB = 2;
export const NEXT = 24;

export interface Bar {
  cols: number;
  depth: number;
  height: number;
  // every block as [x, y, z] in the order blocks are filled, which is also far to near: column by column along the
  // bar, each column sheet by sheet from the back to the front, each sheet from the foot up. A king's blocks are so
  // whole upright sheets: the front of one column and the back of the next
  order: (readonly [number, number, number])[];
  // a block's place in that order by its coordinates, -1 where the bar has none
  index: Int32Array;
  // how many blocks the genesis columns hold
  stub: number;
}

const BARS = new Map<string, Bar>();
export function barOf(cols: number, depth = DEPTH, height = HEIGHT): Bar {
  const key = `${cols}-${depth}-${height}`;
  const kept = BARS.get(key);
  if (kept) return kept;
  const order: [number, number, number][] = [];
  const index = new Int32Array(cols * depth * height).fill(-1);
  let stub = 0;
  for (let x = 0; x < cols; x++) {
    for (let y = depth - 1; y >= 0; y--) {
      for (let z = 0; z < height; z++) {
        const inset = INSET[z];
        if (x < inset || x >= cols - inset || y < inset || y >= depth - inset) continue;
        index[(x * height + z) * depth + y] = order.length;
        order.push([x, y, z]);
      }
    }
    if (x === STUB - 1) stub = order.length;
  }
  const bar = { cols, depth, height, order, index, stub };
  BARS.set(key, bar);
  return bar;
}

export const blockAt = (bar: Bar, x: number, y: number, z: number) =>
  x < 0 || x >= bar.cols || y < 0 || y >= bar.depth || z < 0 || z >= bar.height ? -1 : bar.index[(x * bar.height + z) * bar.depth + y];

// Keep the cubes on the same grid. Fit the length to the desired block count after rounding the cross-section.
export function scaledBar(full: Bar, ratio: number) {
  const scale = Math.cbrt(ratio);
  const height = Math.max(2, Math.round(full.height * scale));
  const depth = Math.max(4, Math.round(full.depth * scale));
  let section = 0;
  let bevel = 0;
  for (const inset of INSET.slice(0, height)) {
    const width = depth - 2 * inset;
    section += width;
    bevel += width * 2 * inset;
  }
  return barOf(Math.round((full.order.length * ratio + bevel) / section), depth, height);
}

// the scan runs from 0 to n as the kings are cast one by one, then rests a moment at `end`; the pointer's places
// past the kings are n for the next king and n + 1 for the original
export const placesOf = (n: number) => ({ next: n, original: n + 1, end: n + 0.6 });

// an oblique view: x along the bar, the depth y up and to the right by a and b, the height z up by c, in units of s,
// one block; cols is the bar's length in blocks
export interface View {
  s: number;
  ox: number;
  oy: number;
  a: number;
  b: number;
  c: number;
  cols: number;
  dpr?: number;
}
const SHAPE = { a: 0.5, b: 0.32, c: 0.95 };
// room for the shadow under the bar and a little air over it
const PAD = { top: 10, bottom: 28, side: 6 };
// a narrow column gets a shorter bar of the same section, so its blocks stay large enough to read as blocks
const MIN_COLS = 22;
const MAX_COLS = 40;

export const project = (v: View, x: number, y: number, z: number): [number, number] => [
  v.ox + v.s * (x + v.a * y),
  v.oy - v.s * (v.b * y + v.c * z),
];

// the bar that fills a canvas, centred; dpr is the canvas's pixels per CSS pixel, kept for the painter, which puts
// every corner of a block on a whole pixel
export function fitView(w: number, h: number, dpr = 1): View {
  const { a, b, c } = SHAPE;
  const cols = Math.min(MAX_COLS, Math.max(MIN_COLS, 2 * Math.round(w / 52)));
  const wide = Math.max(1, w - 2 * PAD.side);
  const s = Math.max(1, Math.min(wide / (cols + a * DEPTH), (h - PAD.top - PAD.bottom) / (b * DEPTH + c * HEIGHT)));
  return { a, b, c, s, cols, dpr, ox: PAD.side + (wide - s * (cols + a * DEPTH)) / 2, oy: h - PAD.bottom };
}

// the part of the way to the original a zoomed bar shows, in %: the smallest of these the gain fills no more than
// FULL of, so the fill sits well inside the bar and the bar steps up before the fill reaches its end
const SPANS = [25, 50, 100];
const FULL = 0.8;
export const spanOf = (gain: number) => SPANS.find((s) => gain <= FULL * s) ?? 100;

// how many blocks are filled once k kings are cast, k from 0 (none) to n; never fewer than before. span: the part
// of the way to the original the whole bar stands for, in %
export function endsOf(slices: Slice[], bar: Bar, span = 100): number[] {
  const all = bar.order.length;
  const ends = [0];
  for (const s of slices)
    ends.push(Math.max(ends[ends.length - 1], s.genesis ? bar.stub : bar.stub + Math.round(((all - bar.stub) * Math.min(span, Math.max(0, s.gain))) / span)));
  return ends;
}

// a king is poured over the first part of its step and rests for the remainder
const POUR = 0.75;
const ease = (t: number) => 1 - (1 - t) ** 3;
export function castAt(scan: number, ends: number[]): number {
  const n = ends.length - 1;
  if (scan >= n) return ends[n];
  const k = Math.max(0, Math.floor(scan));
  return Math.round(ends[k] + (ends[k + 1] - ends[k]) * ease(Math.min(1, (scan - k) / POUR)));
}

// the king that owns a filled block
export function ownerOf(block: number, ends: number[]): number {
  let k = 0;
  while (k < ends.length - 2 && block >= ends[k + 1]) k++;
  return k;
}

// the block whose face shows under a point, of the blocks from..to - 1: the nearest first, each by the faces no
// other of those blocks covers; -1 where none shows
export function blockUnder(v: View, bar: Bar, px: number, py: number, from: number, to: number): number {
  const [u, w] = [(px - v.ox) / v.s, (v.oy - py) / v.s];
  const there = (x: number, y: number, z: number) => {
    const i = blockAt(bar, x, y, z);
    return i >= from && i < to;
  };
  const within = (p: number, lo: number) => p >= lo && p < lo + 1;
  for (let i = to - 1; i >= from; i--) {
    const [x, y, z] = bar.order[i];
    // on its top face, the plane z + 1
    const yTop = (w - v.c * (z + 1)) / v.b;
    if (!there(x, y, z + 1) && within(yTop, y) && within(u - v.a * yTop, x)) return i;
    // on its front face, the plane y
    if (!there(x, y - 1, z) && within((w - v.b * y) / v.c, z) && within(u - v.a * y, x)) return i;
    // on its end face, the plane x + 1
    const yEnd = (u - x - 1) / v.a;
    if (!there(x + 1, y, z) && within(yEnd, y) && within((w - v.b * yEnd) / v.c, z)) return i;
  }
  return -1;
}

// the place under a point: the king whose block shows there; else, on the empty part of the bar, n (the next king)
// on the blocks just past the filled ones and n + 1 (the original) on the remainder
export function pick(v: View, bar: Bar, px: number, py: number, ends: number[], cast: number): number | null {
  const n = ends.length - 1;
  const filled = blockUnder(v, bar, px, py, 0, cast);
  if (filled >= 0) return ownerOf(filled, ends);
  const empty = blockUnder(v, bar, px, py, cast, bar.order.length);
  if (empty < 0) return null;
  return empty < cast + NEXT ? n : n + 1;
}

// whether a block's top face is a step of the bar's bevel on the side toward the eye, where the light catches
export const frontLedge = (y: number, z: number) => z < HEIGHT - 1 && y < INSET[z + 1];
// a row's first block from the front
export const frontOf = (z: number) => INSET[z];
