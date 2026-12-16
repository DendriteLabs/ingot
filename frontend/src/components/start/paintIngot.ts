// Paints the king ingot block by block: the original as the whole bar in faint steel, the filled blocks in their
// metal (slate for the genesis, then the kings', each king a shade apart from the next), a pointed king's blocks lit
// and raised a little, the blocks just poured still hot, the next king's blocks in the scanner's light, and a
// light that crosses the metal now and then. Blocks that no longer change are kept as a picture between frames, so
// a frame repaints only what moves.

import { DEPTH, HEIGHT, NEXT, blockAt, frontLedge, frontOf, project, type Bar, type Slice, type View } from "../../lib/ingot";

type Rgb = [number, number, number];
export type Metal = "king" | "silver";
type FaceName = "top" | "front" | "end";

// each metal's three faces under one light from above and the front
const TONES: Record<Metal | "genesis", Record<FaceName, Rgb>> = {
  king: { top: [255, 205, 62], front: [230, 164, 0], end: [170, 118, 0] },
  // a closed round's kings, and in a live bar the kings of a closed dataset chapter
  silver: { top: [224, 224, 220], front: [176, 176, 171], end: [126, 126, 122] },
  genesis: { top: [138, 133, 124], front: [102, 98, 90], end: [76, 72, 66] },
};
// the original's steel, as the legend has it
const STEEL: Rgb = [128, 150, 174];
const HOT: Rgb = [255, 244, 214];
// how many of the newest blocks are still hot while the bar is poured
const HOT_BLOCKS = 90;

export const rgba = (hex: string, alpha: number) => {
  const n = parseInt(hex.replace("#", ""), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
};

// a fixed number in [0, 1) for a block, the same on every load
const hash = (a: number, b: number, c: number) => {
  let h = (a * 668265263 + b * 1274126177 + c * 374761393) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};

interface Look {
  // a block's metal, how much lighter it is than its tone (a king's shade, the pointed king), and how far it is
  // raised, in blocks
  tone: (i: number) => { faces: Record<FaceName, Rgb>; lift: number; rise: number };
  // 0 to 1 toward white-hot; null for cold
  heat?: (i: number) => number;
  edge: string;
}

// a block's faces; a raised block is passed with its z raised
const FACES: Record<FaceName, (x: number, y: number, z: number) => [number, number, number][]> = {
  top: (x, y, z) => [
    [x, y, z + 1],
    [x + 1, y, z + 1],
    [x + 1, y + 1, z + 1],
    [x, y + 1, z + 1],
  ],
  front: (x, y, z) => [
    [x, y, z],
    [x + 1, y, z],
    [x + 1, y, z + 1],
    [x, y, z + 1],
  ],
  end: (x, y, z) => [
    [x + 1, y, z],
    [x + 1, y + 1, z],
    [x + 1, y + 1, z + 1],
    [x + 1, y, z + 1],
  ],
};

// a face's outline with every corner on a whole pixel of the canvas: faces share their corners, so at a fractional
// pixel ratio neighbours still meet exactly and no hairline of the ground shows between them
function trace(ctx: CanvasRenderingContext2D, v: View, pts: [number, number, number][]) {
  const k = v.dpr ?? 1;
  ctx.beginPath();
  pts.forEach((p, i) => {
    const [x, y] = project(v, ...p);
    if (i) ctx.lineTo(Math.round(x * k) / k, Math.round(y * k) / k);
    else ctx.moveTo(Math.round(x * k) / k, Math.round(y * k) / k);
  });
  ctx.closePath();
}

// blocks from..to - 1 in order, far to near; of each only the faces no block under `visible` covers. A block raised
// more or less than its neighbour no longer covers that neighbour's face, nor is covered by it: both are painted, and
// the nearer one, painted later, hides what it should
function paintBlocks(ctx: CanvasRenderingContext2D, v: View, bar: Bar, from: number, to: number, visible: number, look: Look) {
  let rise = 0;
  const open = (x: number, y: number, z: number) => {
    const i = blockAt(bar, x, y, z);
    return i < 0 || i >= visible || look.tone(i).rise !== rise;
  };
  ctx.lineJoin = "round";
  ctx.lineWidth = Math.max(0.5, v.s * 0.035);
  ctx.strokeStyle = look.edge;
  for (let i = from; i < to; i++) {
    const [x, y, z] = bar.order[i];
    const { faces, lift, rise: up } = look.tone(i);
    rise = up;
    const heat = look.heat?.(i) ?? 0;
    const grain = 1 + lift + (hash(x, y, z) - 0.5) * 0.05;
    const fill = (name: FaceName, k: number) => {
      const c = faces[name];
      trace(ctx, v, FACES[name](x, y, z + up));
      ctx.fillStyle = `rgb(${c.map((ch, j) => Math.round(Math.min(255, (ch + (HOT[j] - ch) * heat) * (heat ? 1 : k * grain)))).join(",")})`;
      ctx.fill();
      ctx.stroke();
    };
    // an end is darker toward the foot, a front lighter toward the top, and a bevel's step catches the light
    if (open(x + 1, y, z)) fill("end", 0.88 + 0.12 * (z / (bar.height - 1)));
    if (open(x, y - 1, z)) fill("front", 0.84 + 0.16 * (z / (bar.height - 1)));
    if (open(x, y, z + 1)) fill("top", frontLedge(y, z) ? 1.07 : 0.97 + 0.05 * (y / bar.depth));
  }
}

export function paintModel(
  ctx: CanvasRenderingContext2D, view: View, bar: Bar, metal: Metal, at: number | null, motion: boolean, progress = 1,
) {
  const tones = Array.from({ length: bar.cols }, (_, x) => {
    const light = at == null ? 0 : Math.max(0, 1 - Math.abs(x - at) / 2.5);
    const edge = progress * (bar.cols + 2) - x;
    const faces = edge >= 1 ? TONES[metal] : TONES.silver;
    const shine = Math.max(0, 1 - Math.abs(edge - 1) / 1.6);
    return { faces, lift: light * .3 + shine * .18, rise: motion ? light ** 2 * .42 : 0 };
  });
  paintBlocks(ctx, view, bar, 0, bar.order.length, bar.order.length, {
    tone: (i) => tones[bar.order[i][0]],
    edge: "rgba(25,20,10,.37)",
  });
}

// the pictures kept between frames: the original, and the filled blocks that are cold; dropped when the size, the
// theme or the kings change, the filled blocks also while a king rises or sinks
export interface Layers {
  key: string;
  castKey: string;
  ghost: HTMLCanvasElement | null;
  cast: HTMLCanvasElement | null;
  // how many blocks the cast picture holds
  held: number;
}
export const newLayers = (): Layers => ({ key: "", castKey: "", ghost: null, cast: null, held: 0 });

function layer(canvas: HTMLCanvasElement | null, w: number, h: number, dpr: number, clear: boolean) {
  const el = canvas ?? document.createElement("canvas");
  const [cw, ch] = [Math.round(w * dpr), Math.round(h * dpr)];
  if (el.width !== cw || el.height !== ch) Object.assign(el, { width: cw, height: ch });
  const ctx = el.getContext("2d")!;
  if (clear) {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
  }
  // the same scale as the canvas it is drawn onto: its whole pixels over its CSS size
  ctx.setTransform(cw / w, 0, 0, ch / h, 0, 0);
  return { el, ctx };
}

export interface Paint {
  view: View;
  bar: Bar;
  w: number;
  h: number;
  dpr: number;
  slices: Slice[];
  // how many blocks are filled after each king, and how many are now
  ends: number[];
  cast: number;
  pouring: boolean;
  // the pointed place: a king, n for the next king, n + 1 for the original
  hover: number | null;
  // how far each king is lit and raised, 0 to 1, and a full rise in pixels (none with less motion)
  lifts: Map<number, number>;
  risePx: number;
  dark: boolean;
  beam: string;
  metal: Metal;
  // a closed round has no next king
  closed: boolean;
  // where the crossing light is, in bar lengths from −0.2 to 1.2; null when it is not on the bar
  light: number | null;
  layers: Layers;
}

export function paintIngot(ctx: CanvasRenderingContext2D, p: Paint) {
  const { view: v, bar, slices, ends, cast, layers: l } = p;
  const n = slices.length;
  const all = bar.order.length;
  const key = [p.w, p.h, p.dpr, v.s, v.cols, p.dark, p.metal, p.hover === n + 1, ends.join(".")].join("|");
  if (l.key !== key) Object.assign(l, { key, ghost: null, castKey: "" });
  const castKey = [...p.lifts].map(([k, t]) => `${k}:${t.toFixed(3)}`).join(",") + "|" + key;
  if (l.castKey !== castKey) Object.assign(l, { castKey, held: 0, cast: l.cast && layer(l.cast, p.w, p.h, p.dpr, true).el });

  // the original: the whole bar, fuller when pointed at
  if (!l.ghost) {
    const g = layer(l.ghost, p.w, p.h, p.dpr, true);
    const pointed = p.hover === n + 1;
    const steel = `rgba(${STEEL.join(",")},${pointed ? 0.22 : p.dark ? 0.07 : 0.1})`;
    g.ctx.lineWidth = 1;
    g.ctx.strokeStyle = `rgba(${STEEL.join(",")},${pointed ? 0.6 : p.dark ? 0.26 : 0.4})`;
    g.ctx.fillStyle = steel;
    for (let i = 0; i < all; i++) {
      const [x, y, z] = bar.order[i];
      for (const [name, dx, dy, dz] of [
        ["end", 1, 0, 0],
        ["front", 0, -1, 0],
        ["top", 0, 0, 1],
      ] as const) {
        if (blockAt(bar, x + dx, y + dy, z + dz) >= 0) continue;
        trace(g.ctx, v, FACES[name](x, y, z));
        g.ctx.fill();
        g.ctx.stroke();
      }
    }
    l.ghost = g.el;
  }
  ctx.drawImage(l.ghost, 0, 0, p.w, p.h);
  if (!n || cast <= 0) return;

  // the shadow the filled blocks stand on
  const reach = bar.order[cast - 1][0] + 1;
  ctx.save();
  ctx.shadowColor = p.dark ? "rgba(0,0,0,0.75)" : "rgba(27,25,23,0.32)";
  // a shadow is measured in the canvas's pixels, whatever the transform
  ctx.shadowBlur = v.s * 1.1 * p.dpr;
  ctx.shadowOffsetY = v.s * 0.4 * p.dpr;
  ctx.fillStyle = p.dark ? "#0c0b0a" : "#8f8b82";
  trace(ctx, v, [
    [0, 0, 0],
    [reach, 0, 0],
    [reach, DEPTH, 0],
    [0, DEPTH, 0],
  ]);
  ctx.fill();
  ctx.restore();

  const edge = p.dark ? "rgba(0,0,0,0.3)" : "rgba(64,42,0,0.28)";
  // each king's look, worked out once: neighbouring kings a shade apart, so each king's blocks can be told; a
  // pointed king lit and raised, eased in and out
  const full = p.risePx / (v.s * v.c);
  const looks = slices.map((s, k) => {
    const t = p.lifts.get(k) ?? 0;
    const eased = t * t * (3 - 2 * t);
    return { faces: TONES[s.genesis ? "genesis" : s.era ? "silver" : p.metal], lift: (k % 2 ? 0.035 : -0.02) + 0.3 * eased, rise: full * eased };
  });
  const owners = new Int16Array(cast);
  for (let i = 0, k = 0; i < cast; i++) {
    while (k < n - 1 && i >= ends[k + 1]) k++;
    owners[i] = k;
  }
  const tone = (i: number) => looks[owners[i]];

  // the cold blocks, kept: painted once, added to as the pour goes on, started again when the scan goes back
  const cold = p.pouring ? Math.max(0, cast - HOT_BLOCKS) : cast;
  if (!l.cast || cold < l.held) {
    l.cast = layer(l.cast, p.w, p.h, p.dpr, true).el;
    l.held = 0;
  }
  if (cold > l.held) {
    paintBlocks(layer(l.cast, p.w, p.h, p.dpr, false).ctx, v, bar, l.held, cold, cold, { tone, edge });
    l.held = cold;
  }
  ctx.drawImage(l.cast, 0, 0, p.w, p.h);
  // the blocks just poured, cooling from the front back
  if (cast > cold)
    paintBlocks(ctx, v, bar, cold, cast, cast, { tone, edge: rgba("#fff4d6", 0.5), heat: (i) => Math.max(0, 1 - (cast - i) / HOT_BLOCKS) ** 0.7 });

  // the next king: the blocks just past the filled ones, in the scanner's light
  if (!p.pouring && !p.closed && cast < all) {
    const to = Math.min(all, cast + NEXT);
    const pointed = p.hover === n;
    ctx.lineWidth = 1;
    ctx.strokeStyle = rgba(p.beam, pointed ? 1 : 0.7);
    ctx.fillStyle = rgba(p.beam, pointed ? 0.34 : 0.14);
    for (let i = cast; i < to; i++) {
      const [x, y, z] = bar.order[i];
      for (const [name, dx, dy, dz] of [
        ["end", 1, 0, 0],
        ["front", 0, -1, 0],
        ["top", 0, 0, 1],
      ] as const) {
        const next = blockAt(bar, x + dx, y + dy, z + dz);
        if (next >= 0 && next < to) continue;
        trace(ctx, v, FACES[name](x, y, z));
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  // the crossing light: on the faces nothing stands in front of (the top face, the front, the bevel's steps toward
  // the eye), brightest at its middle
  if (p.light != null) {
    const at = p.light * v.cols;
    const half = Math.max(2.5, v.cols * 0.09);
    const lit = (x: number, y: number, z: number, name: FaceName, shine: number, lean: number) => {
      const i = blockAt(bar, x, y, z);
      if (i < 0 || i >= cast) return;
      const k = 1 - Math.abs(x + 0.5 - at - lean) / half;
      if (k <= 0) return;
      trace(ctx, v, FACES[name](x, y, z + tone(i).rise));
      ctx.fillStyle = `rgba(255,255,255,${(shine * k * k).toFixed(3)})`;
      ctx.fill();
    };
    for (let x = Math.max(0, Math.floor(at - half - 3)); x <= Math.min(v.cols - 1, Math.ceil(at + half + 3)); x++) {
      for (let z = 0; z < HEIGHT; z++) {
        const y0 = frontOf(z);
        lit(x, y0, z, "front", 0.26, 0.3 * z - 1);
        if (z === HEIGHT - 1) for (let y = y0; y < DEPTH - y0; y++) lit(x, y, z, "top", 0.5, 1 + 0.35 * (y - y0));
        else if (frontLedge(y0, z)) lit(x, y0, z, "top", 0.6, 0.3 * z);
      }
    }
  }
}
