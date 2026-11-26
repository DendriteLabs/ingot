// One column of the king ingot, block by block: raw where just written, its metal once hot.

import { FAR_FIRST, hash, holds, type View } from "../../lib/ingot";
import { rgba, shape, type Point } from "./paintScene";

export type Rgb = [number, number, number];
export type Metal = "genesis" | "king" | "silver" | "original";

// slate for genesis, brass for the kings, a cool steel for the original; a raw block before it heats
const METALS: Record<Metal, { top: Rgb; front: Rgb; end: Rgb }> = {
  genesis: { top: [140, 135, 126], front: [107, 103, 95], end: [87, 83, 75] },
  king: { top: [255, 214, 92], front: [240, 176, 0], end: [196, 140, 0] },
  // a closed round's kings
  silver: { top: [226, 226, 222], front: [186, 186, 181], end: [150, 150, 146] },
  original: { top: [178, 196, 214], front: [128, 150, 174], end: [96, 116, 140] },
};
export const RAW: Record<"dark" | "light", Rgb> = { dark: [62, 66, 72], light: [160, 166, 174] };

const mix = (a: Rgb, b: Rgb, h: number, k: number) =>
  `rgb(${a.map((v, j) => Math.round(Math.min(255, (v + (b[j] - v) * h) * k))).join(",")})`;
export const ease = (t: number) => 1 - (1 - t) ** 3;

export interface Column {
  id: number;
  x: number;
  metal: Metal;
  dy: number;
  bright: boolean;
  cells: number;
  // how hot the block at (y, z) is, null while unwritten
  heat: (y: number, z: number) => number | null;
}

export const has = (c: Column, y: number, z: number) => holds(c.cells, y, z) && c.heat(y, z) != null;

// one column far blocks first; an end face is left out only where the next column, flush against it, has a block
export function paintColumn(ctx: CanvasRenderingContext2D, v: View, c: Column, next: Column | null, raw: Rgb, dark: boolean, beam: string) {
  const m = METALS[c.metal];
  const joined = next != null && next.x === c.x + 1 && Math.abs(next.dy - c.dy) < 1e-6;
  const lw = Math.max(0.5, v.s * 0.035);
  const x = c.x;
  ctx.lineJoin = "round";
  for (const [cy, z] of FAR_FIRST) {
    if (!holds(c.cells, cy, z)) continue;
    const heat = c.heat(cy, z);
    if (heat == null) continue;
    const y = cy + c.dy;
    const shine = 1 + (hash(cy, z, c.id) - 0.5) * 0.08 + (c.bright ? 0.12 : 0);
    // a raw block's edges glow until it heats through
    ctx.strokeStyle = heat < 1 ? rgba(beam, 0.25 + 0.6 * (1 - heat)) : dark ? "rgba(0,0,0,0.35)" : "rgba(27,25,23,0.16)";
    ctx.lineWidth = heat < 1 ? lw * 1.6 : lw;
    const face = (pts: Point[], color: Rgb) => {
      shape(ctx, v, pts);
      ctx.fillStyle = mix(raw, color, heat, shine);
      ctx.fill();
      ctx.stroke();
    };
    if (!has(c, cy, z + 1))
      face(
        [
          [x, y, z + 1],
          [x + 1, y, z + 1],
          [x + 1, y + 1, z + 1],
          [x, y + 1, z + 1],
        ],
        m.top,
      );
    if (!has(c, cy - 1, z))
      face(
        [
          [x, y, z],
          [x + 1, y, z],
          [x + 1, y, z + 1],
          [x, y, z + 1],
        ],
        m.front,
      );
    if (!joined || !has(next, cy, z))
      face(
        [
          [x + 1, y, z],
          [x + 1, y + 1, z],
          [x + 1, y + 1, z + 1],
          [x + 1, y, z + 1],
        ],
        m.end,
      );
  }
}
