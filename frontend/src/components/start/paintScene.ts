// The stage around the king ingot: the floor under it, the light along its foot, the scanner's grid and heads,
// a pulled-out king's cover and the next king's mould.

import { DEPTH, HEIGHT, PULL, SECTION, profile, project, type View } from "../../lib/ingot";

export type Point = [number, number, number];

// "#9fe8ff" and an alpha as rgba()
export const rgba = (hex: string, alpha: number) => {
  const n = parseInt(hex.replace("#", ""), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
};

// a polygon added to the current path
export function face(ctx: CanvasRenderingContext2D, v: View, pts: readonly Point[]) {
  pts.forEach(([x, y, z], k) => {
    const [sx, sy] = project(v, x, y, z);
    if (k) ctx.lineTo(sx, sy);
    else ctx.moveTo(sx, sy);
  });
  ctx.closePath();
}

export function shape(ctx: CanvasRenderingContext2D, v: View, pts: readonly Point[]) {
  ctx.beginPath();
  face(ctx, v, pts);
}

const line = (ctx: CanvasRenderingContext2D, v: View, from: Point, to: Point) => {
  ctx.moveTo(...project(v, ...from));
  ctx.lineTo(...project(v, ...to));
};

// a faint grid on the floor from one edge of the canvas to the other, fading out toward both; painted first,
// so the fade touches nothing else
export function paintFloor(ctx: CanvasRenderingContext2D, v: View, w: number, h: number, beam: string) {
  const x0 = Math.floor(-v.ox / v.s - v.a * (DEPTH + 4)) - 2;
  const x1 = Math.ceil((w - v.ox) / v.s + v.a * (PULL + 4)) + 2;
  const [y0, y1] = [-PULL - 3, DEPTH + 3];
  ctx.save();
  ctx.strokeStyle = rgba(beam, 0.07);
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = x0 - (x0 % 2); x <= x1; x += 2) line(ctx, v, [x, y0, 0], [x, y1, 0]);
  for (let y = y0; y <= y1; y += 2) line(ctx, v, [x0, y, 0], [x1, y, 0]);
  ctx.stroke();
  const fade = ctx.createLinearGradient(0, 0, w, 0);
  fade.addColorStop(0, "rgba(0,0,0,0)");
  fade.addColorStop(0.18, "#000");
  fade.addColorStop(0.82, "#000");
  fade.addColorStop(1, "rgba(0,0,0,0)");
  ctx.globalCompositeOperation = "destination-in";
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, w, h);
  ctx.restore();
}

// a light along the bar's foot, front and back, as far as the scan has come
export function paintTrail(ctx: CanvasRenderingContext2D, v: View, to: number, beam: string) {
  ctx.save();
  ctx.shadowColor = beam;
  ctx.shadowBlur = 12;
  ctx.lineWidth = Math.max(1.2, v.s * 0.07);
  for (const y of [0, DEPTH]) {
    const [a1, b1] = project(v, 0, y, 0);
    const [a2, b2] = project(v, to, y, 0);
    const g = ctx.createLinearGradient(a1, b1, a2, b2);
    g.addColorStop(0, rgba(beam, 0));
    g.addColorStop(1, rgba(beam, y ? 0.35 : 0.8));
    ctx.strokeStyle = g;
    ctx.beginPath();
    ctx.moveTo(a1, b1);
    ctx.lineTo(a2, b2);
    ctx.stroke();
  }
  ctx.restore();
}

// the section's squares on the plane at x, moved toward the eye by dy: all of them lit (the scanner),
// or those `show` picks, dashed (a pulled-out king's empty blocks)
export function paintGrid(
  ctx: CanvasRenderingContext2D,
  v: View,
  x: number,
  dy: number,
  look: { alpha: number; lit: boolean; color: string; show?: (y: number, z: number) => boolean },
) {
  ctx.save();
  ctx.globalAlpha = look.alpha;
  ctx.lineWidth = Math.max(0.75, v.s * (look.lit ? 0.04 : 0.03));
  if (look.lit) {
    ctx.shadowColor = look.color;
    ctx.shadowBlur = 10;
  } else ctx.setLineDash([Math.max(1.5, v.s * 0.1), Math.max(1.5, v.s * 0.1)]);
  ctx.strokeStyle = rgba(look.color, look.lit ? 0.75 : 0.5);
  ctx.fillStyle = rgba(look.color, 0.05);
  // one path for all the squares, so the glow is blurred once a frame, not once a square
  ctx.beginPath();
  for (const [y, z] of SECTION) {
    if (look.show && !look.show(y, z)) continue;
    face(ctx, v, [
      [x, y + dy, z],
      [x, y + 1 + dy, z],
      [x, y + 1 + dy, z + 1],
      [x, y + dy, z + 1],
    ]);
  }
  if (look.lit) ctx.fill();
  ctx.stroke();
  ctx.restore();
}

// the write heads: a bright square each on the scanner's plane
export function paintHeads(ctx: CanvasRenderingContext2D, v: View, x: number, heads: { y: number; z: number }[], glow: string) {
  ctx.save();
  ctx.shadowColor = glow;
  ctx.shadowBlur = 18;
  ctx.fillStyle = glow;
  for (const { y, z } of heads) {
    shape(ctx, v, [
      [x, y - 0.5, z + 0.1],
      [x, y + 0.5, z + 0.1],
      [x, y + 0.5, z + 0.9],
      [x, y - 0.5, z + 0.9],
    ]);
    ctx.fill();
  }
  ctx.restore();
}

// the next king's mould: the section's outline at both ends, dashed; solid where a closed round ended
export function paintMould(ctx: CanvasRenderingContext2D, v: View, x: number, color: string, dashed = true) {
  const rows = Array.from({ length: HEIGHT }, (_, z) => profile(z));
  const outline: [number, number][] = [
    ...rows.flatMap(([from], z) => [[from, z] as [number, number], [from, z + 1] as [number, number]]),
    ...rows
      .map(([, to], z) => [[to, z + 1] as [number, number], [to, z] as [number, number]])
      .reverse()
      .flat(),
  ];
  ctx.save();
  if (dashed) ctx.setLineDash([Math.max(2, v.s * 0.14), Math.max(2, v.s * 0.14)]);
  ctx.lineWidth = Math.max(1, v.s * 0.045);
  ctx.strokeStyle = color;
  for (const at of [x, x + 1]) {
    shape(
      ctx,
      v,
      outline.map(([y, z]) => [at, y, z]),
    );
    ctx.stroke();
  }
  ctx.restore();
}
