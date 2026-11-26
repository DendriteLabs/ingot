// The soft shadows under the king ingot's columns: one blurred sprite per view, stamped under each column.

import { DEPTH, FAR_FIRST, project, type View } from "../../lib/ingot";
import { drawShadow, type Layers } from "./ingotLayers";
import { has, type Column } from "./paintColumn";

// a column's soft shadow, blurred once for the view and stamped under each column
function shadowSprite(v: View, dpr: number) {
  const r = Math.max(4, v.s * 0.7);
  const drop = v.s * 0.35;
  const [x0, x1, y0, y1] = [0, v.s * (1 + v.a * DEPTH), drop - v.s * v.b * DEPTH, drop];
  const pad = 3 * r;
  const [w, h] = [x1 - x0 + 2 * pad, y1 - y0 + 2 * pad];
  const canvas = document.createElement("canvas");
  Object.assign(canvas, { width: Math.ceil(w * dpr), height: Math.ceil(h * dpr) });
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.translate(pad - x0, pad - y0);
  const quad = () => {
    ctx.beginPath();
    ctx.moveTo(0, drop);
    ctx.lineTo(v.s, drop);
    ctx.lineTo(v.s * (1 + v.a * DEPTH), drop - v.s * v.b * DEPTH);
    ctx.lineTo(v.s * v.a * DEPTH, drop - v.s * v.b * DEPTH);
    ctx.closePath();
    ctx.fill();
  };
  if ("filter" in CanvasRenderingContext2D.prototype) {
    ctx.filter = `blur(${r}px)`;
    quad();
  } else {
    // no canvas filters (older Safari): a few faint copies soften the edge
    ctx.globalAlpha = 0.2;
    for (const [dx, dy] of [
      [0, 0],
      [r, 0],
      [-r, 0],
      [0, r],
      [0, -r],
    ]) {
      ctx.save();
      ctx.translate(dx, dy);
      quad();
      ctx.restore();
    }
  }
  return { canvas, x: x0 - pad, y: y0 - pad, w, h };
}
const sprites = new WeakMap<Layers, { key: string; sprite: ReturnType<typeof shadowSprite> }>();

export function paintShadows(
  ctx: CanvasRenderingContext2D,
  v: View,
  layers: Layers,
  cols: Column[],
  p: { w: number; h: number; dpr: number; dark: boolean },
) {
  const lit = cols.filter((c) => FAR_FIRST.some(([y, z]) => has(c, y, z)));
  if (sprites.get(layers)?.key !== layers.key) sprites.set(layers, { key: layers.key, sprite: shadowSprite(v, p.dpr) });
  const { sprite } = sprites.get(layers)!;
  ctx.save();
  ctx.globalAlpha = p.dark ? 0.5 : 0.14;
  drawShadow(ctx, layers, lit.map((c) => `${c.x}:${c.dy.toFixed(3)}`).join(), p.w, p.h, p.dpr, (sh) => {
    // shadows add up where they meet, as one shadow under the whole bar would
    sh.globalCompositeOperation = "lighter";
    for (const c of lit) {
      const [ox, oy] = project(v, c.x, c.dy, 0);
      sh.drawImage(sprite.canvas, ox + sprite.x, oy + sprite.y, sprite.w, sprite.h);
    }
  });
  ctx.restore();
}
