// Paints the compression figure: full-precision weights snap to −1, 0 or +1 behind a scan line, then the layer shrinks.

import { BLOCK } from "../../lib/quant";

export interface Ink {
  pos: string;
  neg: string;
  zero: string;
  rule: string;
}

export interface QuantFrame {
  w: number[][];
  t: number[][];
  // where the scan line is, in columns; cells left of it are ternary
  scan: number;
  // 1 at full size, smaller as the file shrinks
  scale: number;
  time: number;
  alpha: number;
}

const ease = (x: number) => 1 - (1 - Math.min(1, Math.max(0, x))) ** 3;

// dpr: the canvas's pixels per CSS pixel; the grid's corner is put on a whole pixel, so its cells are sharp at any ratio
export function paintQuant(ctx: CanvasRenderingContext2D, f: QuantFrame, ink: Ink, width: number, height: number, cell: number, dpr = 1) {
  ctx.clearRect(0, 0, width, height);
  const rows = f.w.length;
  const cols = f.w[0]?.length ?? 0;
  const gw = cols * cell;
  const gh = rows * cell;
  const k = f.scale;
  const ox = Math.round(((width - gw * k) / 2) * dpr) / dpr;
  const oy = Math.round(((height - gh * k) / 2) * dpr) / dpr;
  ctx.save();
  ctx.globalAlpha = f.alpha;
  ctx.translate(ox, oy);
  ctx.scale(k, k);

  // block edges, faint
  ctx.fillStyle = ink.rule;
  for (let c = BLOCK; c < cols; c += BLOCK) ctx.fillRect(c * cell - 0.5 / k, -cell * 0.3, 1 / k, gh + cell * 0.6);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const w = f.w[r][c] * (1 + 0.06 * Math.sin(f.time / 260 + r * 1.7 + c * 0.9));
      // 0 before the scan line reaches the cell, 1 a moment after
      const snap = ease((f.scan - c) / 2.5);
      const q = f.t[r][c];
      const before = 0.2 + 0.72 * Math.abs(w);
      const after = q === 0 ? 0.16 : 0.82;
      const size = cell * (before + (after - before) * snap);
      const sign = snap > 0.5 ? q : Math.sign(w);
      ctx.fillStyle = sign > 0 ? ink.pos : sign < 0 ? ink.neg : ink.zero;
      ctx.globalAlpha = f.alpha * (snap > 0.5 ? (q === 0 ? 0.7 : 1) : 0.25 + 0.75 * Math.abs(w));
      const x = c * cell + (cell - size) / 2;
      const y = r * cell + (cell - size) / 2;
      if (q === 0 && snap > 0.5) {
        ctx.beginPath();
        ctx.arc(c * cell + cell / 2, r * cell + cell / 2, size / 2, 0, Math.PI * 2);
        ctx.fill();
      } else ctx.fillRect(x, y, size, size);
    }
  }

  // the scan line, with a soft glow behind it
  if (f.scan > 0 && f.scan < cols + 2) {
    const x = f.scan * cell;
    ctx.globalAlpha = f.alpha;
    const g = ctx.createLinearGradient(x - cell * 4, 0, x, 0);
    g.addColorStop(0, "rgba(255,191,0,0)");
    g.addColorStop(1, "rgba(255,191,0,0.28)");
    ctx.fillStyle = g;
    ctx.fillRect(x - cell * 4, -cell * 0.5, cell * 4, gh + cell);
    ctx.fillStyle = "#ffbf00";
    ctx.fillRect(x - 1, -cell * 0.6, 2, gh + cell * 1.2);
  }
  ctx.restore();
}
