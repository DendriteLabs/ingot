// Pictures the king ingot keeps between frames: the floor, the shadows, and each run of kings that no longer
// changes. A run is painted once and only grows while the scan goes on; everything is dropped when the size,
// the view or the theme changes.

type Paint = (ctx: CanvasRenderingContext2D) => void;

interface Kept {
  from: number;
  to: number;
  canvas: HTMLCanvasElement;
  used: boolean;
}

export interface Layers {
  key: string;
  runs: Kept[];
  spare: HTMLCanvasElement[];
  floor: HTMLCanvasElement | null;
  shadow: { key: string; canvas: HTMLCanvasElement } | null;
}

export const newLayers = (): Layers => ({ key: "", runs: [], spare: [], floor: null, shadow: null });

// a canvas the size of the drawing, at the screen's pixel ratio, painted by `paint` (cleared first unless adding)
function paintInto(canvas: HTMLCanvasElement, w: number, h: number, dpr: number, clear: boolean, paint: Paint) {
  const [cw, ch] = [Math.round(w * dpr), Math.round(h * dpr)];
  if (canvas.width !== cw || canvas.height !== ch) Object.assign(canvas, { width: cw, height: ch });
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (clear) ctx.clearRect(0, 0, w, h);
  paint(ctx);
  return canvas;
}

export function startFrame(l: Layers, key: string) {
  if (l.key !== key) {
    l.spare.push(...l.runs.map((r) => r.canvas));
    if (l.floor) l.spare.push(l.floor);
    if (l.shadow) l.spare.push(l.shadow.canvas);
    Object.assign(l, { key, runs: [], floor: null, shadow: null });
  }
  for (const r of l.runs) r.used = false;
}

export function endFrame(l: Layers) {
  l.spare.push(...l.runs.filter((r) => !r.used).map((r) => r.canvas));
  l.runs = l.runs.filter((r) => r.used);
}

const take = (l: Layers) => l.spare.pop() ?? document.createElement("canvas");

export function drawFloor(ctx: CanvasRenderingContext2D, l: Layers, w: number, h: number, dpr: number, paint: Paint) {
  l.floor ??= paintInto(take(l), w, h, dpr, true, paint);
  ctx.drawImage(l.floor, 0, 0, w, h);
}

// the shadows, repainted only when the kings under them move or a new one comes
export function drawShadow(ctx: CanvasRenderingContext2D, l: Layers, key: string, w: number, h: number, dpr: number, paint: Paint) {
  if (l.shadow?.key !== key) l.shadow = { key, canvas: paintInto(l.shadow?.canvas ?? take(l), w, h, dpr, true, paint) };
  ctx.drawImage(l.shadow.canvas, 0, 0, w, h);
}

// kings from..to - 1 as one picture; paint(ctx, a, b) paints kings a..b - 1 over what is there
export function drawRun(
  ctx: CanvasRenderingContext2D,
  l: Layers,
  run: { from: number; to: number },
  w: number,
  h: number,
  dpr: number,
  paint: (ctx: CanvasRenderingContext2D, from: number, to: number) => void,
) {
  let kept = l.runs.find((r) => !r.used && r.from === run.from && r.to <= run.to);
  if (kept && kept.to < run.to) {
    const from = kept.to;
    paintInto(kept.canvas, w, h, dpr, false, (c) => paint(c, from, run.to));
    kept.to = run.to;
  } else if (!kept) {
    kept = { ...run, canvas: paintInto(take(l), w, h, dpr, true, (c) => paint(c, run.from, run.to)), used: false };
    l.runs.push(kept);
  }
  kept.used = true;
  ctx.drawImage(kept.canvas, 0, 0, w, h);
}
