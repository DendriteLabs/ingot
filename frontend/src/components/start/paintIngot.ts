// Paints the king ingot: the floor, the kings' blocks (raw where just written, their metal once hot), the original
// whole at the end, a pulled-out king's cover, the next king's mould, and the scanner writing. Kings are painted in
// order along the bar, each nearer than the one before; those that no longer change are kept as pictures between
// frames, so a frame repaints only what moves.

import { CELLS, PULL, type Slice, type View } from "../../lib/ingot";
import { GLIDE, headsAt, heatOf, runsOf, settledAt } from "../../lib/scan";
import { drawFloor, drawRun, endFrame, startFrame, type Layers } from "./ingotLayers";
import { RAW, ease, has, paintColumn, type Column } from "./paintColumn";
import { paintFloor, paintGrid, paintHeads, paintMould, paintTrail, rgba } from "./paintScene";
import { paintShadows } from "./paintShadow";

export interface Paint {
  view: View;
  w: number;
  h: number;
  dpr: number;
  slices: Slice[];
  // where the scan stands, and where the mould, the original and the scan's end are
  scan: number;
  places: { mould: number; original: number; end: number };
  // the pointed place (a king, n for the mould, n + 1 for the original) and how far each king is pulled out, 0 to 1
  hover: number | null;
  pulls: Map<number, number>;
  dark: boolean;
  beam: string;
  layers: Layers;
  // the kings' metal: brass in the live round, silver in a closed one, which ends in a closed section, not a mould
  metal: "king" | "silver";
  closed: boolean;
}

export function paintIngot(ctx: CanvasRenderingContext2D, p: Paint) {
  const { view: v, slices, scan, places, layers } = p;
  const n = slices.length;
  startFrame(layers, [p.w, p.h, p.dpr, v.s, v.ox, v.oy, p.dark, p.beam, p.metal, slices.map((s) => s.cells).join(".")].join("|"));
  ctx.clearRect(0, 0, p.w, p.h);
  drawFloor(ctx, layers, p.w, p.h, p.dpr, (c) => paintFloor(c, v, p.w, p.h, p.beam));
  if (!n) return endFrame(layers);
  const raw = RAW[p.dark ? "dark" : "light"];
  const reign = scan >= n ? n - 1 : null;

  // every king the scan has reached, then the original
  const cols: Column[] = [];
  for (let i = 0; i < Math.min(n, Math.ceil(scan)); i++)
    cols.push({
      id: i,
      x: i,
      metal: slices[i].genesis ? "genesis" : p.metal,
      dy: -PULL * ease(p.pulls.get(i) ?? 0),
      bright: i === p.hover || i === reign,
      cells: slices[i].cells,
      heat: (y, z) => heatOf(scan, i, y, z),
    });
  const original: Column = {
    id: n + 1,
    x: places.original,
    metal: "original",
    dy: 0,
    bright: p.hover === n + 1,
    cells: CELLS,
    heat: () => 1,
  };

  paintShadows(ctx, v, layers, [...cols, original], p);
  paintTrail(ctx, v, Math.min(scan, places.end), p.beam);
  if (scan >= n) paintMould(ctx, v, places.mould, p.hover === n ? "#ffbf00" : p.closed ? rgba(p.beam, 0.7) : rgba(p.beam, 0.4), !p.closed);

  const moving = (i: number) => scan < settledAt(i) || (p.pulls.get(i) ?? 0) !== 0 || cols[i].bright;
  for (const run of runsOf(cols.length, moving)) {
    if (run.kept)
      drawRun(ctx, layers, run, p.w, p.h, p.dpr, (c, from, to) => {
        // the run's last king is painted whole: whatever comes after it is painted over it
        for (let i = from; i < to; i++) paintColumn(c, v, cols[i], i + 1 < to ? cols[i + 1] : null, raw, p.dark, p.beam);
      });
    else for (let i = run.from; i < run.to; i++) paintColumn(ctx, v, cols[i], cols[i + 1] ?? null, raw, p.dark, p.beam);
  }
  paintColumn(ctx, v, original, null, raw, p.dark, p.beam);
  endFrame(layers);

  // a king pulled out shows its cover: its empty blocks outlined on its end
  for (const c of cols) {
    const pull = p.pulls.get(c.id) ?? 0;
    if (pull < 0.5 || c.cells >= CELLS) continue;
    paintGrid(ctx, v, c.x + 1, c.dy, {
      alpha: (pull - 0.5) * 2,
      lit: false,
      color: p.dark ? "#f3f2ee" : "#1b1917",
      show: (y, z) => !has(c, y, z),
    });
  }

  // the scanner: its grid glides into each king's place and its heads write; after the last king it glides on and fades
  if (scan < places.end) {
    const writing = scan < n ? Math.floor(scan) : null;
    const step = writing == null ? 0 : scan - writing;
    const x = writing == null ? n + ((scan - n) / (places.end - n)) * (places.original - n) : writing + ease(Math.min(1, step / GLIDE));
    const alpha = writing == null ? 1 - (scan - n) / (places.end - n) : Math.min(1, scan * 4);
    paintGrid(ctx, v, x, 0, { alpha, lit: true, color: p.beam });
    if (writing != null) paintHeads(ctx, v, x, headsAt(step), p.dark ? "#ffffff" : p.beam);
  }
}
