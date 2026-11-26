import { useRef } from "react";
import model from "../../content/model.json";
import start from "../../content/start.json";
import { useCanvas } from "../../hooks/useCanvas";
import { useReducedMotion } from "../../hooks/useReducedMotion";
import { BLOCK, ternary, weights } from "../../lib/quant";
import { colors } from "../../lib/theme";
import { paintQuant } from "./paintQuant";

// the steps of one loop, in ms
const STEPS = { precise: 1400, scan: 3400, shrink: 1500, hold: 2400, fade: 500 };
const LOOP = Object.values(STEPS).reduce((a, b) => a + b, 0);
const FROM_GB = model.sizes[0].gb;
const TO_GB = model.sizes.at(-1)!.gb;
const SHRUNK = Math.sqrt(TO_GB / FROM_GB);
const fig = start.cast.fig;

const ease = (x: number) => {
  const t = Math.min(1, Math.max(0, x));
  return t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
};

// one loop as numbers: how far the scan has gone, how small the layer is, how visible
function frameAt(e: number, cols: number) {
  const shrinkFrom = STEPS.precise + STEPS.scan;
  const fadeFrom = LOOP - STEPS.fade;
  const scan = Math.min(1, Math.max(0, (e - STEPS.precise) / STEPS.scan)) * (cols + 3);
  const shrink = ease((e - shrinkFrom) / STEPS.shrink);
  const alpha = e < 300 ? e / 300 : e > fadeFrom ? 1 - (e - fadeFrom) / STEPS.fade : 1;
  return { scan, scale: 1 - (1 - SHRUNK) * shrink, alpha, gb: FROM_GB - (FROM_GB - TO_GB) * shrink };
}

// the grid for a width: smaller cells and fewer rows on a phone
const gridFor = (width: number) => {
  const cell = width < 520 ? 12 : 16;
  return { cell, cols: Math.max(BLOCK, Math.floor((width - 24) / cell / BLOCK) * BLOCK), rows: width < 520 ? 9 : 11 };
};

// full-precision weights snap to −1, 0 or +1, a block at a time, and the file shrinks with them
export function QuantCast() {
  const still = useReducedMotion();
  const phase = useRef<HTMLSpanElement>(null);
  const size = useRef<HTMLSpanElement>(null);
  const layer = useRef({ w: [] as number[][], t: [] as number[][], cell: 16, t0: 0 });

  const { box, canvas } = useCanvas({
    threshold: 0.25,
    heightFor: (width) => {
      const g = gridFor(width);
      return g.rows * g.cell + 40;
    },
    onResize: (width) => {
      const g = gridFor(width);
      const w = weights(g.cols, g.rows);
      layer.current = { ...layer.current, w, t: w.map((row) => ternary(row).t), cell: g.cell };
    },
    // the loop starts over each time it comes into view
    onShow: () => {
      layer.current.t0 = performance.now();
    },
    draw: ({ ctx, w, h, now }) => {
      const { w: wts, t, cell, t0 } = layer.current;
      const cols = wts[0]?.length ?? 0;
      const f = still ? { scan: cols + 3, scale: 1, alpha: 1, gb: TO_GB } : frameAt((now - t0) % LOOP, cols);
      const c = colors();
      const ink = { pos: c.accent, neg: c.fg, zero: c.muted, rule: c.lineStrong };
      paintQuant(ctx, { w: wts, t, scan: f.scan, scale: f.scale, time: still ? 0 : now, alpha: f.alpha }, ink, w, h, cell);
      if (phase.current) phase.current.textContent = f.scan > cols ? fig.after : fig.before;
      if (size.current) size.current.textContent = `${f.gb.toFixed(2)} GB`;
      return !still;
    },
  });

  return (
    <figure className="quant" aria-label={fig.aria}>
      <div className="quant-head">
        <span className="label" ref={phase}>
          {fig.before}
        </span>
        <span className="quant-size num" ref={size} aria-hidden="true">
          {FROM_GB.toFixed(2)} GB
        </span>
      </div>
      <div className="quant-box" ref={box}>
        <canvas ref={canvas} aria-hidden="true" />
      </div>
      <figcaption className="quant-key">
        {(["pos", "zero", "neg", "blk"] as const).map((k, i) => (
          <span key={k}>
            <i className={k} />
            {fig.legend[i]}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}
