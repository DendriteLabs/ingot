import { useMemo, useRef, useState } from "react";
import uPlot from "uplot";
import page from "../../content/page.json";
import { useTheme } from "../../hooks/useTheme";
import { fill } from "../../lib/text";
import type { RegistrationPoint } from "../../types/feed";
import { Figure } from "../ui/Figure";
import { FONT, axes, colors, cursor, tzDate } from "./style";
import { UPlot } from "./UPlot";

const hhmm = (t: number) =>
  new Date(t * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" });

// the day's registration cost: its low and high as dotted lines named left of the plot, the cost now marked in brass at
// the end, the time at the start, middle and end; the head reads the cost now, or at the pointer
export function RegistrationChart({ points }: { points: RegistrationPoint[] }) {
  const { theme } = useTheme();
  const [idx, setIdx] = useState<number | null>(null);
  const data = useMemo<uPlot.AlignedData>(() => [points.map((p) => p[0]), points.map((p) => p[2])], [points]);
  const taos = points.map((q) => q[2]);
  const lo = Math.min(...taos);
  const hi = Math.max(...taos);
  const mid = [...taos].sort((a, b) => a - b)[Math.floor(taos.length / 2)] ?? lo;
  const drawn = useRef({ lo, hi, mid });
  drawn.current = { lo, hi, mid };
  const options = useMemo<Omit<uPlot.Options, "width" | "height">>(() => {
    const c = colors();
    void theme;
    const t0 = points[0]?.[0] ?? 0;
    const t1 = points.at(-1)?.[0] ?? 0;
    // the fill as strong under the line as the lineage's is under its own (about a fifth, the theme's accent-fade
    // part way down): this line mostly runs low, so the strength is set at its typical height, not at the plot's top
    const underLine = (color: string) => (u: uPlot) => {
      const { top, height } = u.bbox;
      const at = Math.min(0.95, Math.max(0.05, (u.valToPos(drawn.current.mid, "y", true) - top) / height));
      const g = u.ctx.createLinearGradient(0, top, 0, top + height);
      g.addColorStop(0, `${color}4d`);
      g.addColorStop(at, `${color}33`);
      g.addColorStop(1, `${color}00`);
      return g;
    };
    const pad = (span: number, top: number) => Math.max(span * 0.1, top * 0.02);
    const [x] = axes(c, (v) => v.toFixed(3), 0);
    // the times sit right under the plot, as the lineage's do
    const near = { ...x, size: 22, gap: 4 };
    return {
      tzDate,
      cursor,
      legend: { show: false },
      // uPlot snaps each point to a whole pixel, which turns the slow decays between registrations into stairs; drawn
      // unsnapped the line runs smooth, as the old SVG chart's did
      pxAlign: 0,
      // room left for the low and high, right for the last time label
      padding: [8, 24, 0, 56],
      scales: {
        x: { time: true, range: () => [t0, t1] },
        y: {
          // little room under the day's low, so the line and its times sit close together
          range: () => [
            drawn.current.lo - pad(drawn.current.hi - drawn.current.lo, drawn.current.hi) / 3,
            drawn.current.hi + pad(drawn.current.hi - drawn.current.lo, drawn.current.hi),
          ],
        },
      },
      axes: [
        { ...near, splits: () => [t0, (t0 + t1) / 2, t1], values: (_u, ticks) => ticks.map(hhmm) },
        { show: false },
      ],
      series: [{}, { label: "TAO", stroke: c.fg2, width: 1.5, fill: underLine(c.fg2), points: { show: false } }],
      hooks: {
        draw: [
          (u) => {
            const { ctx, bbox } = u;
            const px = u.ctx.canvas.width / u.width || 1;
            ctx.save();
            ctx.font = FONT.replace(/^(\d+)px/, (_, n: string) => `${Number(n) * px}px`);
            ctx.strokeStyle = c.muted;
            ctx.fillStyle = c.muted;
            ctx.lineWidth = px;
            ctx.setLineDash([2 * px, 4 * px]);
            ctx.textBaseline = "middle";
            ctx.textAlign = "right";
            for (const v of [drawn.current.lo, drawn.current.hi]) {
              const y = Math.round(u.valToPos(v, "y", true)) + px / 2;
              ctx.beginPath();
              ctx.moveTo(bbox.left, y);
              ctx.lineTo(bbox.left + bbox.width, y);
              ctx.stroke();
              ctx.fillText(v.toFixed(3), bbox.left - 8 * px, y);
            }
            ctx.setLineDash([]);
            // now: a brass mark at the line's end
            const ys = u.data[1] as number[];
            const n = ys.length - 1;
            if (n >= 0) {
              const ex = u.valToPos((u.data[0] as number[])[n], "x", true);
              const ey = u.valToPos(ys[n], "y", true);
              const s = 7 * px;
              ctx.fillStyle = c.accent;
              ctx.fillRect(ex - s / 2, ey - s / 2, s, s);
            }
            ctx.restore();
          },
        ],
      },
    };
  }, [theme, points]);
  // the head reads the cost now, or at the pointer's time
  const p = points[idx ?? points.length - 1];
  const reading = !p
    ? ""
    : idx != null
      ? fill(page.duels.regAt, { time: hhmm(p[0]), tao: p[2].toFixed(4) })
      : fill(page.duels.regNow, { tao: p[2].toFixed(4) });

  return (
    <Figure className="fig-plain" label={page.duels.figReg} tools={<span className="fig-hint">{reading}</span>}>
      {points.length > 1 ? (
        <UPlot
          options={options}
          data={data}
          height={200}
          onCursor={setIdx}
          label="Registration cost over the last 24 hours"
        />
      ) : (
        <p className="chart-empty">Not enough data yet.</p>
      )}
    </Figure>
  );
}
