// Shared uPlot settings: axes, times in UTC, the cursor.

import uPlot from "uplot";
import { colors } from "../../lib/theme";

export { colors };

export const DAY = 86_400;

// the type scale's label step (--t-label)
export const FONT = '13px "IBM Plex Mono", ui-monospace, monospace';

// times on the axes in UTC, like every time on the page
export const tzDate = (ts: number) => uPlot.tzDate(new Date(ts * 1000), "Etc/UTC");

// "24 Oct" at midnight or when ticks are a day apart, else "14:00"; always UTC
export function timeLabels(ticks: number[]) {
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : DAY;
  const day = (t: number) => new Date(t * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
  const time = (t: number) =>
    new Date(t * 1000).toLocaleString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "UTC" });
  return ticks.map((t) => (step >= DAY || t % DAY === 0 ? day(t) : time(t)));
}

export function axes(c: ReturnType<typeof colors>, yValues: (v: number) => string, ySize = 52): uPlot.Axis[] {
  const base = { stroke: c.muted, font: FONT, ticks: { show: false }, grid: { stroke: c.grid, width: 1 } };
  return [
    { ...base, grid: { show: false }, size: 30, space: 90, gap: 6, values: (_u, ticks) => timeLabels(ticks) },
    { ...base, size: ySize, gap: 6, values: (_u, ticks) => ticks.map(yValues) },
  ];
}

// the ring takes its series' colour; faint series (dots, guides) get the text colour so the ring stands out
const strokeOf = (u: uPlot, i: number) => {
  const c = colors();
  const s = u.series[i].stroke;
  const own = String(typeof s === "function" ? s(u, i) : (s ?? c.fg));
  return own === c.accent ? own : c.fg;
};

// zoom along time only; the drag selection is a brass wash; the point under the cursor gets a ring in its series' colour
// skip: series that are guides (a margin line) and get no ring
export const cursorWith = (skip: number[] = []): uPlot.Cursor => ({
  drag: { x: true, y: false, setScale: true },
  points: {
    size: (_u, i) => (skip.includes(i) ? 0 : 14),
    width: 2,
    fill: () => colors().bg,
    stroke: strokeOf,
  },
  y: false,
});

export const cursor = cursorWith();

// an area fill that fades from color under the line to nothing (or to `bottom`) at the bottom of the plot
export const fade =
  (color: string, bottom = "rgba(0, 0, 0, 0)") =>
  (u: uPlot): CanvasGradient => {
    const g = u.ctx.createLinearGradient(0, u.bbox.top, 0, u.bbox.top + u.bbox.height);
    g.addColorStop(0, color);
    g.addColorStop(1, bottom);
    return g;
  };
