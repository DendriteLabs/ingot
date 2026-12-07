import { useMemo, useState } from "react";
import uPlot from "uplot";
import page from "../../content/page.json";
import { useTheme } from "../../hooks/useTheme";
import { fill } from "../../lib/text";
import type { RegistrationPoint } from "../../types/feed";
import { Figure } from "../ui/Figure";
import { axes, colors, cursor, fade, tzDate } from "./style";
import { UPlot } from "./UPlot";

const hhmm = (t: number) => new Date(t * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" });

// the day's registration cost: its scale runs from the day's low to its high, read off at those two and at the
// start, middle and end of the day
export function RegistrationChart({ points }: { points: RegistrationPoint[] }) {
  const { theme } = useTheme();
  const [idx, setIdx] = useState<number | null>(null);
  const data = useMemo<uPlot.AlignedData>(() => [points.map((p) => p[0]), points.map((p) => p[2])], [points]);
  const options = useMemo<Omit<uPlot.Options, "width" | "height">>(() => {
    const c = colors();
    void theme;
    const taos = points.map((p) => p[2]);
    const lo = Math.min(...taos);
    const hi = Math.max(...taos);
    const pad = Math.max((hi - lo) * 0.1, hi * 0.02);
    const t0 = points[0]?.[0] ?? 0;
    const t1 = points.at(-1)?.[0] ?? 0;
    const [x, y] = axes(c, (v) => v.toFixed(3), 52);
    return {
      tzDate,
      cursor,
      legend: { show: false },
      // room right of the plot for the last time label
      padding: [12, 24, 0, 0],
      scales: { x: { time: true, range: () => [t0, t1] }, y: { range: () => [lo - pad, hi + pad] } },
      axes: [
        { ...x, splits: () => [t0, (t0 + t1) / 2, t1], values: (_u, ticks) => ticks.map(hhmm) },
        { ...y, splits: () => (lo === hi ? [lo] : [lo, hi]) },
      ],
      series: [{}, { label: "TAO", stroke: c.fg2, width: 1.5, fill: fade(`${c.dot}66`), points: { show: false } }],
    };
  }, [theme, points]);
  // under the pointer the cost at that time, at rest the cost now
  const p = points[idx ?? points.length - 1];
  const taos = points.map((q) => q[2]);

  return (
    <Figure label={page.duels.figReg}>
      <p className="reg-now">
        <span className="v">{p ? `${p[2].toFixed(4)} τ` : "—"}</span>
        <span className="when">{!p ? "" : idx != null ? `${hhmm(p[0])} UTC` : page.duels.regNow}</span>
      </p>
      {points.length > 1 ? (
        <>
          <UPlot options={options} data={data} height={150} onCursor={setIdx} label="Registration cost over the last 24 hours" />
          <p className="reg-range">{fill(page.duels.regRange, { lo: Math.min(...taos).toFixed(4), hi: Math.max(...taos).toFixed(4) })}</p>
        </>
      ) : (
        <p className="chart-empty">Not enough data yet.</p>
      )}
    </Figure>
  );
}
