import { useMemo, useState } from "react";
import uPlot from "uplot";
import { useTheme } from "../../hooks/useTheme";
import { pct } from "../../lib/format";
import { widest } from "../../lib/text";
import { Legend } from "../ui/Legend";
import { axes, colors, cursorWith, FONT } from "./style";
import { UPlot } from "./UPlot";

// every sample's lead, sorted; zero and the eval's margin as lines
export function SpreadChart({ x, y, needed, won }: { x: number[]; y: number[]; needed: number | null; won: boolean }) {
  const { theme } = useTheme();
  const [idx, setIdx] = useState<number | null>(null);
  // the tails run far; the scale shows the middle 96% and clips the rest
  const [lo, hi] = useMemo(() => {
    const at = (q: number) => y[Math.min(y.length - 1, Math.max(0, Math.round(q * (y.length - 1))))] ?? 0;
    return [Math.min(at(0.02), -(needed ?? 3)) * 1.1, Math.max(at(0.98), needed ?? 3) * 1.1];
  }, [y, needed]);
  const data = useMemo<uPlot.AlignedData>(
    () => [x, y.map((v) => Math.min(hi, Math.max(lo, v))), x.map(() => 0), x.map(() => needed ?? null)],
    [x, y, lo, hi, needed],
  );
  const options = useMemo<Omit<uPlot.Options, "width" | "height">>(() => {
    const c = colors();
    void theme;
    const ax = axes(c, (v) => `${v}%`, 52);
    ax[0] = { ...ax[0], values: (_u, ticks) => ticks.map((t) => `${t}%`), font: FONT };
    return {
      cursor: cursorWith([2, 3]),
      legend: { show: false },
      scales: { x: { time: false, range: [0, 100] }, y: { range: [lo, hi] } },
      axes: ax,
      series: [
        {},
        {
          label: "Lead",
          stroke: won ? c.accent : c.fg2,
          width: 2,
          fill: won ? c.accentSoft : undefined,
          points: { show: false },
        },
        { label: "Zero", stroke: c.line, width: 1, points: { show: false } },
        { label: "Margin", stroke: c.fg2, width: 1, dash: [4, 4], points: { show: false } },
      ],
    };
  }, [theme, lo, hi, won]);

  const reading = (i: number) => (
    <>
      <span className="when">sample at {x[i].toFixed(0)}%</span>
      <span>lead {pct(y[i], 2)}</span>
    </>
  );
  const key = (
    <>
      <span className="legend-item">
        <span className={`swatch-line${won ? "" : " plain"}`} aria-hidden="true" />
        Lead per sample
      </span>
      {needed != null ? (
        <span className="legend-item">
          <span className="swatch-rule" aria-hidden="true" />
          {pct(needed, 2)} margin
        </span>
      ) : null}
    </>
  );
  const wide = widest(x.length, (i) => `${x[i].toFixed(0)}${pct(y[i], 2)}`);
  return (
    <>
      <Legend widest={[key, wide != null ? reading(wide) : null]}>{idx != null ? reading(idx) : key}</Legend>
      <UPlot
        options={options}
        data={data}
        height={280}
        onCursor={setIdx}
        label="Every sample's lead over the king, sorted"
      />
    </>
  );
}
