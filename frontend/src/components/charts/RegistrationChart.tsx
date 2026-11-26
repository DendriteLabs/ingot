import { useMemo, useState } from "react";
import uPlot from "uplot";
import page from "../../content/page.json";
import { useTheme } from "../../hooks/useTheme";
import { widest } from "../../lib/text";
import type { RegistrationPoint } from "../../types/feed";
import { Figure } from "../ui/Figure";
import { Legend } from "../ui/Legend";
import { axes, colors, cursor, tzDate } from "./style";
import { UPlot } from "./UPlot";

const hhmm = (t: number) => new Date(t * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" });

export function RegistrationChart({ points }: { points: RegistrationPoint[] }) {
  const { theme } = useTheme();
  const [idx, setIdx] = useState<number | null>(null);
  const data = useMemo<uPlot.AlignedData>(() => [points.map((p) => p[0]), points.map((p) => p[2])], [points]);
  const options = useMemo<Omit<uPlot.Options, "width" | "height">>(() => {
    const c = colors();
    void theme;
    return {
      tzDate,
      cursor,
      legend: { show: false },
      scales: { x: { time: true } },
      axes: axes(c, (v) => v.toFixed(3), 52),
      series: [{}, { label: "TAO", stroke: c.fg2, width: 1.5, points: { show: false } }],
    };
  }, [theme]);
  // under the pointer the time of the sample, at rest the cost now
  const reading = (p: RegistrationPoint | undefined, pointed: boolean) => (
    <>
      <span className="when">{!p ? "—" : pointed ? `${hhmm(p[0])} UTC` : page.duels.regNow}</span>
      <span>{p ? `${p[2].toFixed(4)} τ` : "—"}</span>
    </>
  );
  const wide = widest(points.length, (i) => `${hhmm(points[i][0])}${points[i][2].toFixed(4)}`);

  return (
    <Figure label={page.duels.figReg}>
      <Legend widest={wide != null ? [reading(points[wide], true)] : []}>{reading(points[idx ?? points.length - 1], idx != null)}</Legend>
      {points.length > 1 ? (
        <UPlot options={options} data={data} height={200} onCursor={setIdx} label="Registration cost over the last 24 hours" />
      ) : (
        <p className="chart-empty">Not enough data yet.</p>
      )}
    </Figure>
  );
}
