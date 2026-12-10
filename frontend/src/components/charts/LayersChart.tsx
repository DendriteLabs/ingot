import { useMemo, useState } from "react";
import uPlot from "uplot";
import { useTheme } from "../../hooks/useTheme";
import { layerMeans, type EvalSample, type LayerField } from "../../lib/evalDoc";
import { widest } from "../../lib/text";
import { Legend } from "../ui/Legend";
import { axes, colors, cursor, FONT } from "./style";
import { UPlot } from "./UPlot";

// a per-layer measure, mean over the eval's samples, the king against the challenger
export function LayersChart({ samples, field, label }: { samples: EvalSample[]; field: LayerField; label: string }) {
  const { theme } = useTheme();
  const [idx, setIdx] = useState<number | null>(null);
  const series = useMemo(
    () => ["king", "challenger"].map((role) => layerMeans(samples, role, field)),
    [samples, field],
  );
  const layers = series[0].length ? series[0] : series[1];
  const data = useMemo<uPlot.AlignedData>(
    () => [
      layers.map((_, i) => i),
      ...series.map((s) => layers.map((l) => s.find((p) => p.layer === l.layer)?.v ?? null)),
    ],
    [layers, series],
  );
  const options = useMemo<Omit<uPlot.Options, "width" | "height">>(() => {
    const c = colors();
    void theme;
    const ax = axes(c, (v) => v.toFixed(3), 56);
    ax[0] = {
      ...ax[0],
      values: (_u, ticks) => ticks.map((t) => layers[t]?.layer.replace(/^\D+/, "") ?? ""),
      font: FONT,
    };
    return {
      cursor,
      legend: { show: false },
      scales: { x: { time: false } },
      axes: ax,
      series: [
        {},
        { label: "King", stroke: c.dot, width: 1.5, points: { show: false } },
        { label: "Challenger", stroke: c.accent, width: 2, points: { show: false } },
      ],
    };
  }, [theme, layers]);
  if (!layers.length) return null;
  const reading = (at: number) => (
    <>
      <span className="when">layer {layers[at]?.layer.replace(/^\D+/, "")}</span>
      <span className="legend-item">
        <span className="swatch-dot" aria-hidden="true" />
        king {data[1][at]?.toFixed(4) ?? "—"}
      </span>
      <span className="legend-item">
        <span className="swatch-line" aria-hidden="true" />
        challenger {data[2][at]?.toFixed(4) ?? "—"}
      </span>
    </>
  );
  const wide = widest(layers.length, (i) => `${layers[i].layer}${data[1][i]?.toFixed(4)}${data[2][i]?.toFixed(4)}`);
  return (
    <>
      <Legend widest={wide != null ? [reading(wide)] : []}>{reading(idx ?? layers.length - 1)}</Legend>
      <UPlot options={options} data={data} height={240} onCursor={setIdx} label={`${label} by layer`} />
    </>
  );
}
