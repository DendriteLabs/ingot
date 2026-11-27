import { useCallback, useMemo, useRef, useState } from "react";
import uPlot from "uplot";
import page from "../../content/page.json";
import { useTheme } from "../../hooks/useTheme";
import { kl, pct, stamp } from "../../lib/format";
import { genesisTag, kingName, roundOf, type RankedKing } from "../../lib/kings";
import { kingAt, lineage, type Metric } from "../../lib/lineage";
import { nearest2d } from "../../lib/nearest";
import { fill, widest } from "../../lib/text";
import type { Loser } from "../../types/feed";
import { Figure } from "../ui/Figure";
import { Legend } from "../ui/Legend";
import { Seg } from "../ui/Seg";
import { axes, colors, cursor, fade, tzDate } from "./style";
import { RangeSeg, windowOf, type Range } from "./RangeSeg";
import { ChartLink } from "./ChartLink";
import { UPlot } from "./UPlot";

interface Props {
  kings: RankedKing[];
  losers: Loser[];
  now: number;
  // an open round runs on to now; a closed one ends at its last event
  open: boolean;
}

const value = (metric: Metric, v: number | null | undefined) => (v == null ? "—" : metric === "gain" ? pct(v) : kl(v));

// what the legend reads at a point of the line
type Reading = ReturnType<typeof readingOf>;
function readingOf(line: ReturnType<typeof lineage>, kings: RankedKing[], metric: Metric, at: number) {
  const point = line.points[at];
  const t = line.x[at];
  const reigning = t != null ? kingAt(kings, t) : null;
  return {
    when: t != null ? `${stamp(new Date(t * 1000).toISOString())} UTC` : "—",
    king: reigning ? kingName(reigning.name, roundOf(reigning)) : null,
    kingValue: value(metric, line.king[at]),
    challenger:
      point?.kind === "challenger" ? `uid ${point.uid ?? "?"} lost · ${value(metric, line.challengers[at])}` : page.kings.challengers,
  };
}

export function LineageChart({ kings, losers, now, open }: Props) {
  const { theme } = useTheme();
  const [metric, setMetric] = useState<Metric>("gain");
  const [range, setRange] = useState<Range>("all");
  const [shown, setShown] = useState([true, true]);
  const [idx, setIdx] = useState<number | null>(null);

  const line = useMemo(() => lineage(kings, losers, metric, open ? now : null), [kings, losers, metric, now, open]);
  const data = useMemo<uPlot.AlignedData>(() => [line.x, line.king, line.challengers], [line]);

  // challengers that broke their model sit far below; the scale follows the kings
  const yRange = useMemo(() => {
    const ks = line.king.filter((v): v is number => v != null);
    if (!ks.length) return null;
    const lo = Math.min(...ks);
    const hi = Math.max(...ks);
    return metric === "gain"
      ? ([Math.min(0, lo) - 2, hi + Math.max(3, (hi - lo) * 0.08)] as [number, number])
      : ([lo * 0.92, hi * 1.25] as [number, number]);
  }, [line, metric]);

  const crowned = useMemo(() => line.points.flatMap((p, i) => (p.kind === "king" ? [i] : [])), [line]);
  // read when drawn, so new data redraws the chart instead of rebuilding it (a rebuild starts over)
  const drawn = useRef({ yRange, crowned });
  drawn.current = { yRange, crowned };

  const options = useMemo<Omit<uPlot.Options, "width" | "height">>(() => {
    const c = colors();
    void theme;
    return {
      tzDate,
      cursor,
      legend: { show: false },
      scales: { x: { time: true }, y: { range: () => drawn.current.yRange ?? [0, 1] } },
      axes: axes(c, (v) => (metric === "gain" ? `${v}%` : v.toFixed(3)), metric === "gain" ? 44 : 56),
      series: [
        {},
        {
          label: "King",
          stroke: c.accent,
          width: 2,
          spanGaps: true,
          paths: uPlot.paths.stepped!({ align: 1 }),
          fill: metric === "gain" ? fade(c.accentFade) : undefined,
          // a mark at each coronation only; the line holds between them
          points: { show: true, size: 6, fill: c.accent, stroke: c.bg, width: 1, filter: () => drawn.current.crowned },
        },
        { label: "Challengers", stroke: c.dot, paths: () => null, points: { show: true, size: 4, fill: c.dot, stroke: c.dot, width: 0 } },
      ],
    };
  }, [theme, metric]);

  const windowed = windowOf(range, open ? now : (line.x.at(-1) ?? now / 1000) * 1000);

  // the readout: under the cursor, else the latest
  // like theingot.ai: the pointer reads the point nearest it on screen, a coronation or a lost challenge
  const pick = useCallback(
    (u: uPlot, left: number, top: number) => {
      const pts = line.points.map((p, i) => {
        const y = p.kind === "king" && shown[0] ? line.king[i] : p.kind === "challenger" && shown[1] ? line.challengers[i] : null;
        return y == null ? null : { x: u.valToPos(line.x[i], "x"), y: u.valToPos(y, "y") };
      });
      const i = nearest2d(pts, left, top);
      return i == null ? null : { idx: i, series: line.points[i].kind === "king" ? 1 : 2 };
    },
    [line, shown],
  );
  const reading = readingOf(line, kings, metric, idx ?? line.x.length - 1);
  // a click opens the eval of the point the legend reads; only while the pointer is on the chart
  const evalId = idx != null ? (line.points[idx]?.evalId ?? null) : null;
  const wide = useMemo(
    () =>
      widest(line.x.length, (i) => {
        const r = readingOf(line, kings, metric, i);
        return `${r.when}${r.king ?? ""}${r.kingValue}${r.challenger}`;
      }),
    [line, kings, metric],
  );
  // the time is read only under the pointer; at rest the legend is the round as it stands
  const legend = (r: Reading, live: boolean, pointed: boolean) => (
    <>
      <button type="button" tabIndex={live ? undefined : -1} aria-pressed={shown[0]} onClick={() => setShown(([a, b]) => [!a, b])}>
        <span className="swatch-line" aria-hidden="true" />
        King {r.king ? <b>{r.king}</b> : null} {r.kingValue}
      </button>
      <button type="button" tabIndex={live ? undefined : -1} aria-pressed={shown[1]} onClick={() => setShown(([a, b]) => [a, !b])}>
        <span className="swatch-dot" aria-hidden="true" />
        {r.challenger}
      </button>
      {pointed ? <span className="when">{r.when}</span> : null}
    </>
  );

  return (
    <Figure
      id="lineage"
      label={page.kings.fig}
      caption={`${metric === "gain" ? page.kings.caption : page.kings.captionKl} ${page.kings.hint}`}
      tools={
        <>
          <RangeSeg value={range} onChange={setRange} />
          <Seg
            label="Metric"
            value={metric}
            onChange={setMetric}
            options={[
              { value: "gain", label: fill(page.gain.short, { genesis: genesisTag(kings[0] ? roundOf(kings[0]) : undefined) }) },
              { value: "kl", label: "KL" },
            ]}
          />
        </>
      }
    >
      <Legend widest={wide != null ? [legend(readingOf(line, kings, metric, wide), false, true)] : []}>
        {legend(reading, true, idx != null)}
      </Legend>
      {line.x.length ? (
        <ChartLink href={evalId != null ? `${page.links.evalPage}${evalId}` : null}>
          <UPlot
            options={options}
            data={data}
            height={300}
            range={windowed}
            shown={shown}
            onCursor={setIdx}
            pick={pick}
            label={`Kings' ${metric === "gain" ? `KL below genesis${genesisTag(kings[0] ? roundOf(kings[0]) : undefined)}` : "KL"} over time`}
          />
        </ChartLink>
      ) : (
        <p className="chart-empty">No kings in this round yet.</p>
      )}
    </Figure>
  );
}
