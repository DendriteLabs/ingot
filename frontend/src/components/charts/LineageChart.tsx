import { useCallback, useMemo, useRef, useState, type ReactNode } from "react";
import uPlot from "uplot";
import page from "../../content/page.json";
import { useTheme } from "../../hooks/useTheme";
import type { Chapter } from "../../lib/datasets";
import { kl, pct, stamp } from "../../lib/format";
import { baselineOf, kingName, numeral, roundOf, type RankedKing } from "../../lib/kings";
import { kingAt, lineage, type Metric } from "../../lib/lineage";
import { nearest2d } from "../../lib/nearest";
import { fill, widest } from "../../lib/text";
import type { Loser } from "../../types/feed";
import { Figure } from "../ui/Figure";
import { Legend } from "../ui/Legend";
import { Seg } from "../ui/Seg";
import { FONT, axes, colors, cursor, fade, tzDate } from "./style";
import { RangeSeg, windowOf, type Range } from "./RangeSeg";
import { ChartLink } from "./ChartLink";
import { UPlot } from "./UPlot";

interface Props {
  kings: RankedKing[];
  losers: Loser[];
  now: number;
  // an open round runs on to now; a closed one ends at its last event
  open: boolean;
  // the round's dataset chapters: the chart is the newest one, or the one `only` names (a closed chapter)
  chapters?: Chapter[];
  // only what happened from this time (ms) on
  since?: number;
  only?: number;
  // the share of the king's KL a challenger must be lower by, for the line that marks what takes the crown
  margin?: number | null;
  // a quiet line under the chart, where the chapters before this one are
  below?: ReactNode;
  // the chart alone, for the dashboard: every king's time, the line below genesis, no notes, legend or controls
  plain?: boolean;
}

const NO_CHAPTERS: Chapter[] = [];
// how near a point the pointer must be, on screen, to read that point; farther off it reads the line under it
const SNAP_PX = 12;
const D = page.dataset;

const value = (metric: Metric, v: number | null | undefined) => (v == null ? "—" : metric === "gain" ? pct(v) : kl(v));
const when = (t: number) => `${stamp(new Date(t * 1000).toISOString())} UTC`;

// what the legend reads at a row of the line; on: the dataset the figures are on, where the round has more than one
type Reading = ReturnType<typeof readingOf>;
function readingOf(line: ReturnType<typeof lineage>, kings: RankedKing[], metric: Metric, at: number, on: string) {
  const point = line.points[at];
  const t = line.x[at];
  const reigning = t != null ? kingAt(kings, t) : null;
  return {
    when: t != null ? when(t) : "—",
    king: reigning ? kingName(reigning.name, roundOf(reigning)) : null,
    genesis: reigning?.name === "GENESIS",
    kingValue: `${value(metric, line.king[at])}${on}`,
    challenger:
      point?.kind === "challenger"
        ? `uid ${point.uid ?? "?"} lost · ${value(metric, line.challengers[at])}`
        : page.kings.challengers,
  };
}

export function LineageChart({
  kings,
  losers,
  now,
  open,
  chapters = NO_CHAPTERS,
  only,
  margin = null,
  below,
  plain,
  since,
}: Props) {
  const { theme } = useTheme();
  const [metric, setMetric] = useState<Metric>("gain");
  const [range, setRange] = useState<Range>("all");
  const [shown, setShown] = useState([true, true]);
  const [idx, setIdx] = useState<number | null>(null);
  const [free, setFree] = useState<{ x: number; y: number; left: number; top: number } | null>(null);

  const chapter = only ?? Math.max(0, chapters.length - 1);
  const dataset = chapters.length > 1 ? (chapters[chapter]?.dataset ?? null) : null;
  const on = "";
  // the kings the chart can name: a closed chapter's own, else all of the round's
  const own = useMemo(() => (only == null ? kings : kings.filter((k) => k.chapter <= only)), [kings, only]);
  const crownedYet = kings.some((k) => k.submission_id);
  const line = useMemo(
    // the line to beat is drawn where the chart is fitted to it: in a chapter that opened on a new dataset, and in
    // a round still on its genesis
    () =>
      lineage(
        kings,
        losers,
        metric,
        open ? now : null,
        chapters,
        only,
        open && (dataset || !crownedYet) ? margin : null,
        since,
      ),
    [kings, losers, metric, now, open, chapters, only, margin, dataset, crownedYet, since],
  );
  const data = useMemo<uPlot.AlignedData>(() => [line.x, line.king, line.challengers], [line]);
  // a chapter that opens at a baseline: its first row is the king reigning at the switch, not a coronation
  const opening = line.points[0]?.kind === "start" && dataset ? line.points[0] : null;

  // challengers that broke their model sit far below; the scale follows the kings. A chapter that opens at a
  // baseline is fitted to its own kings and the line to beat, so a new king's step can be read
  const yRange = useMemo(() => {
    const ks = line.king.filter((v): v is number => v != null);
    if (!ks.length) return null;
    const all = line.target != null ? [...ks, line.target] : ks;
    const lo = Math.min(...all);
    const hi = Math.max(...all);
    if (opening || (open && !line.crowned && !crownedYet)) {
      const pad = Math.max((hi - lo) * 0.6, metric === "gain" ? 1 : hi * 0.01);
      return [lo - pad, hi + pad] as [number, number];
    }
    return metric === "gain"
      ? ([Math.min(0, lo) - 2, hi + Math.max(3, (hi - lo) * 0.08)] as [number, number])
      : ([lo * 0.92, hi * 1.25] as [number, number]);
  }, [line, metric, opening]);

  const crowned = useMemo(
    () => line.points.flatMap((p, i) => (p.kind === "king" || p.kind === "start" ? [i] : [])),
    [line],
  );
  const notes = useMemo(
    () =>
      plain
        ? { target: null, start: null, none: null }
        : {
            target:
              line.target != null
                ? {
                    at: line.target,
                    text: fill(crownedYet ? D.chartTarget : page.kings.noKingTarget, {
                      value: value(metric, line.target),
                    }),
                  }
                : null,
            start: opening && dataset ? fill(D.chartOpening, { king: numeral(opening.label) }) : null,
            none:
              !open || line.crowned ? null : !crownedYet ? page.kings.noKing : opening && dataset ? D.chartNone : null,
          },
    [line, metric, opening, dataset, open, crownedYet, plain],
  );
  // read when drawn, so new data redraws the chart instead of rebuilding it (a rebuild starts over)
  const drawn = useRef({ yRange, crowned, notes });
  drawn.current = { yRange, crowned, notes };

  const fitted = opening != null || !crownedYet;
  const options = useMemo<Omit<uPlot.Options, "width" | "height">>(() => {
    const c = colors();
    void theme;
    return {
      tzDate,
      cursor,
      legend: { show: false },
      scales: { x: { time: true }, y: { range: () => drawn.current.yRange ?? [0, 1] } },
      axes: axes(
        c,
        (v) => (metric === "gain" ? `${+v.toFixed(1)}%` : v.toFixed(3)),
        metric === "gain" ? (fitted ? 48 : 44) : 56,
      ),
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
        {
          label: "Challengers",
          stroke: c.dot,
          paths: () => null,
          points: { show: true, size: 4, fill: c.dot, stroke: c.dot, width: 0 },
        },
      ],
      hooks: {
        // what the plot says in words: the line a challenger has to reach, where the chapter starts, and that no
        // king has been crowned in it yet
        draw: [
          (u) => {
            const { ctx, bbox } = u;
            const { target, start, none } = drawn.current.notes;
            if (!target && !start && !none) return;
            // the ratio the chart is drawn at now, which a zoom changes after uPlot was loaded
            const px = u.ctx.canvas.width / u.width || 1;
            ctx.save();
            ctx.font = FONT.replace(/^(\d+)px/, (_, n: string) => `${Number(n) * px}px`);
            const right = bbox.left + bbox.width;
            if (target) {
              const y = Math.round(u.valToPos(target.at, "y", true));
              if (y > bbox.top && y < bbox.top + bbox.height) {
                ctx.strokeStyle = c.muted;
                ctx.lineWidth = px;
                ctx.setLineDash([2 * px, 4 * px]);
                ctx.beginPath();
                ctx.moveTo(bbox.left, y + px / 2);
                ctx.lineTo(right, y + px / 2);
                ctx.stroke();
                ctx.setLineDash([]);
                ctx.fillStyle = c.muted;
                ctx.textAlign = "right";
                ctx.textBaseline = metric === "gain" ? "bottom" : "top";
                ctx.fillText(target.text, right - 6 * px, y + (metric === "gain" ? -5 : 6) * px);
              }
            }
            const first = (u.data[1] as (number | null)[])[0];
            if (start && first != null) {
              const x = u.valToPos((u.data[0] as number[])[0], "x", true);
              const y = u.valToPos(first, "y", true);
              if (x >= bbox.left - 1 && x < right) {
                ctx.fillStyle = c.fg2;
                ctx.textAlign = "left";
                ctx.textBaseline = metric === "gain" ? "top" : "bottom";
                ctx.fillText(start, Math.max(bbox.left, x) + 10 * px, y + (metric === "gain" ? 9 : -9) * px);
              }
            }
            if (none) {
              ctx.fillStyle = c.muted;
              ctx.textAlign = "center";
              ctx.textBaseline = "top";
              ctx.fillText(none, bbox.left + bbox.width / 2, bbox.top + 8 * px);
            }
            ctx.restore();
          },
        ],
      },
    };
  }, [theme, metric, fitted]);

  const windowed = windowOf(range, open ? now : (line.x.at(-1) ?? now / 1000) * 1000);

  // the pointer reads a point only when it is on it, within SNAP_PX both ways: a coronation or a lost challenge.
  // Anywhere else it reads the line under it
  // where the point the pointer reads sits in the chart's box, for the plain chart's readout beside it
  const hitAt = useRef<{ left: number; top: number; width: number } | null>(null);
  const pick = useCallback(
    (u: uPlot, left: number, top: number) => {
      const pts = line.points.map((p, i) => {
        const y =
          (p.kind === "king" || p.kind === "start") && shown[0]
            ? line.king[i]
            : p.kind === "challenger" && shown[1]
              ? line.challengers[i]
              : null;
        if (y == null) return null;
        const at = { x: u.valToPos(line.x[i], "x"), y: u.valToPos(y, "y") };
        // the plain chart reads a point by its time alone, wherever the pointer is up and down
        return Math.abs(at.x - left) <= SNAP_PX && (plain || Math.abs(at.y - top) <= SNAP_PX) ? at : null;
      });
      const i = nearest2d(pts, left, top);
      const p = i == null ? null : pts[i];
      hitAt.current = p
        ? { left: u.over.offsetLeft + p.x, top: u.over.offsetTop + p.y, width: u.root.clientWidth }
        : null;
      return i == null ? null : { idx: i, series: line.points[i].kind === "challenger" ? 2 : 1 };
    },
    [line, shown, plain],
  );
  // the readout: the point under the pointer; else, on the plot, the line at the pointer's time; else the latest
  const at = useMemo(() => {
    if (idx != null || !free) return null;
    let i = -1;
    while (i + 1 < line.x.length && line.x[i + 1] <= free.x) i++;
    return i < 0 ? null : i;
  }, [idx, free, line]);
  const base = readingOf(line, own, metric, idx ?? at ?? line.x.length - 1, on);
  const reading: Reading =
    idx == null && at != null && free ? { ...base, when: when(free.x), challenger: page.kings.challengers } : base;
  // a click opens the eval of the point the legend reads; only while the pointer is on that point
  const evalId = idx != null ? (line.points[idx]?.evalId ?? null) : null;
  const wide = useMemo(
    () =>
      widest(line.x.length, (i) => {
        const r = readingOf(line, own, metric, i, on);
        return `${r.when}${r.king ?? ""}${r.kingValue}${r.challenger}`;
      }),
    [line, own, metric, on],
  );
  // the time is read only under the pointer; at rest the legend is the round as it stands
  const legend = (r: Reading, live: boolean, pointed: boolean) => (
    <>
      <button
        type="button"
        tabIndex={live ? undefined : -1}
        aria-pressed={shown[0]}
        onClick={() => setShown(([a, b]) => [!a, b])}
      >
        <span className="swatch-line" aria-hidden="true" />
        {r.genesis ? null : "King "}
        {r.king ? <b>{r.king}</b> : null} {r.kingValue}
      </button>
      <button
        type="button"
        tabIndex={live ? undefined : -1}
        aria-pressed={shown[1]}
        onClick={() => setShown(([a, b]) => [a, !b])}
      >
        <span className="swatch-dot" aria-hidden="true" />
        {r.challenger}
      </button>
      {pointed ? <span className="when">{r.when}</span> : null}
    </>
  );
  const chart = line.x.length ? (
    <ChartLink href={evalId != null ? `${page.links.evalPage}${evalId}` : null}>
      <div className="chart-read">
        <UPlot
          options={options}
          data={data}
          height={plain ? 280 : 300}
          range={windowed}
          shown={shown}
          onCursor={setIdx}
          pick={pick}
          onFree={setFree}
          label={plain ? "Cumulative KL reduction from the first king shown" : `Kings' ${metric === "gain" ? `KL below ${baselineOf(kings[0] ? roundOf(kings[0]) : undefined)}` : "KL"} over time`}
        />
        {/* the plain chart reads a point in a box above it: that coronation or lost challenge, and when */}
        {plain && idx != null && hitAt.current ? (
          <Readout
            at={hitAt.current}
            title={
              idx != null && line.points[idx]?.kind === "challenger"
                ? reading.challenger
                : `${reading.king ?? ""} · ${reading.kingValue}`
            }
            note={reading.when}
          />
        ) : null}
        {/* off a point: the line's own value at the pointer's time, on a chip that rides the cursor's line;
            never a value the line does not hold */}
        {free && idx == null && at != null ? (
          <span className="chart-chip num" style={{ left: free.left }} aria-hidden="true">
            {value(metric, line.king[at])}
          </span>
        ) : null}
      </div>
    </ChartLink>
  ) : (
    <p className="chart-empty">No kings in this round yet.</p>
  );
  if (plain) return <div className="lineage-plain">{chart}</div>;
  const note = opening && dataset ? ` ${D.chartNote}` : "";
  const genesis = baselineOf(kings[0] ? roundOf(kings[0]) : undefined);

  return (
    <Figure
      id="lineage"
      label={page.kings.fig}
      caption={`${metric === "gain" ? page.kings.caption : page.kings.captionKl}${note} ${page.kings.hint}`}
      tools={
        <>
          <RangeSeg value={range} onChange={setRange} />
          <Seg
            label="Metric"
            value={metric}
            onChange={setMetric}
            options={[
              { value: "gain", label: fill(page.gain.short, { genesis }) },
              { value: "kl", label: "KL" },
            ]}
          />
        </>
      }
    >
      <Legend widest={wide != null ? [legend(readingOf(line, own, metric, wide, on), false, true)] : []}>
        {legend(reading, true, idx != null || at != null)}
      </Legend>
      {chart}
      {below ? <p className="fig-below">{below}</p> : null}
    </Figure>
  );
}

// the plain chart's reading: a small box above the point or the pointer, turned to its left near the right edge
function Readout({
  at,
  title,
  note,
}: {
  at: { left: number; top: number; width?: number };
  title: string;
  note: string;
}) {
  const flip = at.width ? at.left > at.width * 0.7 : false;
  return (
    <span
      className={flip ? "chart-readout flip" : "chart-readout"}
      style={{ left: at.left, top: at.top }}
      aria-hidden="true"
    >
      <b>{title}</b>
      <span>{note}</span>
    </span>
  );
}
