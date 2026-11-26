import { useMemo, useState } from "react";
import uPlot from "uplot";
import page from "../../content/page.json";
import { useTheme } from "../../hooks/useTheme";
import type { DuelRow } from "../../lib/duels";
import { pct, stamp } from "../../lib/format";
import { numeral } from "../../lib/kings";
import { widest } from "../../lib/text";
import { Figure } from "../ui/Figure";
import { Legend } from "../ui/Legend";
import { axes, colors, cursorWith, tzDate } from "./style";
import { RangeSeg, windowOf, type Range } from "./RangeSeg";
import { ChartLink } from "./ChartLink";
import { UPlot } from "./UPlot";

const FLOOR = -15;

// what the legend reads for one duel, and the same as plain text to find the widest
const readout = (row: DuelRow) => (
  <>
    <span className="when">{stamp(row.finished_at!)} UTC</span>
    <span>
      uid {row.uid ?? "?"} vs {numeral(row.king)} ·{" "}
      <span className={row.verdict === "crowned" ? "lead-won" : undefined}>{pct(row.lead!, 2)}</span>
      {row.needed != null ? ` of ${pct(row.needed, 2)} needed` : ""} · {row.verdict}
    </span>
  </>
);
const readoutText = (row: DuelRow) =>
  `${stamp(row.finished_at!)} uid ${row.uid ?? "?"} vs ${numeral(row.king)} ${pct(row.lead!, 2)}${row.needed != null ? ` of ${pct(row.needed, 2)} needed` : ""} ${row.verdict}`;

// every finished duel as a point: how far below the king's KL the challenger got; the margin is the bar it had to clear then
export function LeadChart({ duels, margin, now }: { duels: DuelRow[]; margin: number; now: number }) {
  const { theme } = useTheme();
  const [range, setRange] = useState<Range>("7d");
  const [idx, setIdx] = useState<number | null>(null);

  const rows = useMemo(
    () => duels.filter((d) => d.finished_at && d.lead != null).sort((a, b) => Date.parse(a.finished_at!) - Date.parse(b.finished_at!)),
    [duels],
  );
  const data = useMemo<uPlot.AlignedData>(() => {
    const x = rows.map((d) => Date.parse(d.finished_at!) / 1000);
    const lost = rows.map((d) => (d.verdict === "lost" ? Math.max(FLOOR, d.lead!) : null));
    const won = rows.map((d) => (d.verdict === "crowned" ? d.lead! : null));
    // the margin each duel had to clear, stepping where the rule changed; it runs on to now, the bar the next one faces
    const needed = rows.map((d) => d.needed ?? margin);
    const t = now / 1000;
    if (!x.length || x[x.length - 1] >= t) return [x, lost, won, needed];
    return [
      [...x, t],
      [...lost, null],
      [...won, null],
      [...needed, margin],
    ];
  }, [rows, margin, now]);

  const options = useMemo<Omit<uPlot.Options, "width" | "height">>(() => {
    const c = colors();
    void theme;
    return {
      tzDate,
      cursor: cursorWith([3]),
      legend: { show: false },
      scales: { x: { time: true }, y: { range: (_u, min, max) => [Math.max(FLOOR, Math.min(min, -2)) - 1, Math.max(max, margin) + 1.5] } },
      axes: axes(c, (v) => `${v}%`, 48),
      series: [
        {},
        { label: "Lost", stroke: c.dot, paths: () => null, points: { show: true, size: 5, fill: c.dot, stroke: c.dot, width: 0 } },
        { label: "Crowned", stroke: c.accent, paths: () => null, points: { show: true, size: 9, fill: c.accent, stroke: c.bg, width: 1 } },
        { label: "Margin", stroke: c.fg2, width: 1, dash: [4, 4], paths: uPlot.paths.stepped!({ align: 1 }), points: { show: false } },
      ],
    };
  }, [theme, margin]);

  const windowed = windowOf(range, now);
  const row = idx != null ? (rows[idx] ?? null) : null;

  const key = (
    <>
      <span className="legend-item">
        <span className="swatch-dot" aria-hidden="true" />
        Lost
      </span>
      <span className="legend-item">
        <span className="swatch-king" aria-hidden="true" />
        Crowned
      </span>
      <span className="legend-item">
        <span className="swatch-rule" aria-hidden="true" />
        {margin}% margin
      </span>
    </>
  );
  const wide = useMemo(() => widest(rows.length, (i) => readoutText(rows[i])), [rows]);
  return (
    <Figure
      id="lead"
      label={page.duels.figLead}
      caption={`${page.duels.captionLead} Leads below ${FLOOR}% are drawn at ${FLOOR}%.`}
      tools={
        <>
          <RangeSeg value={range} onChange={setRange} />
          <span className="fig-hint hide-touch">click a duel to open its eval</span>
        </>
      }
    >
      <Legend widest={[key, wide != null ? readout(rows[wide]) : null]}>{row ? readout(row) : key}</Legend>
      {rows.length ? (
        <ChartLink href={row ? `${page.links.evalPage}${row.id}` : null}>
          <UPlot options={options} data={data} height={200} range={windowed} onCursor={setIdx} label="Each duel's lead over the king" />
        </ChartLink>
      ) : (
        <p className="chart-empty">No finished duels yet.</p>
      )}
    </Figure>
  );
}
