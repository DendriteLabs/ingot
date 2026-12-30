import { useMemo, useRef, useState, type PointerEvent } from "react";
import { useWidth } from "../../hooks/useWidth";
import { hubUrl } from "../../lib/format";
import { numeral } from "../../lib/kings";
import type { KlLadder, Work } from "../../lib/ladder";
import { nearest2d } from "../../lib/nearest";
import { chartScale, nudge, placeLabels, SAME, Y_TICKS, type ChartMark, type Placed } from "../../lib/quantChart";
import { Seg } from "../ui/Seg";

const WORKS: { value: Work; label: string; steps: string }[] = [
  { value: "agentic", label: "Agentic", steps: "terminal and assistant steps" },
  { value: "coding", label: "Coding", steps: "SWE-bench steps" },
];
// one family of marks: filled, of one area, a shape for each publisher so that colour is not alone in telling them
// apart (its colour is in quant-chart.css under the same name)
const CIRCLE = "M-5 0a5 5 0 1 0 10 0a5 5 0 1 0-10 0Z";
const SHAPES: Record<string, string> = {
  Unsloth: CIRCLE,
  bartowski: "M-4.4-4.4H4.4V4.4H-4.4Z",
  "ISTA-DASLab": "M0-6.2L6.2 0L0 6.2L-6.2 0Z",
  AtomicChat: "M0-6.4L6 4.2H-6Z",
  Meta: "M0 6.4L6-4.2H-6Z",
};

const NARROW = 560;
// how near the pointer must come to a mark, in pixels
const NEAR = 40;
// a tooltip's width: on a phone it stands over or under its mark, within the chart
const TIP = 190;

// the starting file and the king are ringed, the king's mark in brass and larger
function Mark({ source, ringed }: { source: string; ringed?: boolean }) {
  const king = source === "Ingot";
  return (
    <>
      {(ringed || king) && <circle className="ring" r={king ? 10 : 8.5} />}
      <path className="quant-shape" d={SHAPES[source] ?? CIRCLE} transform={king ? "scale(1.4)" : undefined} />
    </>
  );
}

// a model's public files by size and KL to the original, each publisher's joined by a line, with the memory limit,
// the file the competition started from and, once it is measured, the king
export function QuantChart({ quants, limit, king }: {
  quants: NonNullable<KlLadder["quants"]>;
  limit: number;
  king: ({ name: string; repo: string } & Record<Work, number>) | null;
}) {
  const [work, setWork] = useState<Work>("agentic");
  const [on, setOn] = useState<number | null>(null);
  const wasOn = useRef<number | null>(null);
  const plot = useRef<HTMLDivElement>(null);
  const width = useWidth(plot);
  const narrow = width < NARROW;
  const height = narrow ? 380 : 440;

  const marks = useMemo<ChartMark[]>(() => {
    const files = quants.files.map<ChartMark>((f) => ({
      ...f,
      key: `${f.source} ${f.label}`,
      name: f.label,
      kind: f.genesis ? "genesis" : "file",
    }));
    return king
      ? [...files, { ...king, key: king.name, source: "Ingot", gb: limit, kind: "king" }]
      : files;
  }, [quants, king, limit]);

  const box = { left: 38, right: width - 4, top: 30, bottom: height - 46 };
  const { x, y, ticks, off } = chartScale(marks.map((m) => m.gb), box);
  // the off-scale files stand in a row at the top
  const spots = marks.map<Placed>((m) => ({ ...m, kl: m[work], x: x(m.gb), y: off(m[work]) ? box.top + 14 : y(m[work]), off: off(m[work]) }));
  const placed = nudge(spots);
  const sources = [...new Set(quants.files.map((f) => f.source))].sort(
    (a, b) => quants.files.filter((f) => f.source === b).length - quants.files.filter((f) => f.source === a).length,
  );
  const lines = sources
    .map((s) => spots.filter((p) => p.source === s && !p.off).sort((a, b) => a.gb - b.gb))
    .filter((l) => l.length > 1);
  const genesis = placed.find((p) => p.kind === "genesis");
  const at = x(limit);
  // the starting file's callout stands to its left
  const callout = genesis && !genesis.off && { left: genesis.x - 110, right: genesis.x - 13, top: genesis.y - 17, bottom: genesis.y + 17 };
  const crowned = placed.find((p) => p.kind === "king");
  // named: the king, the files under the limit, and every other larger one of the starting file's publisher; a phone
  // has room for the first and the last of those
  const larger = spots.filter((p) => p.source === genesis?.source && p.gb > limit).sort((a, b) => a.gb - b.gb);
  const sizes = larger.filter((_, i) => (narrow ? i === 0 || i === larger.length - 1 : i % 2 === 0));
  const shared = narrow ? [] : larger.filter((p) => spots.some((o) => o.source !== p.source && Math.hypot(o.x - p.x, o.y - p.y) < SAME));
  const names = placeLabels(
    [
      ...placed.filter((p) => p.kind === "file" && !p.off && p.gb <= limit && !narrow).map((p) => ({ text: p.name, x: p.x, y: p.y, before: true })),
      ...sizes.filter((p) => !shared.includes(p)).map((p) => ({ text: p.name, x: p.x, y: p.y })),
      ...shared.map((p) => ({ text: spots.filter((o) => Math.hypot(o.x - p.x, o.y - p.y) < SAME).map((o) => o.name).join(", "), x: p.x, y: p.y })),
    ],
    placed,
    lines,
    [
      { left: at - 4, right: at + 100, top: box.top, bottom: box.top + 24 },
      { left: at - 4, right: at + 4, top: box.top, bottom: box.bottom },
      ...(callout ? [callout] : []),
    ],
    { ...box, right: width },
  );
  const { steps, value } = WORKS.find((w) => w.value === work)!;

  const lit = on == null ? null : placed[on];
  // files that share a place are read together
  const read = lit ? placed.filter((_, i) => Math.hypot(spots[i].x - spots[on!].x, spots[i].y - spots[on!].y) < SAME) : [];
  const near = (e: PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const [px, py] = [e.clientX - r.left, e.clientY - r.top];
    const i = nearest2d(placed, px, py);
    return i != null && Math.hypot(placed[i].x - px, placed[i].y - py) < NEAR ? i : null;
  };

  return (
    <figure className="quant-chart">
      <div className="quant-head">
        <p>KL from the original on {quants.steps[value]} {steps}. Lower is closer.</p>
        <Seg label="Kind of work" options={WORKS} value={work} onChange={setWork} />
      </div>
      <figcaption>
        {[...sources, ...(king ? ["Ingot"] : [])].map((s) => (
          <span key={s} data-source={s}>
            <svg width="22" height="22" viewBox="-11 -11 22 22" aria-hidden="true"><Mark source={s} /></svg>
            {s}
          </span>
        ))}
      </figcaption>
      <div
        ref={plot}
        className={on != null ? "quant-plot pointing" : "quant-plot"}
        style={{ height }}
        role="group"
        aria-label="Public files by size and KL to the original"
        onPointerMove={(e) => e.pointerType !== "touch" && setOn(near(e))}
        onPointerLeave={(e) => e.pointerType !== "touch" && setOn(null)}
        onPointerDown={(e) => {
          wasOn.current = on;
          if (e.pointerType === "touch") setOn(near(e));
        }}
        onClick={(e) => {
          // a finger's first tap reads a mark, the second opens it; Enter on a focused mark is the link's own
          if (e.detail === 0) return;
          e.preventDefault();
          const touch = (e.nativeEvent as unknown as { pointerType?: string }).pointerType === "touch";
          if (lit && (!touch || wasOn.current === on)) window.open(hubUrl(lit.repo), "_blank", "noopener");
        }}
      >
        {width > 0 && (
          <>
            <svg width={width} height={height} aria-hidden="true">
              {Y_TICKS.map((v) => (
                <g key={v}>
                  <line className="grid" x1={box.left} x2={box.right} y1={y(v)} y2={y(v)} />
                  <text className="tick" x={box.left - 8} y={y(v) + 4} textAnchor="end">{v ? v.toFixed(2) : "0"}</text>
                </g>
              ))}
              {ticks.map((v) => (
                <text key={v} className="tick" x={x(v)} y={box.bottom + 20} textAnchor="middle">{v}</text>
              ))}
              <text className="tick" x={0} y={14}>KL</text>
              <text className="tick" x={box.right} y={height - 4} textAnchor="end">File size in GB, log scale</text>
              <line className="floor" x1={box.left} x2={box.right} y1={box.bottom} y2={box.bottom} />
              <line className="limit" x1={at} x2={at} y1={box.top} y2={box.bottom} />
              <text className="strong" x={at + 8} y={box.top + 17}>{limit} GB limit</text>
              {lines.map((l) => (
                <polyline key={l[0].source} data-source={l[0].source} points={l.map((p) => `${p.x},${p.y}`).join(" ")} />
              ))}
              {placed.map((p) => (
                <g key={p.key} data-source={p.source} transform={`translate(${p.x} ${p.y})`}>
                  <Mark source={p.source} ringed={p.kind === "genesis"} />
                  {p.off && (
                    <>
                      <path className="up" d="M-4 -11L0 -15L4 -11" />
                      <text className="tick" y="22" textAnchor="middle">{p.kl.toFixed(2)}</text>
                    </>
                  )}
                </g>
              ))}
            </svg>
            {names.map((n) => (
              <span key={n.text} className="quant-name" style={{ left: n.x, top: n.y }} aria-hidden="true">{n.text}</span>
            ))}
            {crowned && (
              <div className="quant-callout" style={{ left: crowned.x - 15, top: crowned.y }} aria-hidden="true">
                <b>Ingot {numeral(crowned.name)}</b>
                <span>current king</span>
              </div>
            )}
            {callout && (
              <div className="quant-callout" style={{ left: genesis!.x - 15, top: genesis!.y }} aria-hidden="true">
                <b>{genesis!.name}</b>
                <span>{crowned ? "starting quant" : "the quant to beat"}</span>
              </div>
            )}
            {placed.map((p, i) => (
              <a
                key={p.key}
                className={`quant-hit${on === i ? " on" : ""}`}
                style={{ left: p.x, top: p.y }}
                href={hubUrl(p.repo)}
                target="_blank"
                rel="noopener"
                aria-label={`${p.name}, ${p.source}, ${p.gb} GB, KL ${p.kl.toFixed(4)}`}
                onFocus={(e) => e.currentTarget.matches(":focus-visible") && setOn(i)}
                onBlur={() => setOn(null)}
              />
            ))}
            {lit && (
              <div
                className={`quant-tip${narrow ? " under" : lit.x > width / 2 ? " left" : ""}${lit.y > height / 2 ? " up" : ""}`}
                style={{ left: narrow ? Math.max(0, Math.min(lit.x - TIP / 2, width - TIP)) : lit.x, top: lit.y }}
                aria-hidden="true"
              >
                {read.map((p) => (
                  <div key={p.key}>
                    <b>{p.name}</b>
                    {p.kind !== "king" && <span>{p.source}</span>}
                    <span className="num">{p.kind === "king" ? `within ${p.gb}` : p.gb.toFixed(2)} GB · KL {p.kl.toFixed(4)}</span>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </figure>
  );
}
