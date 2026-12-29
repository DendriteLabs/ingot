import { useMemo, useRef, useState, type PointerEvent } from "react";
import { useWidth } from "../../hooks/useWidth";
import { hubUrl } from "../../lib/format";
import { numeral } from "../../lib/kings";
import type { KlLadder, Work } from "../../lib/ladder";
import { nearest2d } from "../../lib/nearest";
import { chartScale, placeLabels, Y_TICKS, type ChartMark, type Placed } from "../../lib/quantChart";
import { Seg } from "../ui/Seg";

const WORKS: { value: Work; label: string; steps: string }[] = [
  { value: "agentic", label: "Agentic", steps: "terminal and assistant steps" },
  { value: "coding", label: "Coding", steps: "SWE-bench steps" },
];
// each publisher's shape, its colour being in quant-chart.css under the same name: shape alone tells them apart
const SHAPES: Record<string, string> = {
  Unsloth: "circle",
  bartowski: "square",
  "ISTA-DASLab": "diamond",
  AtomicChat: "open-square",
  Meta: "open-diamond",
};
const shapeOf = (source: string) => SHAPES[source] ?? "open-circle";

const NARROW = 560;
// how near the pointer must come to a mark, and how near two marks are read as one, in pixels
const NEAR = 40;
const SAME = 5;
// a tooltip's width: on a phone it stands over or under its mark, within the chart
const TIP = 190;

function Shape({ source, r = 5 }: { source: string; r?: number }) {
  const shape = shapeOf(source);
  const className = `quant-shape ${shape}`;
  if (shape.endsWith("square")) return <rect className={className} x={-r} y={-r} width={2 * r} height={2 * r} />;
  if (shape.endsWith("diamond")) {
    // an open one stands around a mark it shares its place with
    const d = shape === "diamond" ? 1.35 * r : 1.9 * r;
    return <path className={className} d={`M0 ${-d}L${d} 0L0 ${d}L${-d} 0Z`} />;
  }
  return <circle className={className} r={r} />;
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
      label: f.label,
      kind: f.genesis ? "genesis" : "file",
    }));
    return king
      ? [...files, { ...king, key: king.name, label: `Ingot ${numeral(king.name)}`, source: "Ingot", gb: limit, kind: "king" }]
      : files;
  }, [quants, king, limit]);

  const box = { left: 38, right: width - 4, top: 30, bottom: height - 46 };
  const { x, y, ticks, off } = chartScale(marks.map((m) => m.gb), box);
  const placed = marks.map<Placed>((m) => ({ ...m, kl: m[work], x: x(m.gb), y: y(m[work]), off: off(m[work]) }));
  const sources = [...new Set(quants.files.map((f) => f.source))].sort(
    (a, b) => quants.files.filter((f) => f.source === b).length - quants.files.filter((f) => f.source === a).length,
  );
  const lines = sources
    .map((s) => placed.filter((p) => p.source === s && !p.off).sort((a, b) => a.gb - b.gb))
    .filter((l) => l.length > 1);
  const genesis = placed.find((p) => p.kind === "genesis");
  const at = x(limit);
  // Ingot's target: under the limit and under the starting file's KL. The starting file's callout stands on its top edge
  const target = genesis && !genesis.off ? { left: box.left, right: at, top: genesis.y, bottom: box.bottom } : null;
  const callout = genesis && target && { left: genesis.x - (narrow ? 92 : 230), right: genesis.x - (narrow ? 13 : 16), top: genesis.y - (narrow ? 38 : 27), bottom: genesis.y - 4 };
  const title = target && { left: box.left + (narrow ? 8 : 18), top: (target.top + target.bottom) / 2 + (narrow ? 12 : 0) };
  const names = placeLabels(
    placed,
    lines,
    [
      { left: at, right: at + 100, top: box.top, bottom: box.top + 24 },
      ...(callout ? [callout] : []),
      ...(title && narrow ? [{ left: title.left, right: title.left + 60, top: title.top - 20, bottom: title.top + 20 }] : []),
      // its two lines, the second the longer
      ...(title && !narrow
        ? [
            { left: title.left, right: title.left + 130, top: title.top - 22, bottom: title.top + 5 },
            { left: title.left, right: title.left + 245, top: title.top + 5, bottom: title.top + 24 },
          ]
        : []),
      ...placed.filter((p) => p.off).map((p) => ({ left: p.x - 16, right: p.x + (narrow ? 16 : 84), top: box.top, bottom: box.top + 44 })),
    ],
    { ...box, right: width },
    at,
    // on a phone only the files around the limit and the largest one: more would stand nearer to others than to their own
    (m) => m.kind !== "genesis" && (!narrow || m.kind === "king" || m.gb < 1.1 * limit || m.gb === Math.max(...marks.map((o) => o.gb))),
  );
  const { steps, value } = WORKS.find((w) => w.value === work)!;

  const lit = on == null ? null : placed[on];
  // files that share a place are read together
  const read = lit ? placed.filter((p) => Math.hypot(p.x - lit.x, p.y - lit.y) < SAME) : [];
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
        {sources.map((s) => (
          <span key={s} data-source={s}>
            <svg width="20" height="20" viewBox="-10 -10 20 20" aria-hidden="true"><Shape source={s} r={s === "Meta" ? 4 : 5} /></svg>
            {s}
          </span>
        ))}
        {king && (
          <span>
            <i className="quant-king"><img src="/favicon.svg" alt="" width="18" height="18" /></i>
            Ingot
          </span>
        )}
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
              {target && <rect className="quant-target" x={target.left} y={target.top} width={target.right - target.left} height={target.bottom - target.top} />}
              <line className="floor" x1={box.left} x2={box.right} y1={box.bottom} y2={box.bottom} />
              <line className="limit" x1={at} x2={at} y1={box.top} y2={box.bottom} />
              <text className="strong" x={at + 8} y={box.top + 17}>{limit} GB limit</text>
              {lines.map((l) => (
                <polyline key={l[0].source} data-source={l[0].source} points={l.map((p) => `${p.x},${p.y}`).join(" ")} />
              ))}
              {placed.map((p) =>
                p.kind === "king" ? null : (
                  <g key={p.key} data-source={p.source} transform={`translate(${p.x} ${p.off ? box.top + 18 : p.y})`}>
                    {p.kind === "genesis" && <circle className="ring" r={king ? 9 : 11} />}
                    <Shape source={p.source} r={p.kind === "genesis" && !king ? 6.5 : 5} />
                    {p.off && <path className="up" d="M-5 -10L0 -15L5 -10" />}
                    {p.off &&
                      (narrow ? (
                        <text y="20" textAnchor="middle">{p.kl.toFixed(2)}</text>
                      ) : (
                        <>
                          <text x="12" y="4">{p.label}</text>
                          <text className="tick" x="12" y="21">KL {p.kl.toFixed(2)}</text>
                        </>
                      ))}
                  </g>
                ),
              )}
            </svg>
            {placed.map((p) => {
              const n = names.get(p.key);
              return n && (
                <span key={p.key} className={`quant-name${p.kind === "king" ? " strong" : ""}${n.end ? " end" : ""}`} style={{ left: n.x, top: n.y }} aria-hidden="true">
                  {p.label}
                </span>
              );
            })}
            {title && (
              <div className="quant-title" style={title} aria-hidden="true">
                Ingot’s target
                {!narrow && <small>Under {limit} GB, closer than the starting file</small>}
              </div>
            )}
            {callout && (
              <div className="quant-callout" style={{ left: callout.right, top: callout.bottom }} aria-hidden="true">
                <b>{genesis!.name}</b>
                <span>{king ? "starting file" : narrow ? "file to beat" : "the file to beat"}</span>
              </div>
            )}
            {placed.map((p, i) => (
              <a
                key={p.key}
                className={`quant-hit${p.kind === "king" ? " king" : ""}${on === i ? " on" : ""}`}
                style={{ left: p.x, top: p.off ? box.top + 18 : p.y }}
                href={hubUrl(p.repo)}
                target="_blank"
                rel="noopener"
                aria-label={`${p.name}, ${p.source}, ${p.gb} GB, KL ${p.kl.toFixed(4)}`}
                onFocus={(e) => e.currentTarget.matches(":focus-visible") && setOn(i)}
                onBlur={() => setOn(null)}
              >
                {p.kind === "king" && <i className="quant-king"><img src="/favicon.svg" alt="" width="18" height="18" /></i>}
              </a>
            ))}
            {lit && (
              <div
                className={`quant-tip${narrow ? " under" : lit.x > width / 2 ? " left" : ""}${lit.y > height / 2 ? " up" : ""}`}
                style={{ left: narrow ? Math.max(0, Math.min(lit.x - TIP / 2, width - TIP)) : lit.x, top: lit.off ? box.top + 18 : lit.y }}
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
