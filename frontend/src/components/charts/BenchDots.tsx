import { useState, type CSSProperties, type PointerEvent } from "react";
import type { BenchRow, Which } from "../../hooks/useBenchRows";
import { hubUrl } from "../../lib/format";
import { nearest, pointerShare, SNAP } from "../../lib/nearest";
import { Crosshair } from "./Crosshair";

export interface DotModel {
  label: string;
  // the start and the end of the name that a phone's narrow card leaves out (Ingot-, the size)
  lead?: string;
  tail?: string;
  // a second line under the name on the cards: its precision
  sub?: string;
  repo: string;
}
const WHICH: Which[] = ["teacher", "genesis", "king"];

const at = (v: number) => `${Math.min(100, Math.max(0, v))}%`;
// the scale's marks, drawn over the full width of the tracks
const SCALE = [0, 25, 50, 75, 100];
const score = (v: number | null) => (v == null ? "—" : v.toFixed(1));
// a score, or "running" with its progress on hover while the model's run is still going
const cell = (r: BenchRow, which: Which) =>
  r[which] != null ? (
    score(r[which])
  ) : r.running[which] ? (
    <span className="muted" title={r.running[which]}>
      running
    </span>
  ) : (
    "—"
  );
const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(1)}`;

// the row's three scores on a 0–100 line; a line follows the pointer and reads the score under it,
// near a score it snaps there and names the model, a click opens that model
function Track({ r, models }: { r: BenchRow; models: Record<Which, DotModel> }) {
  const [x, setX] = useState<number | null>(null);
  const i =
    x == null
      ? null
      : nearest(
          WHICH.map((w) => r[w]),
          x,
          SNAP,
        );
  const on = i == null ? null : WHICH[i];
  const move = (e: PointerEvent<HTMLDivElement>) => setX(pointerShare(e));
  const value = on ? r[on] : null;
  const vs = on && on !== "genesis" && value != null && r.genesis != null ? value - r.genesis : null;
  return (
    <div
      className={`track${on ? " pointing" : ""}`}
      aria-hidden="true"
      onPointerMove={move}
      onPointerLeave={() => setX(null)}
      onClick={() => on && window.open(hubUrl(models[on].repo), "_blank", "noopener")}
    >
      {r.genesis != null && r.king != null ? (
        <i
          className="span"
          style={{ left: at(Math.min(r.genesis, r.king)), width: at(Math.abs(r.king - r.genesis)) }}
        />
      ) : null}
      {r.teacher != null ? <i className="t" style={{ left: at(r.teacher) } as CSSProperties} /> : null}
      {r.genesis != null ? <i className="g" style={{ left: at(r.genesis) }} /> : null}
      {r.king != null ? <i className="k" style={{ left: at(r.king) }} /> : null}
      {x != null ? <Crosshair x={value ?? x} reading={on ? undefined : `${x.toFixed(1)}%`} /> : null}
      {on && value != null ? (
        <span className={`dot-tip${value > 70 ? " left" : ""}`} style={{ left: at(value) }}>
          <b>{models[on].label}</b> {value.toFixed(1)}%
          {vs != null ? ` · ${signed(vs)} pts over ${models.genesis.label}` : ""}
        </span>
      ) : null}
    </div>
  );
}

// six benchmarks on one 0–100 scale: the original as a tick, genesis hollow, the king in brass; each line can be pointed at
export function BenchDots({
  rows,
  versus,
  king,
  models,
}: {
  rows: BenchRow[];
  versus: string;
  king: string;
  models: Record<Which, DotModel>;
}) {
  return (
    <div role="table" aria-label={`Benchmark scores of the original, ${versus} and King ${king}`}>
      <div className="dots-head" role="row">
        <span role="columnheader">BENCHMARK</span>
        <span role="columnheader" className="dots-scale" aria-hidden="true">
          {SCALE.map((v) => (
            <i key={v} style={{ left: at(v) }}>
              {v}
            </i>
          ))}
        </span>
        <span role="columnheader">ORIGINAL</span>
        <span role="columnheader">{versus.toUpperCase()}</span>
        <span role="columnheader">{king}</span>
        <span role="columnheader" title={`King minus ${versus}, in points`}>
          Δ
        </span>
      </div>
      {rows.map((r) => {
        const noisy = r.delta != null && r.error != null && Math.abs(r.delta) < r.error;
        const tone = r.delta == null ? "" : noisy ? " noisy" : r.delta > 0 ? " up" : r.delta < 0 ? " down" : "";
        return (
          <div key={r.name} className={r.unrun ? "dots-row unrun" : "dots-row"} role="row">
            <div role="rowheader">
              <div className="name">{r.name}</div>
              <div className="kind">
                {r.kind}
                {r.when === "milestone" ? " · at milestone kings" : ""}
                {r.unrun ? " · not run yet" : r.error != null ? ` · ±${r.error.toFixed(2)} pp` : ""}
              </div>
            </div>
            <Track r={r} models={models} />
            <span className="t" role="cell">
              {cell(r, "teacher")}
            </span>
            <span role="cell">{cell(r, "genesis")}</span>
            <span className="k" role="cell">
              {cell(r, "king")}
            </span>
            <span className={`d${tone}`} role="cell" title={noisy ? "within this benchmark's noise" : undefined}>
              {r.delta == null ? "—" : signed(r.delta)}
            </span>
          </div>
        );
      })}
    </div>
  );
}
