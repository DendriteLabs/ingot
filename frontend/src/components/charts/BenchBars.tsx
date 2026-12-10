import type { CSSProperties } from "react";
import type { BenchRow, Which } from "../../hooks/useBenchRows";
import { hubUrl } from "../../lib/format";
import type { DotModel } from "./BenchDots";

const WHICH: Which[] = ["teacher", "genesis", "king"];
const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(1)}`;

// one benchmark: the original, genesis and the picked king as bars on the card's own scale (0 to the highest of the
// three), so the step between them can be read; a line at genesis's height across; each bar opens its model
function Card({ r, models }: { r: BenchRow; models: Record<Which, DotModel> }) {
  const top = Math.max(...WHICH.map((w) => r[w] ?? 0), 1);
  const height = (v: number | null) => `${v == null ? 0 : (100 * v) / top}%`;
  const noisy = r.delta != null && r.error != null && Math.abs(r.delta) < r.error;
  const headroom = r.teacher != null && r.genesis != null ? r.teacher - r.genesis : null;
  return (
    <li className="bench-card">
      <div className="bench-card-head">
        <span className="bench-card-name">{r.name}</span>
        <span className="bench-card-kind">
          {r.kind}
          {r.error ? <span>±{r.error.toFixed(1)}</span> : null}
        </span>
      </div>
      <div className="bench-card-body">
        <div className="bench-card-values">
          {WHICH.map((w) => (
            <span key={w} className={`v ${w}`}>
              {r[w] != null ? r[w]!.toFixed(1) : r.running[w] ? <i title={r.running[w]}>running</i> : "—"}
              <small className={w === "king" && noisy ? "noisy" : undefined}>
                {w === "teacher" && headroom != null
                  ? signed(headroom)
                  : w === "king" && r.delta != null
                    ? signed(r.delta)
                    : " "}
              </small>
            </span>
          ))}
        </div>
        <div className="bench-card-bars" style={{ "--base": height(r.genesis) } as CSSProperties}>
          {WHICH.map((w) => (
            <a
              key={w}
              className={`bench-bar ${w}`}
              href={hubUrl(models[w].repo)}
              target="_blank"
              rel="noopener"
              tabIndex={-1}
              aria-hidden="true"
              title={`${models[w].label}${r[w] != null ? `: ${r[w]!.toFixed(1)}%` : ""}`}
            >
              {r[w] != null ? <i style={{ height: height(r[w]) }} /> : null}
            </a>
          ))}
        </div>
        <div className="bench-card-labels">
          {WHICH.map((w) => (
            <a
              key={w}
              className={w}
              href={hubUrl(models[w].repo)}
              target="_blank"
              rel="noopener"
              title={`${models[w].repo.split("/").pop()} on Hugging Face`}
            >
              <b>
                {models[w].lead ? <span className="tail">{models[w].lead}</span> : null}
                {models[w].label}
                {models[w].tail ? <span className="tail">{models[w].tail}</span> : null}
              </b>
              {models[w].sub ? <small>{models[w].sub}</small> : null}
            </a>
          ))}
        </div>
      </div>
    </li>
  );
}

// the competition's benchmarks as cards: one row of up to five, else two rows, the second's cards widened to fill it; the
// ones nobody has run yet are left out
export function BenchBars({ rows, models }: { rows: BenchRow[]; models: Record<Which, DotModel> }) {
  const shown = rows.filter((r) => !r.unrun);
  const cols = shown.length <= 5 ? shown.length : Math.ceil(shown.length / 2);
  return (
    <ul className="bench-cards" style={{ "--cols": Math.max(1, cols) } as CSSProperties} aria-label="Benchmark scores">
      {shown.map((r) => (
        <Card key={r.name} r={r} models={models} />
      ))}
    </ul>
  );
}
