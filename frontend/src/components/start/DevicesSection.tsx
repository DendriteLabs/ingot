import model from "../../content/model.json";
import start from "../../content/start.json";
import { useRound } from "../../hooks/useRound";
import { gb } from "../../lib/format";
import { roundModel, roundTitle } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { Section } from "../shell/Section";
import { Figure } from "../ui/Figure";
import { RunIt } from "./RunIt";
import { meta } from "./meta";

const d = start.devices;
type Row = { device: string; via: string; low: number | null; high: number | null };
type Measured = { memory: string; rows: Row[]; source: string };
const BY_ROUND = d.byRound as Record<string, Measured | undefined>;
// whole tokens a second read best next to each other; the content keeps the measured decimals
const tps = (v: number) => Math.round(v);

// where the picked competition's king runs and how fast, as bars on one scale; what is still being built has no
// number, and a model nobody has timed yet has a line saying so in place of another model's speeds
export function DevicesSection() {
  const { round } = useRound();
  const size = (model.rounds[round] as { gb?: number }).gb;
  const m = BY_ROUND[round];
  const top = Math.max(1, ...(m?.rows ?? []).map((r) => r.high ?? 0));
  const headline = `${size ? fill(d.headline, { gb: gb(size) }) : ""}${m ? ` ${m.memory}` : ""}`.trim();
  return (
    <Section compact id="devices" meta={meta("devices")} headline={headline || undefined} tag={roundTitle(round)}>
      {m ? (
        <Figure className="devices-fig" label={d.label} caption={m.source} panel={false}>
          <ul className="devices">
            {m.rows.map((r) => (
              <li key={`${r.device} ${r.via}`} className={r.high == null ? "soon" : undefined}>
                <div className="dev-name">
                  <b>{r.device}</b>
                  <span>{r.via}</span>
                </div>
                <div className="dev-bar" aria-hidden="true">
                  {r.high != null && r.low != null ? (
                    <>
                      <i style={{ width: `${(100 * r.low) / top}%` }} />
                      <i className="range" style={{ width: `${(100 * (r.high - r.low)) / top}%` }} />
                    </>
                  ) : (
                    <i className="ghost" />
                  )}
                </div>
                <div className="dev-val num">
                  {r.high == null || r.low == null ? "—" : tps(r.low) === tps(r.high) ? `≈${tps(r.high)}` : `${tps(r.low)}–${tps(r.high)}`}
                  {r.high != null ? <small> {d.unit}</small> : null}
                </div>
              </li>
            ))}
          </ul>
        </Figure>
      ) : (
        <p className="sec-none">{fill(d.none, { model: roundModel(round) })}</p>
      )}
      <RunIt round={round} />
    </Section>
  );
}
