import model from "../../content/model.json";
import start from "../../content/start.json";
import { fill } from "../../lib/text";
import { Section } from "../shell/Section";
import { Figure } from "../ui/Figure";
import { RunIt } from "./RunIt";
import { meta } from "./meta";

const d = start.devices;
const top = Math.max(...d.rows.map((r) => r.high ?? 0));
// whole tokens a second read best next to each other; the content keeps the measured decimals
const tps = (v: number) => Math.round(v);

// where the king runs and how fast, as bars on one scale; what is still being built has no number
export function DevicesSection() {
  return (
    <Section id="devices" meta={meta("devices")} headline={fill(d.headline, { gb: model.sizes.at(-1)!.gb })}>
      <Figure className="devices-fig" label={d.label} caption={d.source} panel={false}>
        <ul className="devices">
          {d.rows.map((r) => (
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
      <RunIt />
    </Section>
  );
}
