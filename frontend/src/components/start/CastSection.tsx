import start from "../../content/start.json";
import { Section } from "../shell/Section";
import { QuantCast } from "./QuantCast";
import { meta } from "./meta";

export function CastSection() {
  const c = start.cast;
  return (
    <Section id="cast" meta={meta("cast")} headline={c.headline}>
      <div className="cast">
        <div className="cast-text">
          <ol className="cast-steps">
            {c.steps.map((s) => (
              <li key={s.n}>
                <span className="num">{s.n}</span>
                <div>
                  <h3>{s.title}</h3>
                  <p>{s.text}</p>
                </div>
              </li>
            ))}
          </ol>
          <div className="cast-cta">
            <a className="btn" href={c.ctaHref}>
              {c.cta}
            </a>
          </div>
        </div>
        <QuantCast />
      </div>
    </Section>
  );
}
