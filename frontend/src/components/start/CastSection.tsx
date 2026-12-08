import start from "../../content/start.json";
import { useRound } from "../../hooks/useRound";
import { roundTitle } from "../../lib/rounds";
import { Section } from "../shell/Section";
import { QuantCast } from "./QuantCast";
import { meta } from "./meta";

export function CastSection() {
  const c = start.cast;
  const { round } = useRound();
  return (
    <Section compact id="cast" meta={meta("cast")} headline={c.headline} tag={roundTitle(round)}>
      <div className="cast">
        <div className="cast-text">
          <ol className="cast-steps">
            {c.steps.map((s) => (
              <li key={s.n}>
                <span className="num">{s.n}</span>
                <div>
                  <h3>{s.title}</h3>
                </div>
              </li>
            ))}
          </ol>
          <a className="btn cast-cta" href={c.ctaHref}>
            {c.cta}
          </a>
        </div>
        <QuantCast key={round} round={round} />
      </div>
    </Section>
  );
}
