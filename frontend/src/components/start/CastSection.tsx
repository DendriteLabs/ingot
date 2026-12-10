import start from "../../content/start.json";
import { useRound } from "../../hooks/useRound";
import { Section } from "../shell/Section";
import { QuantCast } from "./QuantCast";
import { meta } from "./meta";

// what the subnet does for a model's owner, in three steps beside the figure of a weight block going ternary
export function CastSection() {
  const c = start.cast;
  const { round } = useRound();
  return (
    <Section compact id="cast" meta={meta("cast")}>
      <div className="cast">
        <div className="cast-text">
          <p className="label cast-label">{c.label}</p>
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
          <div className="cast-foot">
            <a className="btn cast-cta" href={c.ctaHref}>
              {c.cta}
            </a>
          </div>
        </div>
        <QuantCast key={round} round={round} />
      </div>
    </Section>
  );
}
