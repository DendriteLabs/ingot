import model from "../../content/model.json";
import start from "../../content/start.json";
import { fill } from "../../lib/text";
import { behind, readerName, type KlDemo } from "../../lib/tokens";

const t = start.tokens;
const versus = model.rounds.q2.versus;

// per benchmark each model's mean KL per token over the held-out steps, on that benchmark's own scale
export function TokenSummary({ demo }: { demo: KlDemo }) {
  const models = demo.summary_models ?? demo.models;
  return (
    <div className="tok-sum">
      {demo.summary.map((row) => {
        const best = Math.min(...models.map((m) => row.kl[m]));
        const top = Math.max(...models.map((m) => row.kl[m]));
        return (
          <div key={row.domain} className="tok-sum-box">
            <h3>{row.domain}</h3>
            <p className="tok-sum-note">{fill(t.sumNote, { n: row.n })}</p>
            {models.map((m) => {
              const first = row.kl[m] === best;
              return (
                <div key={m} className={`tok-sum-row${first ? " best" : ""}`}>
                  <span className="tok-sum-name">
                    {readerName(m, versus)}
                    {first ? null : <small className="num"> +{behind(row.kl[m], best).toFixed(0)}%</small>}
                  </span>
                  <span className={`bar${first ? " king" : ""}`} aria-hidden="true">
                    <i style={{ width: `${(100 * row.kl[m]) / top}%` }} />
                  </span>
                  <span className="num">{row.kl[m].toFixed(3)}</span>
                </div>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}
