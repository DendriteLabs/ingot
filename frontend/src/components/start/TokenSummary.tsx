import start from "../../content/start.json";
import { fill } from "../../lib/text";
import { behind, readerName, type DemoSummary } from "../../lib/tokens";

const t = start.tokens;

// per benchmark each model's mean KL per token over the held-out steps, on that benchmark's own scale; a box holds
// the models scored on its benchmark. `best`: the king with the lowest held-out KL so far, named so when it is not
// the newest
export function TokenSummary({
  summary,
  models,
  versus,
  best,
}: {
  summary: DemoSummary[];
  models: string[];
  versus: string;
  best?: string | null;
}) {
  return (
    <div className="tok-sum">
      {summary.map((row) => {
        const scored = models.filter((m) => row.kl[m] != null);
        const low = Math.min(...scored.map((m) => row.kl[m]));
        const top = Math.max(...scored.map((m) => row.kl[m]));
        return (
          <div key={row.domain} className="tok-sum-box">
            <h3>{row.domain}</h3>
            <p className="tok-sum-note">{fill(t.sumNote, { n: row.n })}</p>
            {scored.map((m) => {
              const first = row.kl[m] === low;
              return (
                <div key={m} className={`tok-sum-row${first ? " best" : ""}`}>
                  <span className="tok-sum-name">
                    {readerName(m, versus)}
                    {/* one note a row: the best king is named so, any other says how far behind the box's lowest it is */}
                    {m === best ? (
                      <small className="tok-sum-tag" title={t.bestTitle}>
                        {" "}
                        {t.bestTag}
                      </small>
                    ) : first ? null : (
                      <small className="num"> +{behind(row.kl[m], low).toFixed(0)}%</small>
                    )}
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
