import model from "../../content/model.json";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { useRound } from "../../hooks/useRound";
import { protocolSentence } from "../../lib/bench";
import { roundFacts } from "../../lib/rounds";
import { fill } from "../../lib/text";

const m = page.method;

export function MethodSection() {
  const { state } = useFeed();
  const { runs } = useModel("q2");
  const { round } = useRound();
  const feed = state.data;
  // the rules as the validator runs them now, for the competition picked above
  const facts = feed ? roundFacts(feed, round) : null;
  const rules = {
    margin: facts ? +(facts.margin * 100).toFixed(2) : "—",
    share: facts ? Math.round(facts.kingShare * 100) : "—",
    days: feed?.reign.reign_days ?? "—",
  };
  const dataset = feed?.links.dataset;
  const protocol = protocolSentence(runs, model.bench.topK);
  return (
    <section className="sec" id="method" aria-labelledby="method-h">
      <div className="sec-label">
        <h2 id="method-h">{m.title}</h2>
      </div>
      <div className="method">
        {m.steps.map((s) => {
          const [before, after] = fill(s.text, rules).split("{dataset}");
          return (
            <div key={s.n}>
              <h3>
                <span className="num">{s.n}</span>
                {s.title}
              </h3>
              <p>
                {before}
                {after == null ? null : dataset ? (
                  <a className="link" href={dataset} target="_blank" rel="noopener">
                    {m.dataset}
                  </a>
                ) : (
                  m.dataset
                )}
                {after}
              </p>
            </div>
          );
        })}
      </div>
      <div className="method-notes">
        {protocol ? <p>{protocol}</p> : null}
        <p>
          {m.repo}{" "}
          <a className="link" href={page.links.github} target="_blank" rel="noopener">
            DendriteLabs/ingot
          </a>
        </p>
        <p>
          {m.agents}{" "}
          <a className="link" href={page.links.llms}>
            llms.txt
          </a>
        </p>
      </div>
    </section>
  );
}
