import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { useRound } from "../../hooks/useRound";
import { protocolSentence } from "../../lib/bench";
import { datasetWords } from "../../lib/datasets";
import { shareWords } from "../../lib/format";
import { roundFacts } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { Section } from "../shell/Section";

const m = page.method;

// how to take part, as three steps on one line: each with what it comes down to in a line of its own, then the
// sentence; under them the settings every model runs with and where to read on
export function MethodSection() {
  const { state } = useFeed();
  const { round } = useRound();
  const { runs, spec, dataset: version } = useModel(round);
  const feed = state.data;
  // the rules as the validator runs them now, for the competition picked above
  const facts = feed ? roundFacts(feed, round) : null;
  const rules = {
    margin: facts ? +(facts.margin * 100).toFixed(2) : "—",
    share: facts ? shareWords(facts.kingShare) : "—",
    days: feed?.reign.reign_days ?? "—",
  };
  const dataset = feed?.links.dataset;
  const protocol = spec ? protocolSentence(runs, spec.topK) : null;
  return (
    <Section id="method">
      <div className="method-panel">
        <ol className="method">
          {m.steps.map((s) => {
            const [before, after] = fill(s.text, rules).split("{dataset}");
            return (
              <li key={s.n}>
                <span className="method-n num" aria-hidden="true">
                  {s.n}
                </span>
                <h3>{s.title}</h3>
                <p className="method-key">{fill(s.key, rules)}</p>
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
              </li>
            );
          })}
        </ol>
        <dl className="method-notes">
          {protocol ? (
            <div className="wide">
              <dt>{m.settings}</dt>
              <dd>{protocol}</dd>
            </div>
          ) : null}
          {version ? (
            <div className="wide">
              <dt>{page.dataset.method}</dt>
              <dd>{fill(page.dataset.methodText, { dataset: datasetWords(version) })}</dd>
            </div>
          ) : null}
          <div>
            <dt>{m.repo}</dt>
            <dd>
              <a className="link" href={page.links.github} target="_blank" rel="noopener">
                DendriteLabs/ingot
              </a>
            </dd>
          </div>
          <div>
            <dt>{m.agents}</dt>
            <dd>
              <a className="link" href={page.links.llms}>
                llms.txt
              </a>
            </dd>
          </div>
        </dl>
      </div>
    </Section>
  );
}
