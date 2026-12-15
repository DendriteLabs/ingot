import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { useRound } from "../../hooks/useRound";
import { protocolSentence } from "../../lib/bench";
import { shareWords } from "../../lib/format";
import { roundFacts } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { Section } from "../shell/Section";

const m = page.method;

// how to take part, as three steps on one line, each a label and one short line with the competition's own figures;
// under them one quiet row of links: the settings every model runs with (in the link's tooltip), the dataset, the
// repo and the version for agents
export function MethodSection({ n }: { n?: string }) {
  const { state } = useFeed();
  const { round } = useRound();
  const { runs, spec } = useModel(round);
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
    <Section compact id="method" n={n}>
      <div className="method-panel">
        <ol className="method">
          {m.steps.map((s) => {
            const [before, after] = fill(s.line, rules).split("{dataset}");
            return (
              <li key={s.n}>
                <span className="method-n num" aria-hidden="true">
                  {s.n}
                </span>
                <h3>{s.title}</h3>
                <p className="method-key">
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
        <p className="method-links">
          <a className="link" href={page.links.llms} title={protocol ?? undefined}>
            {m.settings}
          </a>
          {dataset ? (
            <a className="link" href={dataset} target="_blank" rel="noopener">
              {m.datasetLink}
            </a>
          ) : null}
          <a className="link" href={page.links.github} target="_blank" rel="noopener">
            {m.repo}
          </a>
          <a className="link" href={page.links.llms}>
            {m.agents}
          </a>
        </p>
      </div>
    </Section>
  );
}
