import page from "../../content/page.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { useRound } from "../../hooks/useRound";
import { hubUrl, shareWords } from "../../lib/format";
import { numeral } from "../../lib/kings";
import { roundFacts } from "../../lib/rounds";
import { fill } from "../../lib/text";

const c = start.closing;

// where the start page ends: one line with what taking the crown needs and pays in the picked competition, from
// the feed, and the hero's two actions again
export function ClosingSection() {
  const { state } = useFeed();
  const feed = state.data;
  const { round } = useRound();
  const { king: reigning } = useModel(round);
  const facts = feed ? roundFacts(feed, round) : null;
  const king = facts?.king ? `King ${numeral(facts.king.name, round)}` : c.genesis;
  return (
    <section className="closing" aria-labelledby="closing-h">
      <h2 id="closing-h" className="closing-text">
        {facts && feed
          ? fill(c.text, {
              margin: +(facts.margin * 100).toFixed(2),
              king,
              share: shareWords(facts.kingShare),
              days: feed.reign.reign_days,
            })
          : c.loading}
      </h2>
      <div className="model-actions">
        <a className="btn primary" href={start.hero.primaryHref}>
          {start.hero.primary}
        </a>
        <a
          className="btn"
          href={reigning ? hubUrl(reigning.hf_repo) : page.links.huggingface}
          target="_blank"
          rel="noopener"
        >
          {start.hero.secondary}
        </a>
      </div>
    </section>
  );
}
