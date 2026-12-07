import model from "../../content/model.json";
import page from "../../content/page.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { useRound } from "../../hooks/useRound";
import { gb, hubUrl, shareWords } from "../../lib/format";
import { numeral } from "../../lib/kings";
import { roundFacts, roundTitle } from "../../lib/rounds";
import { fill } from "../../lib/text";

const c = start.closing;

// where the start page ends: the two things a visitor can do next, side by side, each with the picked competition's own
// figures (the margin and the reward from the feed, the file's size from the model's spec); the miner's is the
// page's primary action, as in the hero
export function ClosingSection() {
  const { state } = useFeed();
  const feed = state.data;
  const { round } = useRound();
  const { king: reigning } = useModel(round);
  const facts = feed ? roundFacts(feed, round) : null;
  const spec = model.rounds[round] as { gb?: number };
  const king = facts?.king ? `King ${numeral(facts.king.name, round)}` : c.genesis;
  return (
    <section className="closing" aria-labelledby="closing-h">
      <h2 id="closing-h" className="sr-only">
        {c.title}
      </h2>
      <div className="closing-way">
        <p className="label">
          {c.miner.label} · {roundTitle(round)}
        </p>
        <h3>{c.miner.title}</h3>
        <p>
          {facts && feed
            ? fill(c.miner.text, {
                margin: +(facts.margin * 100).toFixed(2),
                king,
                share: shareWords(facts.kingShare),
                days: feed.reign.reign_days,
              })
            : c.miner.loading}
        </p>
        <a className="btn primary" href={start.hero.primaryHref}>
          {start.hero.primary}
        </a>
      </div>
      <div className="closing-way">
        <p className="label">
          {c.user.label} · {roundTitle(round)}
        </p>
        <h3>{c.user.title}</h3>
        <p>{spec.gb ? fill(c.user.text, { gb: gb(spec.gb) }) : c.user.loading}</p>
        <a className="btn" href={reigning ? hubUrl(reigning.hf_repo) : page.links.huggingface} target="_blank" rel="noopener">
          {start.hero.secondary}
        </a>
      </div>
    </section>
  );
}
