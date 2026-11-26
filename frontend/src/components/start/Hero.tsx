import { useEffect } from "react";
import page from "../../content/page.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import model from "../../content/model.json";
import { day, hubUrl } from "../../lib/format";
import { crownedIn, liveRound, roundSpans } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";
import { KingIngot } from "./KingIngot";

type HeroText = Pick<typeof start.hero, "title" | "titleAccent"> & { pageTitle?: string };
// the title follows the live round: a round with its own in start.json gets it
const HERO_ROUNDS = start.heroRounds as Record<string, HeroText | undefined>;
// the page's title as index.html has it
const START_TITLE = document.title;

export function Hero() {
  const { state } = useFeed();
  const { recommended } = useModel("q2");
  const margin = state.data ? +(state.data.margins.kl * 100).toFixed(2) : 1.5;
  const kings = state.data?.kings ?? [];
  // before the feed loads the round is already known, so the words do not change under the reader
  const live = liveRound(kings) ?? (model.round as Quant);
  // a round just opened has no king yet: a line in the mould instead of the bar
  const from = live && !crownedIn(kings, live) ? roundSpans(kings, [live])[0].from : null;
  const h: HeroText = (live && HERO_ROUNDS[live]) || start.hero;
  useEffect(() => {
    document.title = h.pageTitle ?? START_TITLE;
  }, [h.pageTitle]);
  return (
    <header className="hero">
      <div className="hero-text">
        <div>
          <p className="label">{start.hero.eyebrow}</p>
          <h1 className="hero-title">
            {h.title}
            <br />
            <em>{h.titleAccent}</em>
          </h1>
        </div>
        <div className="hero-side">
          <p className="hero-lede">{start.hero.lede}</p>
          <p className="hero-detail">{start.hero.detail}</p>
          <div className="model-actions">
            <a className="btn primary" href={start.hero.primaryHref}>
              {start.hero.primary}
            </a>
            <a className="btn" href={recommended ? hubUrl(recommended.hf_repo) : page.links.huggingface} target="_blank" rel="noopener">
              {start.hero.secondary}
            </a>
          </div>
        </div>
      </div>
      <div className="hero-ingot">
        {live && from ? (
          <p className="ingot-waiting">{fill(start.ingot.waiting, { label: model.rounds[live].label, from: day(Date.parse(from)) })}</p>
        ) : state.data ? (
          <KingIngot kings={state.data.kings} margin={margin} />
        ) : (
          <div className="ingot" aria-hidden="true" />
        )}
      </div>
    </header>
  );
}
