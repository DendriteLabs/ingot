import { useEffect, useRef } from "react";
import page from "../../content/page.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { useQueryParam } from "../../hooks/useQueryParam";
import { useRound } from "../../hooks/useRound";
import model from "../../content/model.json";
import { day, hubUrl } from "../../lib/format";
import { crownedIn, liveRound, roundFacts, roundSlug, roundSpans, roundTitle } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";
import { KingIngot } from "./KingIngot";
import { OpenRounds } from "./OpenRounds";

type HeroText = Pick<typeof start.hero, "title" | "titleAccent"> & { pageTitle?: string };
// the title follows the live round: a round with its own in start.json gets it
const HERO_ROUNDS = start.heroRounds as Record<string, HeroText | undefined>;
// the page's title as index.html has it
const START_TITLE = document.title;

export function Hero() {
  const { state } = useFeed();
  const { round } = useRound();
  // the bar's scale, to compare the two: the whole way to the original, or (?bar=zoom) its first part
  const [bar] = useQueryParam("bar");
  const { king } = useModel(round);
  const facts = state.data ? roundFacts(state.data, round) : null;
  const margin = facts ? +(facts.margin * 100).toFixed(2) : 1.5;
  const kings = state.data?.kings ?? [];
  // the first bar is cast king by king; a bar switched to stands cast, and fades in
  const first = useRef(round);
  const switched = useRef(false);
  if (round !== first.current) switched.current = true;
  // before the feed loads the round is already known, so the words do not change under the reader
  const live = liveRound(kings) ?? (model.round as Quant);
  // a round just opened has no king yet: a line in the mould instead of the bar
  const from = !crownedIn(kings, round) ? (roundSpans(kings, [round])[0]?.from ?? null) : null;
  const h: HeroText = (live && HERO_ROUNDS[live]) || start.hero;
  useEffect(() => {
    document.title = h.pageTitle ?? START_TITLE;
  }, [h.pageTitle]);
  return (
    <header className="hero">
      <div className="hero-text">
        <div>
          <p className="round-eyebrow">{start.hero.eyebrow}</p>
          <h1 className="round-title">
            {h.title}
            <br />
            <span className="ink">{h.titleAccent}</span>
          </h1>
        </div>
        <div className="hero-side">
          <p className="hero-lede">{start.hero.lede}</p>
          <div className="model-actions">
            <a className="btn primary" href={start.hero.primaryHref}>
              {start.hero.primary}
            </a>
            <a
              className="btn"
              href={king ? hubUrl(king.hf_repo) : page.links.huggingface}
              target="_blank"
              rel="noopener"
            >
              {start.hero.secondary}
            </a>
          </div>
        </div>
      </div>
      <OpenRounds />
      <div className="hero-ingot" role="tabpanel" aria-labelledby={`round-tab-${roundSlug(round)}`}>
        <p className="hero-ingot-name label">{roundTitle(round)}</p>
        {state.data && from ? (
          <p className="ingot-waiting">{fill(start.ingot.waiting, { margin, from: day(Date.parse(from)) })}</p>
        ) : state.data ? (
          <KingIngot
            key={round}
            kings={state.data.kings}
            margin={margin}
            round={round}
            datasets={state.data.datasets}
            settled={switched.current}
            zoom={bar === "zoom"}
          />
        ) : state.error ? (
          // no feed and nothing kept from an earlier visit: the mould, with a line saying so
          <p className="ingot-waiting">{page.loading.failed}</p>
        ) : (
          <div className="king-ingot waiting" aria-hidden="true">
            <div className="ingot" />
          </div>
        )}
      </div>
    </header>
  );
}
