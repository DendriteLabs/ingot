import type { MouseEvent } from "react";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useRound } from "../../hooks/useRound";
import { hubUrl, pct } from "../../lib/format";
import { baselineOf, kingName } from "../../lib/kings";
import {
  competitionOf,
  formatsDiffer,
  roundFacts,
  roundFormat,
  roundLabel,
  roundModel,
  roundSlug,
} from "../../lib/rounds";
import { fill } from "../../lib/text";
import model from "../../content/model.json";
import type { Quant } from "../../types/feed";

const t = page.roundTabs;
const B = page.kings.beat;
const H = page.dashHead;

// the dashboard's head: the page's title on the left; on the right a card with the open competitions as tabs (a third
// each) and the picked one's king to beat, how far it has come and what takes its crown. A pick switches every section
// below. Before the feed the card holds its place, empty
export function RoundHead() {
  const { state } = useFeed();
  const { round, open, pick } = useRound();
  const feed = state.data;
  const go = (e: MouseEvent<HTMLAnchorElement>, q: Quant) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
    e.preventDefault();
    pick(q);
  };
  const f = feed ? roundFacts(feed, round) : null;
  // the king to beat: the newest king, or while there is none genesis, each linked to its repo
  const name = kingName(f?.king?.name ?? "GENESIS", round);
  const repo = feed ? (f?.king?.hf_repo ?? competitionOf(feed, round)?.genesis) : null;
  // a competition held to a memory cap says so in the sentence; an older one names its weights' format
  const cap = (model.rounds as Record<string, { cap?: string }>)[round]?.cap;
  return (
    <div className="round-head">
      <div className="round-intro">
        <p className="round-eyebrow">{H.eyebrow}</p>
        <h1 className="round-title">
          {H.title} <span className="ink">{H.live}</span>
        </h1>
        <p className="round-lede">
          <b>{roundModel(round)}</b>
          {cap ? fill(H.ledeCap, { cap }) : ` ${fill(H.lede, { format: roundFormat(round).toLowerCase() })}`}
        </p>
      </div>
      {!f ? (
        <div className="round-card waiting" aria-hidden="true" />
      ) : (
        <div className="round-card">
          {open.length > 1 ? (
            <div className="round-tabs" role="tablist" aria-label={t.label}>
              {open.map((q) => (
                <a
                  key={q}
                  role="tab"
                  aria-selected={q === round}
                  className={q === round ? "round-tab on" : "round-tab"}
                  href={`/dashboard?round=${roundSlug(q)}`}
                  onClick={(e) => go(e, q)}
                >
                  <span className="round-tab-name">{roundModel(q)}</span>
                  {formatsDiffer(open) ? <span className="round-tab-format">{roundFormat(q)}</span> : null}
                </a>
              ))}
            </div>
          ) : null}
          <div role={open.length > 1 ? "tabpanel" : undefined} aria-label={roundLabel(round)}>
            <dl className="beat">
              <dt>{B.label}</dt>
              <dd className="beat-name">
                {repo ? (
                  <a href={hubUrl(repo)} target="_blank" rel="noopener" title={`${name} on Hugging Face`}>
                    {name}
                  </a>
                ) : (
                  name
                )}
              </dd>
            </dl>
            <dl className="beat-facts">
              <div className="beat-fact wide">
                <dt title={fill(page.gain.title, { genesis: baselineOf(round) })}>
                  <span>{fill(B.gain, { genesis: baselineOf(round).replaceAll(" ", "\u00a0") })}</span>
                  <span>{B.gainOn}</span>
                </dt>
                <dd className="beat-value">{f.standing ? pct(f.standing.gain) : "—"}</dd>
              </div>
              <div className="beat-fact">
                <dt>{B.win}</dt>
                <dd className="beat-value">{fill(B.need, { margin: +(f.margin * 100).toFixed(2) })}</dd>
              </div>
            </dl>
          </div>
        </div>
      )}
    </div>
  );
}
