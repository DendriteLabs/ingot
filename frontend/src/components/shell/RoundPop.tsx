import page from "../../content/page.json";
import { day } from "../../lib/format";
import { numeral } from "../../lib/kings";
import { datasetWords } from "../../lib/datasets";
import { pct } from "../../lib/format";
import { closedChapters, closedRounds, crownedIn, openRounds, roundLabel, roundSlug, roundSpans } from "../../lib/rounds";
import { statusParts } from "../../lib/status";
import { fill } from "../../lib/text";
import { RoundMark } from "../ui/RoundMark";
import type { FeedState, Quant } from "../../types/feed";

const m = page.roundMenu;

// under the round button: the open rounds with the numbers the header leaves out, then the closed rounds, newest first.
// A round that ends moves from the first part to the second on its own, from the feed
export function RoundPop({
  id,
  feed,
  live,
  viewing,
  here,
  onPick,
}: {
  id: string;
  feed: FeedState;
  live: Quant;
  viewing: string;
  // the page an open competition's link picks it on
  here: string;
  onPick: () => void;
}) {
  const past = closedRounds(feed.kings);
  // the live rounds' chapters on datasets since replaced
  const chapters = closedChapters(feed);
  const open = openRounds(feed);
  // the round on screen is marked; the bare /archive shows the newest closed one
  const shown = viewing === "closed" ? (past[0]?.quant ?? null) : viewing;
  const mark = (q: string) => (shown === q ? "page" : undefined);
  return (
    <div className="round-pop" id={id}>
      <div className="round-pop-head">{m.live}</div>
      <ul>
        {open.map((q) => {
          const s = statusParts(feed, q);
          const kings = crownedIn(feed.kings, q);
          const from = roundSpans(feed.kings, [q])[0]?.from;
          // named in full, the first one too: an address without a round means the one last picked
          const href = `${here}?round=${roundSlug(q)}`;
          return (
            <li key={q}>
              <a href={href} onClick={onPick} aria-current={viewing === "live" && q === live ? "page" : undefined}>
                <span className="round-pop-name">
                  <RoundMark state="live" />
                  {fill(m.round, { label: roundLabel(q) })}
                </span>
                <span className="round-pop-tag on">{m.liveTag}</span>
                <span className="round-pop-line">
                  {kings || !from
                    ? fill(s.dataset ? page.dataset.liveLine : m.liveLine, {
                        kl: s.kl,
                        gain: s.gain ?? "—",
                        genesis: s.genesis,
                        n: kings,
                        dataset: s.dataset ?? "",
                      })
                    : fill(m.liveFresh, { from: day(Date.parse(from)) })}
                </span>
              </a>
            </li>
          );
        })}
      </ul>
      {past.length || chapters.length ? (
        <>
          <div className="round-pop-head">{m.past}</div>
          <ul>
            {chapters.map((c) => (
              <li key={c.slug}>
                <a href={`/archive/${c.slug}`} onClick={onPick} aria-current={viewing === c.slug ? "page" : undefined}>
                  <span className="round-pop-name">
                    <RoundMark state="closed" />
                    {fill(page.dataset.chapter, { label: roundLabel(c.quant), dataset: datasetWords(c.dataset) })}
                  </span>
                  <span className="round-pop-tag">{fill(m.ended, { date: day(Date.parse(c.closed)) })}</span>
                  <span className="round-pop-line">{fill(page.dataset.chapterLine, { n: c.kings, gain: c.gain != null ? pct(c.gain) : "—" })}</span>
                </a>
              </li>
            ))}
            {past.map((r) => (
              <li key={r.quant}>
                <a href={`/archive/${r.quant}`} onClick={onPick} aria-current={mark(r.quant)}>
                  <span className="round-pop-name">
                    <RoundMark state="closed" />
                    {fill(m.round, { label: roundLabel(r.quant) })}
                  </span>
                  <span className="round-pop-tag">{fill(m.ended, { date: day(Date.parse(r.closed)) })}</span>
                  <span className="round-pop-line">{fill(m.line, { n: r.kings, king: r.final ? numeral(r.final, r.quant) : "—" })}</span>
                </a>
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </div>
  );
}
