import page from "../../content/page.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { day } from "../../lib/format";
import { numeral } from "../../lib/kings";
import { closedRounds, crownedIn, openRounds, roundLabel, roundSlug, roundSpans } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { FeedState, King } from "../../types/feed";
import { Section } from "../shell/Section";
import { meta } from "./meta";

const r = start.rounds;
const at = (iso: string) => day(Date.parse(iso));

// every closed round in one step, oldest first, each opening its page in the archive: the timeline keeps its length
// as rounds close
function Closed({ kings }: { kings: King[] }) {
  const rounds = closedRounds(kings).reverse();
  if (!rounds.length) return null;
  return (
    <li className="done">
      <span className="round-dot" aria-hidden="true" />
      <span className="badge">{r.statuses.done}</span>
      <ul className="round-list">
        {rounds.map((c) => (
          <li key={c.quant}>
            <h3>
              <a href={`/archive/${c.quant}`}>{fill(r.round, { label: roundLabel(c.quant) })}</a>
            </h3>
            <p className="num">
              {fill(r.span, { from: at(c.from), to: at(c.closed) })}
              <br />
              {fill(r.final, { n: c.kings, king: c.final ? numeral(c.final, c.quant) : "—" })}
            </p>
          </li>
        ))}
      </ul>
    </li>
  );
}

// the competitions open now in one step, each opening its dashboard
function Live({ feed }: { feed: FeedState }) {
  const open = openRounds(feed);
  if (!open.length) return null;
  return (
    <li className="live">
      <span className="round-dot" aria-hidden="true" />
      <span className="badge">{r.statuses.live}</span>
      <ul className="round-list">
        {open.map((q) => {
          const from = roundSpans(feed.kings, [q])[0]?.from;
          const n = crownedIn(feed.kings, q);
          return (
            <li key={q}>
              <h3>
                <a href={`${page.links.dashboard}?round=${roundSlug(q)}`}>{fill(r.round, { label: roundLabel(q) })}</a>
              </h3>
              <p className="num">
                {from ? fill(r.since, { from: at(from) }) : null}
                <br />
                {n ? fill(r.kings, { n }) : r.noKing}
              </p>
            </li>
          );
        })}
      </ul>
    </li>
  );
}

// every round so far from the feed, whatever competition the page shows: the closed ones together, the open ones
// together, then what comes, named but not dated
export function RoundsSection() {
  const { state } = useFeed();
  const kings = state.data?.kings ?? [];
  return (
    <Section compact id="rounds" meta={meta("rounds")}>
      <ol className="rounds">
        <Closed kings={kings} />
        {state.data ? <Live feed={state.data} /> : null}
        {r.items.map((item) => (
          <li key={item.id} className={item.status}>
            <span className="round-dot" aria-hidden="true" />
            <span className="badge">{r.statuses[item.status as keyof typeof r.statuses]}</span>
            <h3>{"href" in item && item.href ? <a href={item.href}>{item.title}</a> : item.title}</h3>
            <p>{item.text}</p>
          </li>
        ))}
      </ol>
    </Section>
  );
}
