import page from "../../content/page.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { day } from "../../lib/format";
import { numeral } from "../../lib/kings";
import { closedRounds, crownedIn, liveRound, roundLabel, roundSpans } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { King } from "../../types/feed";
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

// the round on now, its own step, opening the dashboard
function Live({ kings }: { kings: King[] }) {
  const live = liveRound(kings);
  if (!live) return null;
  const from = roundSpans(kings, [live])[0]?.from;
  const n = crownedIn(kings, live);
  return (
    <li className="live">
      <span className="round-dot" aria-hidden="true" />
      <span className="badge">{r.statuses.live}</span>
      <h3>
        <a href={page.links.dashboard}>{fill(r.round, { label: roundLabel(live) })}</a>
      </h3>
      <p className="num">
        {from ? fill(r.since, { from: at(from) }) : null}
        <br />
        {n ? fill(r.kings, { n }) : r.noKing}
      </p>
    </li>
  );
}

// the rounds so far from the feed, the closed ones together and the live one, then what comes, named but not dated
export function RoundsSection() {
  const { state } = useFeed();
  const kings = state.data?.kings ?? [];
  return (
    <Section id="rounds" meta={meta("rounds")}>
      <ol className="rounds">
        <Closed kings={kings} />
        <Live kings={kings} />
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
