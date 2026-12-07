import page from "../../content/page.json";
import { hubUrl, shareWords, stamp, until } from "../../lib/format";
import { kingName } from "../../lib/kings";
import { earningSlots } from "../../lib/reign";
import { roundFacts, roundShort } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { FeedState, Quant } from "../../types/feed";

// the kings that share the emission now: per open competition its newest kings (the shown competition's marked), or
// the newest kings overall in a feed from before competitions. A slot whose king is no longer paid names the king
// and says why; one still on its genesis says that. Either way the share burns
export function EarningSlots({ feed, round, now }: { feed: FeedState; round: Quant; now: number }) {
  const { reign } = feed;
  const { slots, perRound } = earningSlots(feed);
  const share = shareWords(roundFacts(feed, round).kingShare);
  const note =
    perRound != null
      ? fill(perRound === 1 ? page.kings.earningOne : page.kings.earningRounds, { n: perRound, share, days: reign.reign_days })
      : fill(page.kings.earningNote, { slots: reign.slots, share, days: reign.reign_days });
  return (
    <div className="fig" id="earning">
      <div className="fig-head">
        <div className="label">{page.kings.earning}</div>
        <div className="fig-note">{note}</div>
      </div>
      <ol className={perRound != null ? "slots per-round" : "slots"}>
        {slots.map(({ key, round: q, king: k, unpaid }, i) => {
          const marked = perRound != null ? q === round : i === 0;
          const where = q && perRound != null ? `${roundShort(q)} · ` : "";
          return k ? (
            <li key={key} className={`slot${marked ? " newest" : ""}`}>
              <div className="slot-top">
                <a className="slot-n" href={hubUrl(k.hf_repo)} target="_blank" rel="noopener" title={k.name}>
                  {kingName(k.name)}
                </a>
                <span className="num muted slot-share">{Math.round(k.weight * 100)}%</span>
              </div>
              <div className="slot-meta">
                {where}uid {k.uid}
                <br />
                ends {until(k.ends_at, now)}
              </div>
            </li>
          ) : unpaid ? (
            // a king holds the place but is not paid: say which, and why its share burns
            <li key={key} className={`slot open${marked ? " current" : ""}`}>
              <div className="slot-top">
                <a className="slot-n muted" href={hubUrl(unpaid.hf_repo)} target="_blank" rel="noopener" title={unpaid.name}>
                  {kingName(unpaid.name)}
                </a>
              </div>
              <div className="slot-meta">
                {where}
                {Date.parse(unpaid.crowned_at) + reign.reign_days * 86_400_000 <= now
                  ? fill(page.kings.payEnded, { date: stamp(new Date(Date.parse(unpaid.crowned_at) + reign.reign_days * 86_400_000).toISOString()), days: reign.reign_days })
                  : page.kings.payStopped}
                <br />
                {page.kings.shareBurns}
              </div>
            </li>
          ) : (
            <li key={key} className={`slot open${marked ? " current" : ""}`}>
              <div className="slot-n muted">—</div>
              <div className="slot-meta">
                {where}
                {page.kings.burns}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
