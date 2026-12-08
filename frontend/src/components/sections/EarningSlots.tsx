import page from "../../content/page.json";
import { day, hubUrl, shareWords, until } from "../../lib/format";
import { kingName, numeral } from "../../lib/kings";
import { earningSlots } from "../../lib/reign";
import { roundFacts, roundShort } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { FeedState, Quant } from "../../types/feed";

// the kings that share the emission now: per open competition its newest kings (the shown competition's marked), or
// the newest kings overall in a feed from before competitions. A slot nobody is paid in is empty: a dash,
// the competition, that no king is earning, and a quiet line with the reason
export function EarningSlots({ feed, round, now }: { feed: FeedState; round: Quant; now: number }) {
  const { reign } = feed;
  const ended = (crowned: string) => Date.parse(crowned) + reign.reign_days * 86_400_000;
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
        {slots.map(({ key, round: q, king: k, unpaid, earlier }, i) => {
          const marked = perRound != null ? q === round : i === 0;
          const where = q && perRound != null ? `${roundShort(q)} · ` : "";
          return k ? (
            <li key={key} className={`slot${marked ? " newest" : ""}`}>
              <div className="slot-top">
                {earlier ? (
                  <span className="slot-n muted">{page.kings.earlier}</span>
                ) : (
                  <a className="slot-n" href={hubUrl(k.hf_repo)} target="_blank" rel="noopener" title={k.name}>
                    {kingName(k.name)}
                  </a>
                )}
                <span className="num muted slot-share">{Math.round(k.weight * 100)}%</span>
              </div>
              <div className="slot-meta">
                {where}uid {k.uid}
                <br />
                ends {until(k.ends_at, now)}
              </div>
            </li>
          ) : (
            // nobody is paid here: an empty slot, and under it why
            <li key={key} className={`slot open${marked ? " current" : ""}`}>
              <div className="slot-n muted">—</div>
              <div className="slot-meta">
                {where}
                {page.kings.burns}
                <small className="slot-why">
                  {!unpaid
                    ? page.kings.noKingYet
                    : ended(unpaid.crowned_at) <= now
                      ? fill(page.kings.payEnded, { king: numeral(unpaid.name, q ?? undefined), days: reign.reign_days, date: day(ended(unpaid.crowned_at)) })
                      : fill(page.kings.payStopped, { king: numeral(unpaid.name, q ?? undefined) })}
                </small>
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
