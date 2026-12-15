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
      ? fill(perRound === 1 ? page.kings.earningOne : page.kings.earningRounds, {
          n: perRound,
          share,
          days: reign.reign_days,
        })
      : fill(page.kings.earningNote, { slots: reign.slots, share, days: reign.reign_days });
  return (
    <div className="fig" id="earning">
      <div className="fig-head">
        <div className="label">{page.kings.earning}</div>
        <div className="fig-hint">{note}</div>
      </div>
      <ol className="earn-list">
        {slots.map(({ key, round: q, king: k, unpaid, earlier, standIn }, i) => {
          const marked = perRound != null ? q === round : i === 0;
          const where = q && perRound != null ? roundShort(q) : "";
          return k ? (
            <li key={key} className={marked ? "current" : undefined}>
              <span className="earn-where">{where}</span>
              <span className="earn-who">
                {earlier ? (
                  <span className="muted">{page.kings.earlier}</span>
                ) : (
                  <a href={hubUrl(k.hf_repo)} target="_blank" rel="noopener" title={k.name}>
                    {kingName(k.name)}
                  </a>
                )}
                <span
                  className="earn-meta"
                  title={
                    standIn && q
                      ? fill(page.kings.standInTitle, { from: roundShort(standIn), to: roundShort(q) })
                      : undefined
                  }
                >
                  {standIn && q
                    ? fill(page.kings.standIn, {
                        uid: k.uid,
                        ends: until(k.ends_at, now),
                        from: roundShort(standIn),
                        to: roundShort(q),
                      })
                    : (
                      // on a narrow screen the line breaks after the uid, never inside the time
                      <>
                        <span className="nowrap">uid {k.uid} ·</span>{" "}
                        <span className="nowrap">ends {until(k.ends_at, now)}</span>
                      </>
                    )}
                </span>
              </span>
              <span className="earn-share">{Math.round(k.weight * 100)}%</span>
            </li>
          ) : (
            // nobody is paid here: the competition, that no king is earning, and why
            <li key={key} className={`open${marked ? " current" : ""}`}>
              <span className="earn-where">{where}</span>
              <span className="earn-who">
                <span className="muted">{page.kings.burns}</span>
                <span className="earn-meta">
                  {!unpaid
                    ? page.kings.noKingYet
                    : ended(unpaid.crowned_at) <= now
                      ? fill(page.kings.payEnded, {
                          king: numeral(unpaid.name, q ?? undefined),
                          days: reign.reign_days,
                          date: day(ended(unpaid.crowned_at)),
                        })
                      : fill(page.kings.payStopped, { king: numeral(unpaid.name, q ?? undefined) })}
                </span>
              </span>
              <span className="earn-share muted">—</span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
