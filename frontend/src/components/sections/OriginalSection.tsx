import page from "../../content/page.json";
import { useNow } from "../../hooks/useNow";
import { useTeacherClock, useTeacherHeads } from "../../hooks/useTeacherClock";
import { day, hubUrl } from "../../lib/format";
import { countdown, rotationOf, slotLabel } from "../../lib/teacher";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";
import { Section } from "../shell/Section";
import { Loading } from "../ui/Loading";

const O = page.original;

// Affine's mark, drawn in the text's colour
function AffineMark({ size = 36 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      stroke="currentColor"
      role="img"
      aria-label={O.logo}
    >
      <circle cx="14" cy="14" r="13" strokeWidth="1.3" />
      <path d="M14 1 25.258 20.5H2.742Z" strokeWidth="1.15" strokeLinejoin="bevel" />
      <path d="M8.5 20.5v-11h11v11" strokeWidth="1.05" strokeLinejoin="miter" strokeLinecap="butt" />
      <circle cx="14" cy="15" r="5.45" strokeWidth="1.05" />
    </svg>
  );
}

// a competition whose original is another subnet's model that keeps improving: whose it is and how it moves on, then
// the clock to the next slot a new version can take over at, and the versions so far, the one in force marked
export function OriginalSchedule({ round }: { round: Quant }) {
  const rotation = rotationOf(round);
  const heads = useTeacherHeads(round);
  const clock = useTeacherClock(round, heads);
  const now = useNow(30_000);
  if (!rotation) return null;
  const days = rotation.weekdays.map((d) => ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][d]);
  const rule = fill(O.rule, { days: days.join(" and "), hour: rotation.hour, hours: rotation.noticeHours });
  const done = clock ? Math.min(1, Math.max(0, (now - clock.since) / (clock.slot - clock.since))) : 0;
  return (
    <div className="orig">
      <div className="orig-about">
        <a className="orig-brand" href={rotation.sourceUrl} target="_blank" rel="noopener">
          <AffineMark />
          <span>{rotation.source}</span>
        </a>
        <p className="orig-lede">{O.lede}</p>
        <p className="orig-rule">{rule}</p>
        <p className="orig-links">
          <a href={rotation.sourceUrl} target="_blank" rel="noopener">
            {O.site} ↗
          </a>
          <a href={hubUrl(rotation.repo)} target="_blank" rel="noopener">
            {O.mirror} ↗
          </a>
        </p>
      </div>
      {!clock ? (
        <Loading height={220} />
      ) : (
        <div className={clock.next ? "orig-clock announced" : "orig-clock"}>
          <div className="orig-next">
            <span className="label">{clock.next ? fill(O.nextAnnounced, { name: clock.next.name }) : O.next}</span>
            <time className="orig-left" dateTime={new Date(clock.slot).toISOString()}>
              {countdown(clock.slot - now)}
            </time>
            <div className="orig-track" role="presentation">
              <span style={{ width: `${(done * 100).toFixed(2)}%` }} />
            </div>
            <span className="orig-when">{fill(O.at, { when: slotLabel(clock.slot) })}</span>
          </div>
          <div className="orig-versions">
            <span className="label">{O.versions}</span>
            <ol>
              {[...(heads ?? [])].reverse().map((h) => {
                const live = clock.current?.revision === h.revision;
                const ahead = h.from > now;
                return (
                  <li key={h.revision} className={live ? "live" : ahead ? "ahead" : undefined}>
                    <a href={`${hubUrl(rotation.repo)}/tree/${h.revision}`} target="_blank" rel="noopener">
                      {h.name}
                    </a>
                    <span>
                      {ahead
                        ? `${fill(O.from, { when: slotLabel(h.from) })} · ${O.announced}`
                        : live
                          ? fill(O.now, { date: day(h.from) })
                          : day(h.from)}
                    </span>
                  </li>
                );
              })}
            </ol>
          </div>
        </div>
      )}
    </div>
  );
}

export function OriginalSection({ round, n }: { round: Quant; n: string }) {
  if (!rotationOf(round)) return null;
  return (
    <Section compact id="original" meta={{ id: "original", n, title: O.title }}>
      <OriginalSchedule round={round} />
    </Section>
  );
}
