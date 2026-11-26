import { useNow } from "../../hooks/useNow";
import { useRound } from "../../hooks/useRound";
import { useStream } from "../../hooks/useStream";
import { queueView } from "../../lib/activity";
import { numeral, roundOf } from "../../lib/kings";
import { openRounds, roundFacts, roundShort } from "../../lib/rounds";
import type { QueueRow } from "../../types/feed";
import { LeadChart } from "../charts/LeadChart";
import { RegistrationChart } from "../charts/RegistrationChart";
import { Section } from "../shell/Section";
import { Loading } from "../ui/Loading";
import { DuelsTable } from "./DuelsTable";
import { QueueNow } from "./QueueNow";

export function DuelsSection() {
  const now = useNow(10_000);
  // the picked competition's duels: closed rounds keep theirs in the archive
  const { round } = useRound();
  const { feed, duels, events } = useStream(round);
  if (!feed)
    return (
      <Section id="duels" headline={<Loading height={96} />}>
        <Loading height={200} />
      </Section>
    );

  const facts = roundFacts(feed, round);
  const margin = +(facts.margin * 100).toFixed(2);
  // one queue serves every competition: each submission is tagged with its own and faces its own king
  const queue = queueView(feed.queue.rows);
  const open = openRounds(feed);
  const roundOfRow = (q: QueueRow) => (q.quant ? roundOf({ quant: q.quant, family: q.family }) : round);
  const tagFor = (q: QueueRow) => (open.length > 1 ? roundShort(roundOfRow(q)) : null);
  const kingFor = (q: QueueRow) => {
    const r = roundOfRow(q);
    const k = roundFacts(feed, r).king;
    return k ? `King ${numeral(k.name)}` : numeral("GENESIS", r);
  };

  return (
    <Section id="duels" headline={<QueueNow view={queue} kingFor={kingFor} tagFor={tagFor} />}>
      <div id="queue">
        <DuelsTable events={events} now={now} margin={margin} netuid={feed.netuid} />
      </div>

      <div className="duel-figs">
        <LeadChart key={round} duels={duels} margin={margin} now={now} />
        <RegistrationChart points={feed.registration} />
      </div>
    </Section>
  );
}
