import { useFeed } from "../../hooks/useFeed";
import { useNow } from "../../hooks/useNow";
import { Section } from "../shell/Section";
import { Loading } from "../ui/Loading";
import { FailsTable, HistoryTable, QueueTable } from "./DuelTables";

// the queue every competition shares, then the finished duels and the failures of all of them, each row naming its
// competition
export function DuelsSection({ n }: { n?: string }) {
  const now = useNow(10_000);
  const feed = useFeed().state.data;
  return (
    <Section compact id="duels" n={n}>
      {feed ? (
        <>
          <QueueTable rows={feed.queue.rows} now={now} netuid={feed.netuid} />
          <HistoryTable feed={feed} now={now} />
          <FailsTable feed={feed} now={now} />
        </>
      ) : (
        <Loading height={320} />
      )}
    </Section>
  );
}
