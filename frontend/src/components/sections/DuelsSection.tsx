import { useState } from "react";
import { useFeed } from "../../hooks/useFeed";
import { useNow } from "../../hooks/useNow";
import { useRound } from "../../hooks/useRound";
import { currentSince, roundOf } from "../../lib/kings";
import { roundShort } from "../../lib/rounds";
import type { FeedState, QueueRow } from "../../types/feed";
import { Section } from "../shell/Section";
import { Loading } from "../ui/Loading";
import { Seg } from "../ui/Seg";
import { FailsTable, HistoryTable, QueueTable } from "./DuelTables";

type Activity = "queue" | "history" | "fails";
type Submission = Pick<QueueRow, "family" | "quant">;

function Submissions({ feed }: { feed: FeedState }) {
  const now = useNow(10_000);
  const { round, open } = useRound();
  const [only, setOnly] = useState(false);
  const [view, setView] = useState<Activity | null>(() => window.location.hash === "#duels" ? "history" : null);
  const matches = (row: Submission, time: string) => {
    const q = roundOf({ quant: row.quant ?? null, family: row.family });
    if (row.quant && (!open.includes(q) || Date.parse(time) < currentSince(q))) return false;
    return !only || q === round;
  };
  const queue = feed.queue.rows.filter((r) => matches(r, r.created_at));
  const history = feed.history.filter((r) => r.won != null && r.finished_at && matches(r, r.finished_at));
  const fails = feed.fails.filter((r) => matches(r, r.at));
  const options = [
    { value: "queue", label: "Queue", count: queue.length },
    { value: "history", label: "Duels", count: history.length },
    { value: "fails", label: "Failures", count: fails.length },
  ] as const;
  const active = view ?? options.find((o) => o.count)?.value ?? "queue";
  const stage = options.find((o) => o.value === active)!;
  return (
    <>
      <div className="activity-tools">
        <Seg<Activity> label="Submission stage" options={[...options]} value={active} onChange={setView} />
        <label className="activity-filter">
          <input type="checkbox" checked={only} onChange={(e) => { setOnly(e.target.checked); setView(null); }} />
          {roundShort(round)} only
        </label>
      </div>
      {!stage.count && only ? (
        <p className="sec-none" role="status">No matching submissions in {stage.label.toLowerCase()}.</p>
      ) : active === "queue" ? (
        <QueueTable rows={queue} now={now} netuid={feed.netuid} />
      ) : active === "history" ? (
        <HistoryTable feed={{ ...feed, history }} now={now} />
      ) : (
        <FailsTable feed={{ ...feed, fails }} now={now} />
      )}
    </>
  );
}

export function DuelsSection({ n }: { n?: string }) {
  const { state } = useFeed();
  return (
    <Section compact id="duels" n={n}>
      {state.data ? <Submissions feed={state.data} /> : <Loading height={320} failed={!!state.error} />}
    </Section>
  );
}
