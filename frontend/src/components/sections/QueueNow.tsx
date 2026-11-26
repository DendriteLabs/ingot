import page from "../../content/page.json";
import type { QueueView } from "../../lib/activity";
import type { QueueRow } from "../../types/feed";
import { MinerLink } from "../ui/MinerLink";

const Q = page.duels.queue;
const STAGES = page.duels.stages as Record<string, string>;
// waiting submissions named in the strip before the rest are counted
const SHOWN = 6;

interface Props {
  view: QueueView;
  // the king a submission duels, by its competition
  kingFor: (q: QueueRow) => string;
  // its competition's short name, when more than one is open
  tagFor: (q: QueueRow) => string | null;
}

// the one queue every competition shares, in a strip over the duels: the eval running now and who waits after it
export function QueueNow({ view: { run, waiting, share }, kingFor, tagFor }: Props) {
  const tag = (q: QueueRow) => {
    const t = tagFor(q);
    return t ? <span className="q-tag">{t}</span> : null;
  };
  if (!run && !waiting.length)
    return (
      <div className="queue-strip">
        <div className="q-now">
          <span className="label">{Q.idle}</span>
        </div>
      </div>
    );
  return (
    <div className="queue-strip">
      {run ? (
        <div className="q-now">
          <span className="label">{Q.now}</span>
          <span className="queue-duel">
            {tag(run)} uid <MinerLink uid={run.uid} hotkey={run.hotkey} /> <span className="muted">vs</span> {kingFor(run)}
          </span>
          {run.sample_count ? (
            <span className="q-progress">
              <span className="bar king" aria-hidden="true">
                <i style={{ width: `${100 * (share ?? 0)}%` }} />
              </span>
              <span className="num">
                {run.samples_done ?? 0}/{run.sample_count}
              </span>
            </span>
          ) : (
            <span className="muted">{Q.loading}</span>
          )}
        </div>
      ) : null}
      {waiting.length ? (
        <div className="q-next">
          <span className="label">
            {Q.next} · {waiting.length}
          </span>
          <ol className="q-list">
            {waiting.slice(0, SHOWN).map((q) => (
              <li key={q.id} title={STAGES[q.state] ?? q.state.toLowerCase()}>
                {tag(q)}
                <MinerLink uid={q.uid} hotkey={q.hotkey} />
              </li>
            ))}
            {waiting.length > SHOWN ? <li className="muted">+{waiting.length - SHOWN}</li> : null}
          </ol>
        </div>
      ) : null}
    </div>
  );
}
