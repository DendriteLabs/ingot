import type { ReactNode } from "react";
import page from "../../content/page.json";
import { go } from "../../hooks/useRoute";
import { duelRows } from "../../lib/duels";
import { hubUrl, signed } from "../../lib/format";
import { currentSince, kingName, roundOf } from "../../lib/kings";
import { roundShort } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { FeedState, QueueRow } from "../../types/feed";
import { Ago } from "../ui/Ago";
import { Hotkey } from "../ui/Hotkey";
import { MinerLink } from "../ui/MinerLink";

const D = page.duels;
const STAGES = D.stages as Record<string, string[]>;
const FAIL = D.failStages as Record<string, string>;
// a lead under this is a broken or far-off model: one bucket, not a number
const FAR = -50;
const MINUS = "−";

const stageOf = (state: string) => STAGES[state] ?? [state.toLowerCase(), "queued"];
const ORDER = ["coronation", "eval", "dedup", "validation"];
const newest =
  <T,>(at: (r: T) => string | null) =>
  (a: T, b: T) =>
    Date.parse(at(b) ?? "") - Date.parse(at(a) ?? "");

// the competition a row belongs to, by its short name (9B, 27B, 35B)
function Competition({ quant, family }: { quant?: string | null; family?: string | null }) {
  if (!quant) return <span className="muted">—</span>;
  return <span className="d-comp">{roundShort(roundOf({ quant, family }))}</span>;
}

// a table in a panel under its label and count; a long one scrolls inside the panel, its head staying put
function Box({
  id,
  label,
  note,
  scroll,
  children,
}: {
  id?: string;
  label: string;
  note: string;
  scroll?: boolean;
  children: ReactNode;
}) {
  return (
    <div className="fig d-fig" id={id}>
      <div className="fig-head">
        <div className="label">{label}</div>
        <div className="fig-hint">{note}</div>
      </div>
      <div className={scroll ? "d-box scroll" : "d-box"}>
        <table className="d-tbl">{children}</table>
      </div>
    </div>
  );
}

// a running eval's progress, written every 1/20th of its samples
function Progress({ row }: { row: QueueRow }) {
  if (row.eval_id == null || !row.sample_count) return null;
  if (!row.samples_done) return <span className="q-prog muted">{D.queue.loading}</span>;
  return (
    <span className="q-prog">
      <span className="bar king" aria-hidden="true">
        <i style={{ width: `${Math.min(100, (100 * row.samples_done) / row.sample_count)}%` }} />
      </span>
      <span className="num">
        {row.samples_done} / {row.sample_count}
      </span>
    </span>
  );
}

// every submission the validator is working on or has waiting, across the competitions: one queue serves them all
export function QueueTable({ rows, now, netuid }: { rows: QueueRow[]; now: number; netuid: number }) {
  const working = rows.filter((r) => stageOf(r.state)[1] === "working");
  // the furthest stage first, and inside a stage the one being worked on above those waiting for it
  const rank = (r: QueueRow) => {
    const [stage, status] = stageOf(r.state);
    return 2 * ORDER.indexOf(stage) + (status === "working" ? 0 : 1);
  };
  const shown = [...rows].sort((a, b) => rank(a) - rank(b));
  const note = rows.length
    ? fill(D.queue.count, { working: working.length, queued: rows.length - working.length })
    : D.queue.idle;
  return (
    <Box id="queue" label={D.queue.label} note={note} scroll>
      <caption className="sr-only">The queue, the furthest stage first</caption>
      <thead>
        <tr>
          <th>Stage</th>
          <th>Competition</th>
          <th>State</th>
          <th>UID</th>
          <th>Hotkey</th>
          <th className="r">Updated</th>
        </tr>
      </thead>
      <tbody>
        {shown.length ? (
          shown.map((r) => {
            const [stage, status] = stageOf(r.state);
            const on = status === "working";
            return (
              <tr key={r.id} className={on ? "working" : undefined}>
                <td>
                  <span className="d-badge">{stage}</span>
                </td>
                <td>
                  <Competition quant={r.quant} family={r.family} />
                </td>
                <td className="q-state-cell">
                  <span className={on ? "q-state on" : "q-state"}>{status}</span>
                  {on ? <Progress row={r} /> : null}
                </td>
                <td className="num">
                  <MinerLink uid={r.uid} hotkey={r.hotkey} netuid={netuid} />
                </td>
                <td>
                  <Hotkey hotkey={r.hotkey} netuid={netuid} />
                </td>
                <td className="r soft">
                  <Ago at={r.updated_at} now={now} />
                </td>
              </tr>
            );
          })
        ) : (
          <tr>
            <td colSpan={6} className="empty">
              {D.queue.idle}
            </td>
          </tr>
        )}
      </tbody>
    </Box>
  );
}

const pct = (v: number) => `${v < 0 ? MINUS : ""}${+Math.abs(v).toFixed(2)}%`;

// the finished duels of every competition, newest first; a row opens its eval
export function HistoryTable({ feed, now }: { feed: FeedState; now: number }) {
  const rows = duelRows(feed.history)
    .filter((d) => d.finished_at)
    .sort(newest((d) => d.finished_at));
  const opponents = new Map(feed.kings.map((k) => [k.id, k]));
  const open = (id: number) => go(`${page.links.evalPage}${id}`);
  return (
    <Box id="history" label={D.history.label} note={fill(D.history.count, { n: rows.length })} scroll>
      <caption className="sr-only">Finished duels, newest first</caption>
      <thead>
        <tr>
          <th>When</th>
          <th>Competition</th>
          <th>UID</th>
          <th>Hotkey</th>
          <th>vs King</th>
          <th className="r" title="(king KL − challenger KL) / king KL">
            KL margin
          </th>
          <th className="r">Needed</th>
          <th className="r">Result</th>
        </tr>
      </thead>
      <tbody>
        {rows.length ? (
          rows.map((d) => {
            const opponent = opponents.get(d.king_id);
            const opening = opponent && Date.parse(opponent.crowned_at) < currentSince(roundOf(opponent));
            return (
              <tr
                key={d.id}
                className="row-link"
                tabIndex={0}
                title="View duel"
                onClick={(ev) => {
                  // the row opens its eval, unless the click was on a link or button inside it
                  if (!(ev.target as HTMLElement).closest("a, button")) open(d.id);
                }}
                onKeyDown={(ev) => ev.target === ev.currentTarget && ev.key === "Enter" && open(d.id)}
              >
                <td className="soft">
                  <Ago at={d.finished_at} now={now} />
                </td>
                <td>
                  <Competition quant={d.quant} family={d.family} />
                </td>
                <td className="num">
                  <MinerLink uid={d.uid} hotkey={d.hotkey} netuid={feed.netuid} />
                </td>
                <td>
                  <Hotkey hotkey={d.hotkey} netuid={feed.netuid} />
                </td>
                <td className="d-king">
                  {opening ? "Opening duel" : opponent?.hf_repo ? (
                    <a href={hubUrl(opponent.hf_repo)} target="_blank" rel="noopener" title={opponent.hf_repo}>
                      {kingName(d.king, roundOf({ quant: d.quant ?? null, family: d.family }))}
                    </a>
                  ) : (
                    kingName(d.king, roundOf({ quant: d.quant ?? null, family: d.family }))
                  )}
                </td>
                <td className={`r num d-lead${d.verdict === "crowned" ? " won" : ""}`}>
                  {d.lead == null ? (
                    <span className="muted">{D.history.diverged}</span>
                  ) : d.lead < FAR ? (
                    `< ${MINUS}${-FAR}%`
                  ) : (
                    `${signed(d.lead, 2)}%`
                  )}
                </td>
                <td className="r num soft">{d.needed == null ? "—" : `≥ ${pct(d.needed)}`}</td>
                <td className="r">
                  <span className={`d-badge ${d.verdict}`}>{d.verdict}</span>
                </td>
              </tr>
            );
          })
        ) : (
          <tr>
            <td colSpan={8} className="empty">
              {D.history.empty}
            </td>
          </tr>
        )}
      </tbody>
    </Box>
  );
}

// submissions that never reached a duel, newest first, with the step that stopped them and why
export function FailsTable({ feed, now }: { feed: FeedState; now: number }) {
  const rows = [...feed.fails].sort(newest((f) => f.at));
  return (
    <Box id="failures" label={D.fails.label} note={fill(D.fails.count, { n: rows.length })} scroll>
      <caption className="sr-only">Failed submissions, newest first</caption>
      <thead>
        <tr>
          <th>When</th>
          <th>Competition</th>
          <th>UID</th>
          <th>Hotkey</th>
          <th>Reason</th>
        </tr>
      </thead>
      <tbody>
        {rows.length ? (
          rows.map((f, i) => (
            <tr key={`${f.hotkey}-${f.at}-${i}`}>
              <td className="soft">
                <Ago at={f.at} now={now} />
              </td>
              <td>
                <Competition quant={f.quant} family={f.family} />
              </td>
              <td className="num">
                <MinerLink uid={f.uid} hotkey={f.hotkey} netuid={feed.netuid} />
              </td>
              <td>
                <Hotkey hotkey={f.hotkey} netuid={feed.netuid} />
              </td>
              <td className="d-reason">
                <span className="d-code">{FAIL[f.stage] ?? f.stage.toLowerCase()}</span>
                {f.reason ?? "—"}
              </td>
            </tr>
          ))
        ) : (
          <tr>
            <td colSpan={5} className="empty">
              {D.fails.empty}
            </td>
          </tr>
        )}
      </tbody>
    </Box>
  );
}
