import { useMemo, useState } from "react";
import { go } from "../../hooks/useRoute";
import page from "../../content/page.json";
import { useTable, type Column } from "../../hooks/useTable";
import { signed } from "../../lib/format";
import { numeral } from "../../lib/kings";
import type { EventKind, StreamEvent } from "../../lib/stream";
import { fill } from "../../lib/text";
import { Ago } from "../ui/Ago";
import { Hotkey } from "../ui/Hotkey";
import { MinerLink } from "../ui/MinerLink";
import { Search } from "../ui/Search";
import { Seg } from "../ui/Seg";
import { SortHead, type HeadCol } from "../ui/SortHead";
import { TableFoot } from "../ui/TableFoot";

type Filter = "all" | "crowned" | "lost" | "failed";
const FAIL = page.duels.failStages as Record<string, string>;

const SORTS: Column<StreamEvent>[] = [
  { key: "when", value: (e) => e.at },
  { key: "uid", value: (e) => e.uid, first: "asc" },
  { key: "lead", value: (e) => e.lead },
];
const search = (e: StreamEvent) => [e.uid, e.hotkey, e.king, e.king ? numeral(e.king) : null, e.reason, e.stage ? FAIL[e.stage] : null];
const COLS: HeadCol[] = [
  { key: "when", label: "When", sortable: true },
  { key: "uid", label: "UID", sortable: true },
  { key: "hotkey", label: "Hotkey", className: "col-hotkey" },
  { key: "king", label: "vs King" },
  { key: "lead", label: "", sortable: true, right: true, title: "How far the challenger got under the king's KL, in % of it" },
  { key: "result", label: "Result", right: true },
];

const matches = (e: StreamEvent, f: Filter) => f === "all" || e.kind === f || (f === "lost" && e.kind === "diverged");
const RESULT: Record<EventKind, string> = { crowned: "crowned", lost: "lost", diverged: "lost", failed: "failed" };

// what a row shows under the margin: the lead, or why there is none
function Margin({ e }: { e: StreamEvent }) {
  if (e.lead != null) return <>{signed(e.lead, 2)}%</>;
  const why = e.kind === "failed" ? (e.stage ? FAIL[e.stage] : "failed") : "diverged";
  return (
    <span className="muted" title={e.reason ?? undefined}>
      {why}
    </span>
  );
}

// every finished duel and failure, newest first, with the columns theingot.ai's history has; filters and search on top
export function DuelsTable({ events, now, margin, netuid }: { events: StreamEvent[]; now: number; margin: number; netuid: number }) {
  const [filter, setFilter] = useState<Filter>("all");
  const shown = useMemo(() => events.filter((e) => matches(e, filter)), [events, filter]);
  const t = useTable(shown, { columns: SORTS, search, initial: { key: "when", dir: "desc" }, pageSize: 15 });
  const cols = COLS.map((c) => (c.key === "lead" ? { ...c, label: fill(page.duels.leadHead, { margin }) } : c));
  const count = (f: Filter) => events.filter((e) => matches(e, f)).length;

  return (
    <div className="fig">
      <div className="fig-head">
        <div className="label">{page.duels.table}</div>
        <div className="fig-tools">
          <Seg
            label="Event"
            value={filter}
            onChange={setFilter}
            options={(["all", "crowned", "lost", "failed"] as Filter[]).map((f) => ({
              value: f,
              label: f[0].toUpperCase() + f.slice(1),
              count: count(f),
            }))}
          />
          <Search value={t.query} onChange={t.setQuery} placeholder={page.duels.search} />
        </div>
      </div>
      <div className="table-scroll">
        <table className="tbl history">
          <caption className="sr-only">Duels and failures, newest first</caption>
          <SortHead cols={cols} sort={t.sort} onSort={t.sortBy} />
          <tbody>
            {t.rows.length ? (
              t.rows.map((e) => (
                <tr
                  key={e.key}
                  className={`${e.kind === "crowned" ? "crowned" : ""}${e.evalId != null ? " row-link" : ""}`}
                  title={e.evalId != null ? `Open eval ${e.evalId}` : (e.reason ?? undefined)}
                  onClick={(ev) => {
                    // the row opens its eval, unless the click was on a link or button inside it
                    if (e.evalId == null || (ev.target as HTMLElement).closest("a, button")) return;
                    go(`${page.links.evalPage}${e.evalId}`);
                  }}
                >
                  <td className="soft">
                    <Ago at={e.at} now={now} />
                  </td>
                  <td className="num">
                    <MinerLink uid={e.uid} hotkey={e.hotkey} />
                  </td>
                  <td className="col-hotkey">
                    <Hotkey hotkey={e.hotkey} netuid={netuid} />
                  </td>
                  <td>{e.king ?? <span className="muted">—</span>}</td>
                  <td className="r num margin">
                    <Margin e={e} />
                  </td>
                  <td className="r">
                    {e.kind === "crowned" ? (
                      <span className="chip">crowned</span>
                    ) : (
                      <span className={`result ${RESULT[e.kind]}`}>{RESULT[e.kind]}</span>
                    )}
                  </td>
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan={COLS.length} className="empty">
                  {page.duels.empty}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <TableFoot shown={t.rows.length} matched={t.matched} total={t.total} more={t.more} />
    </div>
  );
}
