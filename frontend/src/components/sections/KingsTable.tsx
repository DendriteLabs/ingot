import { useMemo } from "react";
import page from "../../content/page.json";
import type { KingRow } from "../../hooks/useKingRows";
import { useTable, type Column } from "../../hooks/useTable";
import { datasetShort, type Chapter } from "../../lib/datasets";
import { hubUrl, int, kl, pct, signed } from "../../lib/format";
import { baselineOf, numeral, roundOf } from "../../lib/kings";
import { fill } from "../../lib/text";
import { Ago } from "../ui/Ago";
import { Hotkey } from "../ui/Hotkey";
import { Search } from "../ui/Search";
import { SortHead, type HeadCol } from "../ui/SortHead";
import { TableFoot } from "../ui/TableFoot";

const SORTS: Column<KingRow>[] = [
  { key: "king", value: (r) => r.n },
  { key: "crowned", value: (r) => r.crowned_at },
  { key: "uid", value: (r) => r.uid, first: "asc" },
  { key: "kl", value: (r) => r.score, first: "asc" },
  { key: "step", value: (r) => r.step },
  { key: "dataset", value: (r) => r.chapter },
  { key: "gain", value: (r) => r.gain },
  { key: "bench", value: (r) => (r.bench && r.bench.done === r.bench.total ? r.bench.sum : null) },
  { key: "downloads", value: (r) => r.downloads },
];
const search = (r: KingRow) => [r.name, numeral(r.name), r.uid, r.hotkey];

interface Props {
  rows: KingRow[];
  netuid: number;
  now: number;
  reigning: string | null;
  // what the reigning king is tagged: reigning, or final in a closed round
  crown?: string;
  recommended: string | null;
  versus: string;
  top: number;
  // the round's dataset chapters; with more than one each row says which dataset its duel was on
  chapters?: Chapter[];
}

export function KingsTable({ rows, netuid, now, reigning, crown = "reigning", recommended, versus, top, chapters = [] }: Props) {
  const t = useTable(rows, { columns: SORTS, search, initial: { key: "king", dir: "desc" }, pageSize: 10 });
  const genesis = baselineOf(rows[0] ? roundOf(rows[0]) : undefined);
  const chaptered = chapters.length > 1;
  const cols = useMemo<HeadCol[]>(
    () => [
      { key: "king", label: "King", sortable: true },
      { key: "crowned", label: "Crowned", sortable: true },
      { key: "uid", label: "UID", sortable: true, right: true },
      { key: "hotkey", label: "Hotkey" },
      { key: "kl", label: "KL", sortable: true, right: true, title: "KL to the original in the duel that crowned it; lower is closer" },
      { key: "step", label: "Step", sortable: true, right: true, title: "How much lower its KL was than the king it beat" },
      ...(chaptered ? [{ key: "dataset", label: page.dataset.column, sortable: true, title: page.dataset.columnTitle }] : []),
      {
        key: "gain",
        label: fill(page.gain.short, { genesis }),
        sortable: true,
        right: true,
        title: fill(page.gain.title, { genesis }),
      },
      { key: "bench", label: "Bench", sortable: true, right: true, title: `Benchmarks at or above ${versus} · points over it in total` },
      { key: "downloads", label: "Downloads", sortable: true, right: true },
    ],
    [versus, genesis, chaptered],
  );

  return (
    <div className="fig" id="all-kings">
      <div className="fig-head">
        <div className="label">{page.kings.table}</div>
        <Search value={t.query} onChange={t.setQuery} placeholder={page.kings.search} />
      </div>
      <div className="table-scroll">
        <table className="tbl">
          <caption className="sr-only">All kings of the round</caption>
          <SortHead cols={cols} sort={t.sort} onSort={t.sortBy} />
          <tbody>
            {t.rows.length ? (
              t.rows.map((r) => (
                <tr key={r.id} className={r.name === reigning ? "reigning" : undefined}>
                  <td>
                    <a className="king-n" href={hubUrl(r.hf_repo)} target="_blank" rel="noopener" title={r.name}>
                      {numeral(r.name)}
                    </a>
                    {r.name === reigning ? (
                      <span className="tag">{crown}</span>
                    ) : r.name === recommended ? (
                      <span className="tag">recommended</span>
                    ) : null}
                  </td>
                  <td className="soft">
                    <Ago at={r.crowned_at} now={now} />
                  </td>
                  <td className="r num">{r.uid ?? "—"}</td>
                  <td>
                    <Hotkey hotkey={r.hotkey} netuid={netuid} />
                  </td>
                  <td className="r num">{kl(r.score)}</td>
                  <td className="r num">{r.step != null ? pct(r.step, 2) : "—"}</td>
                  {chaptered ? <td className="soft num">{chapters[r.chapter] ? datasetShort(chapters[r.chapter].dataset) : "—"}</td> : null}
                  <td className="r num">
                    <span className="gain-cell">
                      <span className={`bar${r.name === reigning ? " king" : ""}`}>
                        <i style={{ width: `${Math.max(0, (100 * r.gain) / Math.max(1, top))}%` }} />
                      </span>
                      {pct(r.gain)}
                    </span>
                  </td>
                  <td className="r num">
                    {r.bench ? (
                      <span title={`${signed(r.bench.sum)} points over ${versus} in total`}>
                        {r.bench.ahead}/{r.bench.total}
                        <span className="muted">
                          {" "}
                          {r.bench.done < r.bench.total ? `· ${r.bench.done} run` : `· ${signed(r.bench.sum)}`}
                        </span>
                      </span>
                    ) : (
                      <span className="muted">{r.benchRunning ? "running" : "—"}</span>
                    )}
                  </td>
                  <td className="r num">{r.downloads != null ? int(r.downloads) : "—"}</td>
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan={cols.length} className="empty">
                  {page.kings.empty}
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
