import { useMemo, useState } from "react";
import page from "../../content/page.json";
import { useTable, type Column } from "../../hooks/useTable";
import { sampleLead, type EvalSample } from "../../lib/evalDoc";
import { int, pct } from "../../lib/format";
import { domainName } from "../charts/DomainBars";
import { Search } from "../ui/Search";
import { Seg } from "../ui/Seg";
import { SortHead, type HeadCol } from "../ui/SortHead";
import { TableFoot } from "../ui/TableFoot";

type Row = EvalSample & { lead: number | null; king: number | null; chal: number | null; top1: number | null };

const SORTS: Column<Row>[] = [
  { key: "id", value: (r) => r.sample_id, first: "asc" },
  { key: "domain", value: (r) => r.domain, first: "asc" },
  { key: "tokens", value: (r) => r.answer_tokens },
  { key: "king", value: (r) => r.king },
  { key: "chal", value: (r) => r.chal },
  { key: "lead", value: (r) => r.lead },
  { key: "top1", value: (r) => r.top1 },
];
const COLS: HeadCol[] = [
  { key: "id", label: "Sample", sortable: true },
  { key: "domain", label: "Domain", sortable: true },
  { key: "tokens", label: "Answer", sortable: true, right: true, title: "Tokens in the original's answer, which every model reads" },
  { key: "king", label: "King KL", sortable: true, right: true },
  { key: "chal", label: "Challenger KL", sortable: true, right: true },
  { key: "lead", label: "Lead", sortable: true, right: true, title: "(king KL − challenger KL) / king KL" },
  {
    key: "top1",
    label: "Top-1",
    sortable: true,
    right: true,
    title: "How often the challenger's most likely next token is the original's",
  },
];
const search = (r: Row) => [r.sample_id, r.domain, domainName(r.domain)];

export function SamplesTable({ samples }: { samples: EvalSample[] }) {
  const [domain, setDomain] = useState("all");
  const rows = useMemo<Row[]>(
    () =>
      samples.map((s) => ({
        ...s,
        lead: sampleLead(s),
        king: s.runs.king?.kl ?? null,
        chal: s.runs.challenger?.kl ?? null,
        top1: s.runs.challenger?.top1_agreement ?? null,
      })),
    [samples],
  );
  const domains = useMemo(() => [...new Set(rows.map((r) => r.domain))], [rows]);
  const shown = useMemo(() => (domain === "all" ? rows : rows.filter((r) => r.domain === domain)), [rows, domain]);
  const t = useTable(shown, { columns: SORTS, search, initial: { key: "lead", dir: "asc" }, pageSize: 25 });

  return (
    <div className="fig">
      <div className="fig-head">
        <div className="label">{page.evalPage.table}</div>
        <div className="fig-tools">
          <Seg
            label="Domain"
            value={domain}
            onChange={setDomain}
            options={[
              { value: "all", label: "All", count: rows.length },
              ...domains.map((d) => ({ value: d, label: domainName(d), count: rows.filter((r) => r.domain === d).length })),
            ]}
          />
          <Search value={t.query} onChange={t.setQuery} placeholder={page.evalPage.search} />
        </div>
      </div>
      <div className="table-scroll">
        <table className="tbl">
          <caption className="sr-only">Every sample of the eval</caption>
          <SortHead cols={COLS} sort={t.sort} onSort={t.sortBy} />
          <tbody>
            {t.rows.map((r) => (
              <tr key={r.sample_id}>
                <td className="num soft sample-id" title={r.sample_id}>
                  {r.sample_id.length > 44 ? `${r.sample_id.slice(0, 42)}…` : r.sample_id}
                </td>
                <td>{domainName(r.domain)}</td>
                <td className="r num">{int(r.answer_tokens)}</td>
                <td className="r num muted">{r.king?.toFixed(5) ?? "—"}</td>
                <td className="r num">{r.chal?.toFixed(5) ?? "—"}</td>
                <td className={`r num${r.lead != null && r.lead > 0 ? " lead-won" : ""}`}>{r.lead == null ? "—" : pct(r.lead, 1)}</td>
                <td className="r num">{r.top1 != null ? `${(100 * r.top1).toFixed(1)}%` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <TableFoot shown={t.rows.length} matched={t.matched} total={t.total} more={t.more} note="sorted worst first" />
    </div>
  );
}
