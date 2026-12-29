import type { BenchRow, Which } from "../../hooks/useBenchRows";
import type { King } from "../../types/feed";
import { hubUrl } from "../../lib/format";
import start from "../../content/start.json";

// the model beside the original: a king, or before the first one the file the competition started from
export type Compared = Pick<King, "name" | "hf_repo"> & { starting?: boolean };

function Score({ row, which, className = which }: { row: BenchRow; which: Which; className?: string }) {
  const score = row[which];
  return (
    <td className={className}>
      {score == null ? (
        <span className="pending" title={row.running[which]}>{row.running[which] ? "Running" : "Pending"}</span>
      ) : (
        <div className="score">
          <span aria-hidden="true"><i style={{ width: `${score}%` }} /></span>
          <b className="num">{score.toFixed(1)}%</b>
        </div>
      )}
    </td>
  );
}

export function BenchFigure({
  rows, king, original, head,
}: {
  rows: BenchRow[];
  king: Compared;
  original: string;
  head?: string;
}) {
  const own = king.starting ? "genesis" : "king";
  return (
    <table className="scores">
      <caption className="sr-only">{start.bench.title}</caption>
      <thead>
        <tr>
          <th scope="col">Benchmark</th>
          <th scope="col" className="teacher">
            <a href={original} target="_blank" rel="noopener">Original ↗{head && <small>{head}</small>}</a>
          </th>
          <th scope="col" className={own}>
            <a href={hubUrl(king.hf_repo)} target="_blank" rel="noopener">
              {king.starting ? start.bench.starting : <>Ingot<span> · {king.name.split("-")[1]}</span></>} ↗
            </a>
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.name}>
            <th scope="row">
              {row.kind}
              {row.spread != null && <span className="spread num" title={start.bench.spread}>± {row.spread.toFixed(1)}</span>}
              <small>{row.name}</small>
            </th>
            <Score row={row} which="teacher" />
            <Score row={row} which="king" className={own} />
          </tr>
        ))}
      </tbody>
    </table>
  );
}
