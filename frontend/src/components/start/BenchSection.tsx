import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import type { BenchRow } from "../../hooks/useBenchRows";
import type { King } from "../../types/feed";
import { Loading } from "../ui/Loading";
import { BenchFigure } from "./BenchFigure";

const b = start.bench;

export function BenchSection({
  rows, king, original, head, waitingForHead,
}: {
  rows: BenchRow[];
  king: King;
  original: string;
  head?: string;
  waitingForHead: boolean;
}) {
  const { bench } = useFeed();
  const done = rows.filter((r) => r.king != null).length;
  return (
    <section className="comparison" id="benchmarks" aria-labelledby="benchmark-title">
      <div className="comparison-head">
        <h2 id="benchmark-title">{b.title}</h2>
        {rows.length > 0 && <span className="label">{done} / {rows.length} complete</span>}
      </div>
      <p>{b.caption}</p>
      {waitingForHead && <p role="status">{b.headPending}</p>}
      {!bench.data ? <Loading height={240} failed={!!bench.error} /> : rows.length ? (
        <BenchFigure rows={rows} king={king} original={original} head={head} />
      ) : <p>{b.none}</p>}
    </section>
  );
}
