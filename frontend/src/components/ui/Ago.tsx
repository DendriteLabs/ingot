import { ago, stamp } from "../../lib/format";

// a relative time, the UTC date on hover; it moves with the parent's clock
export function Ago({ at, now }: { at: string | null | undefined; now: number }) {
  if (!at) return <span className="muted">—</span>;
  return (
    <time dateTime={at} title={`${stamp(at)} UTC`}>
      {ago(at, now)}
    </time>
  );
}
