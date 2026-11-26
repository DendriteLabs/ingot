import page from "../../content/page.json";
import type { DomainRow } from "../../lib/evalDoc";

const NAMES = page.domains as Record<string, string>;
export const domainName = (d: string) => NAMES[d] ?? d;

// per domain, the king's KL (grey) over the challenger's (brass, or grey when it lost) on one scale
export function DomainBars({
  rows,
  king,
  challenger,
  challengerWon,
}: {
  rows: DomainRow[];
  king: string;
  challenger: string;
  challengerWon: boolean;
}) {
  const top = Math.max(...rows.flatMap((r) => [r.king, r.challenger])) * 1.06;
  const w = (v: number) => `${(100 * v) / top}%`;
  return (
    <>
      <span className="key spaced">
        <span>
          <i className="sq" />
          {king}
        </span>
        <span>
          <i className={`sq ${challengerWon ? "won" : "lost"}`} />
          {challenger}
        </span>
      </span>
      <div className="domains" role="table" aria-label={`KL by domain, ${king} against ${challenger}`}>
        {rows.map((r) => (
          <div key={r.domain} className="domain" role="row">
            <span className="domain-name" role="rowheader">
              {domainName(r.domain)}
              <span className="num muted domain-n">{r.n}</span>
            </span>
            <span className="domain-bars" aria-hidden="true">
              <i className="g" style={{ width: w(r.king) }} />
              <i className={challengerWon ? "k" : "c"} style={{ width: w(r.challenger) }} />
            </span>
            <span className="num domain-v" role="cell">
              {r.king.toFixed(4)} → <b>{r.challenger.toFixed(4)}</b>
            </span>
            <span className={`num domain-gain${r.gain >= 0 ? " ink" : " bad"}`} role="cell">
              {r.gain >= 0 ? "−" : "+"}
              {Math.abs(r.gain).toFixed(1)}%
            </span>
          </div>
        ))}
      </div>
    </>
  );
}
