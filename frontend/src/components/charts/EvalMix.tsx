import type { CSSProperties } from "react";
import { domainName } from "./DomainBars";

// one eval's samples as a row of boxes, one per domain, widest first: each as wide as its share allows while its name
// still fits, with the name and the count written in it
export function EvalMix({ mix }: { mix: [string, number][] }) {
  const total = mix.reduce((a, [, n]) => a + n, 0);
  return (
    <ol className="eval-mix" aria-label={`${total} samples per eval, by domain`}>
      {mix.map(([d, n]) => (
        <li key={d} style={{ flexGrow: n } as CSSProperties}>
          <span className="eval-mix-name">{domainName(d)}</span>
          <span className="eval-mix-n">{n}</span>
        </li>
      ))}
    </ol>
  );
}
