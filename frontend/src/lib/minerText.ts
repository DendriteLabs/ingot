// What a miner's event means, in words.

import { pct } from "./format";
import { numeral } from "./kings";
import type { StreamEvent } from "./stream";

export function describe(e: StreamEvent, margin: number, stages: Record<string, string>) {
  const king = e.king ? numeral(e.king, e.round ?? undefined) : "the king";
  switch (e.kind) {
    case "crowned":
      return { what: `Took the crown from ${king}`, why: e.lead != null ? `KL ${pct(e.lead, 2)} lower than the king's` : null };
    case "diverged":
      return { what: `Lost to ${king}`, why: "No finite KL: the model diverged on the eval's samples" };
    case "lost":
      if (e.lead != null && e.lead > 0)
        return { what: `Lost to ${king}, ${pct(e.lead, 2)} ahead`, why: `Short of the ${margin}% margin a crown needs` };
      return { what: `Lost to ${king}`, why: e.lead != null ? `KL ${pct(Math.abs(e.lead), 2)} higher than the king's` : null };
    case "failed":
      return { what: `Failed: ${e.stage ? (stages[e.stage] ?? e.stage) : "unknown stage"}`, why: e.reason };
  }
}
