import type { MouseEvent } from "react";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useRound } from "../../hooks/useRound";
import { pct } from "../../lib/format";
import { genesisTag, numeral } from "../../lib/kings";
import { roundFacts, roundLabel, roundSlug } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";
import { IngotMark } from "../ui/IngotMark";

const t = page.roundTabs;

// the open competitions side by side, each with its king and rules; a pick switches every section below
export function RoundTabs() {
  const { state } = useFeed();
  const { round, open, pick } = useRound();
  const feed = state.data;
  if (!feed || open.length < 2) return null;
  const go = (e: MouseEvent<HTMLAnchorElement>, q: Quant) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
    e.preventDefault();
    pick(q);
  };
  return (
    <div className="round-tabs" role="tablist" aria-label={t.label}>
      {open.map((q) => {
        const f = roundFacts(feed, q);
        const on = q === round;
        const rules = fill(t.rules, { margin: +(f.margin * 100).toFixed(2), n: f.paid, share: Math.round(f.kingShare * 100) });
        return (
          <a
            key={q}
            role="tab"
            aria-selected={on}
            className={on ? "round-tab on" : "round-tab"}
            href={`/dashboard?round=${roundSlug(q)}`}
            onClick={(e) => go(e, q)}
          >
            <span className="round-tab-name">
              <IngotMark metal={on ? "brass" : "silver"} />
              {roundLabel(q)}
            </span>
            <span className="round-tab-king">{f.king ? fill(t.king, { king: numeral(f.king.name, q) }) : t.noKing}</span>
            <span className="round-tab-line">
              {f.king ? fill(t.gain, { gain: pct(f.king.gain), genesis: genesisTag(q) }) : fill(t.fresh, { genesis: genesisTag(q) })}
            </span>
            <span className="round-tab-rules">
              <span>{fill(t.teacher, { teacher: f.teacher.split("/").pop() ?? f.teacher })}</span>
              <span>{rules}</span>
            </span>
          </a>
        );
      })}
    </div>
  );
}
