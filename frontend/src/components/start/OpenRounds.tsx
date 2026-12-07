import type { KeyboardEvent } from "react";
import page from "../../content/page.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useRound } from "../../hooks/useRound";
import model from "../../content/model.json";
import { datasetWords } from "../../lib/datasets";
import { gb, pct } from "../../lib/format";
import { baselineOf, numeral } from "../../lib/kings";
import { roundFacts, roundLabel, roundModel, roundSlug } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";
import { Loading } from "../ui/Loading";
import { RoundSwitch } from "./RoundSwitch";

const t = page.roundTabs;
const D = page.dataset;
const S = start.switch;

// the open competitions under the hero's words, one card each, and the page's one switch: the picked card is marked
// and everything under the hero shows that competition. A card holds the model and its file's size, then how much
// lower its king's KL is than the baseline's, the number with what it measures beside it (a KL, on the eval's
// samples: not a benchmark), and the king; the arrow in its corner is a link of its own to that competition on the
// dashboard. The cards are tabs: arrow keys move the pick along the row. A competition that started again on a new
// dataset names it under the figure. A phone shows
// the names as one segmented row over the picked card alone. Before the feed a placeholder holds the row's height
export function OpenRounds() {
  const { state } = useFeed();
  const { round, open, pick } = useRound();
  const feed = state.data;
  if (!feed)
    return (
      <div className="round-pick">
        <Loading height={112} phone={161} />
      </div>
    );
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    const to = e.key === "Home" ? 0 : e.key === "End" ? open.length - 1 : step ? (open.indexOf(round) + step + open.length) % open.length : -1;
    if (to < 0) return;
    e.preventDefault();
    pick(open[to]);
    e.currentTarget.querySelectorAll<HTMLElement>('[role="tab"]')[to]?.focus();
  };
  return (
    <div className="round-pick">
      {open.length > 1 ? <RoundSwitch className="round-pick-names" /> : null}
      <div className={`open-rounds n${Math.min(4, open.length)}`} role="tablist" aria-label={t.label} onKeyDown={onKey}>
        {open.map((q: Quant) => {
          const f = roundFacts(feed, q);
          const margin = +(f.margin * 100).toFixed(2);
          const size = (model.rounds[q] as { gb?: number }).gb;
          const on = f.standing?.dataset ? datasetWords(f.standing.dataset) : null;
          const below = fill(t.below, { genesis: baselineOf(q) });
          const picked = q === round;
          return (
            <div key={q} className={picked ? "open-round on" : "open-round"}>
              <button
                type="button"
                role="tab"
                id={`round-tab-${roundSlug(q)}`}
                aria-selected={picked}
                tabIndex={picked ? 0 : -1}
                className="open-round-pick"
                title={fill(t.takes, { margin })}
                onClick={() => pick(q)}
              >
                <span className="open-round-name">{size ? fill(t.file, { model: roundModel(q), size: gb(size) }) : roundModel(q)}</span>
                <span className={f.standing ? "open-round-gain" : "open-round-gain none"}>{f.standing ? pct(f.standing.gain) : t.freshFigure}</span>
                <span className="open-round-line">
                  {!f.king ? (
                    t.fresh
                  ) : (
                    below
                  )}
                  {!f.king ? <small>{fill(t.freshNote, { margin })}</small> : null}
                  {f.king ? (
                    <small>
                      {on ? fill(D.on, { dataset: on }) : t.samples} · {fill(t.king, { king: numeral(f.king.name, q) })}
                    </small>
                  ) : null}
                </span>
              </button>
              <a
                className="open-round-dash"
                href={`${page.links.dashboard}?round=${roundSlug(q)}`}
                aria-label={`${S.dashboard}: ${roundLabel(q)}`}
                title={fill(S.dashboardTitle, { label: roundLabel(q) })}
              >
                <span>{S.dashboard}</span> →
              </a>
            </div>
          );
        })}
      </div>
    </div>
  );
}
