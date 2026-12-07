import type { MouseEvent } from "react";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useNow } from "../../hooks/useNow";
import { useRound } from "../../hooks/useRound";
import { datasetWords } from "../../lib/datasets";
import { ago, hubUrl, pct } from "../../lib/format";
import { baselineOf, kingName, numeral } from "../../lib/kings";
import { roundFacts, roundLabel, roundSlug } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";

const t = page.roundTabs;
const B = page.kings.beat;
const D = page.dataset;

// the dashboard's head: the open competitions as tabs, and under them the picked one in three figures, the king to
// beat, how far it has come and what takes its crown. A competition that started again on a new dataset names it
// with the figure. A pick switches every section below. Before the feed the same
// shapes hold the space
export function RoundHead() {
  const now = useNow();
  const { state } = useFeed();
  const { round, open, pick } = useRound();
  const feed = state.data;
  if (!feed)
    return (
      <div className="round-head" aria-hidden="true">
        <div className="round-tabs">
          <span className="round-tab waiting" />
          <span className="round-tab waiting" />
        </div>
        <div className="beat waiting" />
      </div>
    );
  const go = (e: MouseEvent<HTMLAnchorElement>, q: Quant) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
    e.preventDefault();
    pick(q);
  };
  const f = roundFacts(feed, round);
  const king = f.king;
  const margin = +(f.margin * 100).toFixed(2);
  const on = f.standing?.dataset ? datasetWords(f.standing.dataset) : null;
  const teacher = fill(t.teacher, { teacher: f.teacher.split("/").pop() ?? f.teacher });
  return (
    <div className="round-head">
      {open.length > 1 ? (
        <div className="round-tabs" role="tablist" aria-label={t.label}>
          {open.map((q) => {
            const r = roundFacts(feed, q);
            const on = q === round;
            const gain = r.standing ? pct(r.standing.gain) : "—";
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
                  {roundLabel(q)}
                </span>
                <span className="round-tab-line">
                  {r.king ? (
                    <>
                      {fill(t.king, { king: numeral(r.king.name, q) })} ·{" "}
                      {r.standing?.dataset ? fill(D.tabGain, { gain, dataset: datasetWords(r.standing.dataset) }) : fill(t.tabGain, { gain })}
                    </>
                  ) : (
                    t.noKing
                  )}
                </span>
              </a>
            );
          })}
        </div>
      ) : null}
      <dl className={open.length > 1 ? "beat" : "beat alone"} role={open.length > 1 ? "tabpanel" : undefined} aria-label={roundLabel(round)}>
        <div>
          <dt>{B.label}</dt>
          <dd className="beat-name">
            {king ? (
              <a href={hubUrl(king.hf_repo)} target="_blank" rel="noopener" title={`${king.name} on Hugging Face`}>
                {kingName(king.name, round)}
              </a>
            ) : (
              kingName("GENESIS", round)
            )}
          </dd>
          <dd className="beat-meta">{king ? fill(B.meta, { uid: king.uid ?? "?", ago: ago(king.crowned_at, now) }) : B.genesis}</dd>
        </div>
        <div>
          <dt title={fill(page.gain.title, { genesis: baselineOf(round) })}>{fill(page.gain.label, { genesis: baselineOf(round) })}</dt>
          <dd className="beat-gain">{f.standing ? pct(f.standing.gain) : "—"}</dd>
          <dd className="beat-meta">
            {!king ? B.genesisGain : on ? fill(D.on, { dataset: on }) : page.gain.note} · {teacher}
          </dd>
        </div>
        <div>
          <dt>{B.win}</dt>
          <dd className="beat-need">{fill(B.need, { margin })}</dd>
          <dd className="beat-meta">
            <a className="link" href="#method">
              {B.how}
            </a>
          </dd>
        </div>
      </dl>
    </div>
  );
}
