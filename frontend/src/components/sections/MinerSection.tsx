import { useEffect, useMemo, useState, type FormEvent } from "react";
import page from "../../content/page.json";
import { useNow } from "../../hooks/useNow";
import { useQueryParam } from "../../hooks/useQueryParam";
import { useStream } from "../../hooks/useStream";
import { ago, pct, shortKey } from "../../lib/format";
import { describe } from "../../lib/minerText";
import { useRound } from "../../hooks/useRound";
import { numeral } from "../../lib/kings";
import { roundFacts } from "../../lib/rounds";
import { findMiner } from "../../lib/stream";
import { fill } from "../../lib/text";
import { RegistrationChart } from "../charts/RegistrationChart";
import { Section } from "../shell/Section";
import { Figure } from "../ui/Figure";

const STAGES = page.duels.stages as Record<string, string>;
const FAIL = page.duels.failStages as Record<string, string>;

export function MinerSection() {
  const now = useNow();
  const { feed, duels, events } = useStream();
  const [query, setQuery] = useQueryParam("miner");
  const [draft, setDraft] = useState(query);
  // a miner opened from a link elsewhere on the page shows in the field too
  useEffect(() => setDraft(query), [query]);
  const view = useMemo(() => (feed ? findMiner(query, events, feed.queue.rows) : null), [feed, query, events]);
  const margin = feed ? +(feed.margins.kl * 100).toFixed(2) : 3;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    setQuery(draft.trim());
  };

  const run = view?.queue[0];
  const runShare = run?.sample_count && run.samples_done ? Math.round((100 * run.samples_done) / run.sample_count) : null;
  const who = view ? (view.uids.length === 1 ? `uid ${view.uids[0]}` : shortKey(view.hotkeys[0])) : "";

  // a miner to try the lookup on: the king of the competition shown
  const { round } = useRound();
  const king = feed ? roundFacts(feed, round).king : null;

  const headline = !query || !feed ? null : view ? (
    <>
      <b>{who}</b>: {view.events.length} event{view.events.length === 1 ? "" : "s"} in the recent log, {view.crowns} crown
      {view.crowns === 1 ? "" : "s"}
      {view.bestLead != null ? (
        <>
          , best lead <b>{pct(view.bestLead, 2)}</b>
        </>
      ) : null}
      {run ? `, now ${STAGES[run.state] ?? run.state}${runShare != null ? ` (${runShare}%)` : ""}` : ""}.
    </>
  ) : (
    fill(page.miner.none, { q: query })
  );

  return (
    <Section id="miner" headline={headline}>
      <div className="miner-row">
        <Figure label={page.miner.lookupLabel} className="lookup-fig">
          <form className="lookup" onSubmit={submit} role="search">
            <label>
              <span className="label">{page.miner.label}</span>
              <input
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder={page.miner.placeholder}
                spellCheck={false}
                autoComplete="off"
              />
            </label>
            <button type="submit" className="btn primary">
              {page.miner.button}
            </button>
            {query ? (
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setDraft("");
                  setQuery("");
                }}
              >
                Clear
              </button>
            ) : null}
          </form>
          {query ? null : (
            <>
              <p className="lookup-hint">
                {page.miner.prompt}{" "}
                {king?.uid != null ? (
                  <button type="button" className="link" onClick={() => setQuery(String(king.uid))}>
                    {fill(page.miner.try, { uid: king.uid, king: `King ${numeral(king.name, round)}` })}
                  </button>
                ) : null}
              </p>
              <div className="miner-sum ghost" aria-hidden="true">
                {page.miner.ghost.map((label) => (
                  <div key={label}>
                    <div className="label">{label}</div>
                    <div className="v">—</div>
                  </div>
                ))}
              </div>
            </>
          )}
        </Figure>
        {feed ? <RegistrationChart points={feed.registration} /> : null}
      </div>

      {view ? (
        <>
          <div className="miner-sum">
            <div>
              <div className="label">{view.uids.length > 1 ? "UIDs" : "UID"}</div>
              <div className="v">{view.uids.join(", ") || "—"}</div>
            </div>
            <div>
              <div className="label">Hotkey</div>
              <div className="v" title={view.hotkeys.join(", ")}>
                {view.hotkeys.length === 1 ? shortKey(view.hotkeys[0]) : `${view.hotkeys.length} keys`}
              </div>
            </div>
            <div>
              <div className="label">Best lead</div>
              <div className="v">{view.bestLead != null ? pct(view.bestLead, 2) : "—"}</div>
            </div>
            <div>
              <div className="label">Now</div>
              <div className="v">{run ? (runShare != null ? `eval ${runShare}%` : (STAGES[run.state] ?? run.state)) : "idle"}</div>
            </div>
          </div>

          <ol className="timeline">
            {view.queue.map((r) => (
              <li key={r.id} className="now">
                <div className="label">Now</div>
                <div className="what">
                  {STAGES[r.state] ?? r.state}
                  {r.samples_done && r.sample_count ? ` · ${r.samples_done} of ${r.sample_count} samples` : ""}
                </div>
              </li>
            ))}
            {view.events.map((e) => {
              const d = describe(e, margin, FAIL);
              return (
                <li key={e.key} className={e.kind}>
                  <div className="label">{ago(e.at, now)}</div>
                  <div className="what">
                    {d.what}
                    {e.evalId != null ? (
                      <>
                        {" · "}
                        <a className="eval-link" href={`${page.links.evalPage}${e.evalId}`}>
                          Eval {e.evalId} →
                        </a>
                      </>
                    ) : null}
                  </div>
                  {d.why ? <div className="why">{d.why}</div> : null}
                </li>
              );
            })}
          </ol>
          <p className="caption">{fill(page.miner.window, { duels: duels.length })}</p>
        </>
      ) : null}
    </Section>
  );
}
