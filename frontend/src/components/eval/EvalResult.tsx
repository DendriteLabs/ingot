import page from "../../content/page.json";
import { evalLead, type EvalDoc } from "../../lib/evalDoc";
import { kl, pct } from "../../lib/format";
import { numeral, roundOf } from "../../lib/kings";
import { Hotkey } from "../ui/Hotkey";

const minutes = (a: string | null, b: string | null) => {
  if (!a || !b) return "—";
  const m = Math.round((Date.parse(b) - Date.parse(a)) / 60000);
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`;
};

// the eval's outcome in one sentence
export function EvalHeadline({ doc }: { doc: EvalDoc }) {
  const e = doc.eval;
  const { lead, needed } = evalLead(e);
  const round = roundOf({ quant: doc.quant ?? null, family: doc.family });
  const king = numeral(doc.king, round);
  const won = !!e.won;
  return e.error ? (
    <>
      Eval {e.id} failed: <span className="muted">{e.error}</span>
    </>
  ) : !e.finished_at ? (
    page.evalPage.running
  ) : e.batch_round ? (
    <>
      <b>uid {doc.uid ?? "?"}</b> ranked #{e.batch_rank} in the {e.batch_round === 1 ? "qualifier" : "final"}
      {won ? " and won the crown" : e.won == null ? " and advanced to the final" : " and was eliminated"}.
      {" "}KL {kl(e.score_challenger)} against {king}’s {kl(e.score_king)}.
    </>
  ) : (
    <>
      <b>uid {doc.uid ?? "?"}</b> {won ? "took the crown from" : "lost to"} <span className="ink">{king}</span>
      {won && doc.crowned_as ? (
        <>
          {" "}
          and became <span className="ink">{numeral(doc.crowned_as, round)}</span>
        </>
      ) : null}
      . KL {kl(e.score_challenger)} against {kl(e.score_king)}
      {lead != null ? `, ${pct(Math.abs(lead), 2)} ${lead >= 0 ? "lower" : "higher"}` : ""}
      {needed != null ? `; the margin asked ${pct(needed, 2)}.` : "."}
    </>
  );
}

// who duelled whom, the lead, the samples
export function EvalSummary({ doc }: { doc: EvalDoc }) {
  const e = doc.eval;
  const { lead, needed } = evalLead(e);
  const won = !!e.won;
  const round = roundOf({ quant: doc.quant ?? null, family: doc.family });
  const king = numeral(doc.king, round);
  return (
    <div className="miner-sum">
      <div>
        <div className="label">Challenger</div>
        <div className="v">uid {doc.uid ?? "?"}</div>
        <div className="sub">
          <Hotkey hotkey={doc.hotkey} netuid={doc.netuid} />
        </div>
      </div>
      <div>
        <div className="label">King</div>
        <div className="v">{king}</div>
        <div className="sub num muted">{doc.king}</div>
      </div>
      <div>
        <div className="label">Lead</div>
        <div className={`v${won ? " ink" : ""}`}>{lead != null ? pct(lead, 2) : "—"}</div>
        <div className="sub num muted">needed {needed != null ? pct(needed, 2) : "—"}</div>
      </div>
      <div>
        <div className="label">Samples</div>
        <div className="v">{e.sample_count}</div>
        <div className="sub num muted">{minutes(e.started_at, e.finished_at)}</div>
      </div>
    </div>
  );
}
