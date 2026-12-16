import { useEffect, type ReactNode } from "react";
import model from "../../content/model.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { hubUrl } from "../../lib/format";
import { roundFacts, roundModel } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { King, Quant } from "../../types/feed";
import { Icon } from "../ui/Icon";
import { KingIngot } from "./KingIngot";

const h = start.hero;

export function Hero({ round, king, picker }: { round: Quant; king: King | null; picker: ReactNode }) {
  const { state } = useFeed();
  const r = model.rounds[round];
  const name = roundModel(round);
  const repo = king && hubUrl(king.hf_repo);
  const smaller = "originalGb" in r ? (r.originalGb / r.gb).toFixed(1) : null;
  const facts = state.data ? roundFacts(state.data, round) : null;
  useEffect(() => {
    document.title = `Ingot · ${name} quantized`;
  }, [name]);
  return (
    <header className="model-hero">
      <div className="model-intro">
        <div className="release-line">
          <span className="label">{h.eyebrow}</span>
          {picker}
        </div>
        <h1>
          {name}
          {smaller && (
            <span>{fill(h.smaller, { times: smaller })}</span>
          )}
        </h1>
        <p className="model-lede">{h.intro}</p>
        {king && repo ? (
          <div className="model-actions">
            <a className="btn primary" href={repo} target="_blank" rel="noopener">
              {h.primary} <Icon name="external" size={18} />
            </a>
            {king.hf_file && (
              <a className="btn" href={`${repo}/resolve/main/${encodeURIComponent(king.hf_file)}?download=true`}>
                <Icon name="download" size={17} /> {h.download}
              </a>
            )}
          </div>
        ) : (
          <p role="status" className="release-state">{state.data ? h.none : state.error ? h.failed : h.loading}</p>
        )}
      </div>
      <div className="model-cast">
        {state.data && facts ? (
          <KingIngot
            key={round}
            kings={state.data.kings}
            margin={+(facts.margin * 100).toFixed(2)}
            round={round}
            datasets={state.data.datasets}
            inert
          />
        ) : null}
        {"diskGb" in r && <p className="model-cast-note">{fill(h.disk, { gb: r.diskGb })}</p>}
      </div>
    </header>
  );
}
