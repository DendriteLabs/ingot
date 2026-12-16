import model from "../../content/model.json";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useNow } from "../../hooks/useNow";
import { useRound } from "../../hooks/useRound";
import { ago, hubUrl, shareWords } from "../../lib/format";
import { roundFacts } from "../../lib/rounds";
import { rotationOf } from "../../lib/teacher";
import { RoundSwitch } from "../start/RoundSwitch";
import { Icon } from "../ui/Icon";
import { Loading } from "../ui/Loading";

export function RoundHead() {
  const { state } = useFeed();
  const { round } = useRound();
  const now = useNow();
  const feed = state.data;
  const facts = feed && roundFacts(feed, round);
  const king = facts?.king;
  const spec = model.rounds[round];
  return (
    <header className="miner-head">
      <div className="miner-intro">
        <h1>Miner dashboard</h1>
        {feed && <span className="subnet">Subnet {feed.netuid}{state.error && " · Offline"}</span>}
      </div>
      <RoundSwitch dashboard />
      {feed && facts ? (
        <>
          <dl className="targets">
            <div className="target-king">
              <dt>King to beat</dt>
              <dd>
                {king ? (
                  <a href={hubUrl(king.hf_repo)} target="_blank" rel="noopener">
                    {king.name} <Icon name="external" size={17} />
                  </a>
                ) : page.kings.noKing}
              </dd>
              {king && (
                <dd>
                  UID {king.uid ?? "—"} · {ago(king.crowned_at, now)}
                  {king.eval_id != null && <> · <a className="link" href={`${page.links.evalPage}${king.eval_id}`}>View duel ↗</a></>}
                </dd>
              )}
            </div>
            <div>
              <dt>Win margin</dt>
              <dd>{+(facts.margin * 100).toFixed(2)}% lower KL</dd>
              <dd>On the same samples</dd>
            </div>
            <div>
              <dt>Memory cap</dt>
              <dd>{"cap" in spec ? spec.cap : spec.format}</dd>
              <dd>{"diskGb" in spec ? `+ ${spec.diskGb} GB on disk` : "GGUF weights"}</dd>
            </div>
            <div>
              <dt>Emission share</dt>
              <dd>{shareWords(facts.kingShare)}</dd>
              <dd>Up to {feed.reign.reign_days} days</dd>
            </div>
          </dl>
          <div className="target-links">
            {rotationOf(round) && <a href="#original">Head schedule ↓</a>}
            {feed.links.dataset && <a href={feed.links.dataset} target="_blank" rel="noopener">Eval dataset ↗</a>}
            <a href="#rewards">Rewards &amp; registration ↓</a>
          </div>
        </>
      ) : <Loading height={140} failed={!!state.error} />}
    </header>
  );
}
