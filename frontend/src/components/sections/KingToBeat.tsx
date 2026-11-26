import page from "../../content/page.json";
import { daysSince } from "../../lib/duration";
import { ago, hubUrl, pct } from "../../lib/format";
import { genesisTag, numeral, type RankedKing } from "../../lib/kings";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";

const B = page.kings.beat;

interface Props {
  round: Quant;
  king: RankedKing | null;
  // the round's first king (its genesis), for how long the round has run
  first: RankedKing | null;
  count: number;
  // the share of the king's own KL a challenger has to come in under, in %
  margin: number;
  now: number;
}

// the king a challenger has to beat in this round and what it takes; how far the round has come in one quiet line under it
export function KingToBeat({ round, king, first, count, margin, now }: Props) {
  const crowned = king != null && king.name !== "GENESIS";
  const name = crowned ? `King ${numeral(king.name, round)}` : numeral("GENESIS", round);
  return (
    <div className="beat">
      <div className="beat-who">
        <span className="label">{B.label}</span>
        {king ? (
          <a className="beat-name" href={hubUrl(king.hf_repo)} target="_blank" rel="noopener" title={`${king.name} on Hugging Face`}>
            {name}
          </a>
        ) : (
          <span className="beat-name">{name}</span>
        )}
        <span className="beat-meta">
          {crowned
            ? fill(B.meta, { repo: king.hf_repo.split("/").pop() ?? king.hf_repo, uid: king.uid ?? "?", ago: ago(king.crowned_at, now) })
            : B.genesis}
        </span>
      </div>
      <div className="beat-win">
        <span className="label">{B.win}</span>
        <span className="beat-need">{fill(B.need, { margin })}</span>
        <span className="beat-meta">{fill(B.needNote, { king: name })}</span>
      </div>
      {crowned && first ? (
        <p className="beat-foot">
          {fill(B.foot, { gain: pct(king.gain), genesis: genesisTag(round), n: count, days: daysSince(first.crowned_at, now) })}
        </p>
      ) : null}
    </div>
  );
}
