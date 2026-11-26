import page from "../../content/page.json";
import { ago, hubUrl } from "../../lib/format";
import { numeral, type RankedKing } from "../../lib/kings";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";

const B = page.kings.beat;

// the king a challenger has to beat in this round and the margin it takes, side by side on the same lines
export function KingToBeat({ round, king, margin, now }: { round: Quant; king: RankedKing | null; margin: number; now: number }) {
  const crowned = king != null && king.name !== "GENESIS";
  const name = crowned ? `King ${numeral(king.name, round)}` : numeral("GENESIS", round);
  return (
    <div className="beat">
      <span className="label">{B.label}</span>
      <span className="label beat-r">{B.win}</span>
      {king ? (
        <a className="beat-name" href={hubUrl(king.hf_repo)} target="_blank" rel="noopener" title={`${king.name} on Hugging Face`}>
          {name}
        </a>
      ) : (
        <span className="beat-name">{name}</span>
      )}
      <span className="beat-need beat-r">{fill(B.need, { margin })}</span>
      <span className="beat-meta">{crowned ? fill(B.meta, { uid: king.uid ?? "?", ago: ago(king.crowned_at, now) }) : B.genesis}</span>
    </div>
  );
}
