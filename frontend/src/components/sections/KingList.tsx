import page from "../../content/page.json";
import { ago, hubUrl, pct } from "../../lib/format";
import { kingName, numeral, type RankedKing } from "../../lib/kings";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";

const L = page.kings.list;

// beside the lineage: the competition's kings since its dataset, newest first, each with how far below genesis it
// is; the reigning one marked. Last, where the line starts: the king reigning when the dataset changed, else genesis
export function KingList({
  kings,
  round,
  chapter,
  start,
  genesisRepo,
  now,
}: {
  kings: RankedKing[];
  round: Quant;
  // the dataset chapter the lineage shows
  chapter: number;
  // where the line starts, below genesis in %: 0 at genesis, the reigning king's on a dataset that replaced another
  start: number;
  genesisRepo: string | null;
  now: number;
}) {
  const crowned = kings.filter((k) => k.submission_id);
  const shown = crowned.filter((k) => k.chapter === chapter).reverse();
  const before = crowned.filter((k) => k.chapter < chapter).at(-1) ?? null;
  return (
    <ol className="king-list" aria-label={L.label}>
      {shown.map((k, i) => (
        <li key={k.id} className={i === 0 ? "current" : undefined}>
          <span className="king-list-n">{numeral(k.name, round)}</span>
          <span className="king-list-who">
            <a href={hubUrl(k.hf_repo)} target="_blank" rel="noopener" title={`${k.name} on Hugging Face`}>
              {k.name}
            </a>
            <span className="king-list-meta">{fill(L.crowned, { ago: ago(k.crowned_at, now) })}</span>
          </span>
          <span className="king-list-gain">{pct(k.gain)}</span>
        </li>
      ))}
      <li className={shown.length ? "start" : "start current"}>
        <span className="king-list-n">{before ? numeral(before.name, round) : ""}</span>
        <span className="king-list-who">
          {before ? (
            <a href={hubUrl(before.hf_repo)} target="_blank" rel="noopener" title={`${before.name} on Hugging Face`}>
              {before.name}
            </a>
          ) : genesisRepo ? (
            <a href={hubUrl(genesisRepo)} target="_blank" rel="noopener" title={`${genesisRepo} on Hugging Face`}>
              {kingName("GENESIS", round)}
            </a>
          ) : (
            kingName("GENESIS", round)
          )}
          <span className="king-list-meta">{before ? L.restart : L.genesis}</span>
        </span>
        <span className="king-list-gain">{pct(start)}</span>
      </li>
    </ol>
  );
}
