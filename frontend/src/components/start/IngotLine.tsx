import start from "../../content/start.json";
import { day, pct } from "../../lib/format";
import { CELLS, type Slice } from "../../lib/ingot";
import { fill } from "../../lib/text";

const t = start.ingot;

// one quiet line under the bar: the king being written or pointed at, the next king's mould, or the original
export function IngotLine({
  slice,
  place,
  writing,
  margin,
  reigning,
  closedAt,
  genesis,
}: {
  slice: Slice | null;
  place: "king" | "mould" | "original";
  writing: boolean;
  margin: number;
  reigning: string;
  // the day a closed round ended, if this bar is one; the genesis model's name
  closedAt: string | null;
  genesis: string;
}) {
  if (place === "mould" && closedAt)
    return (
      <>
        <b>{t.closed}</b> · {fill(t.closedNote, { date: day(Date.parse(closedAt)), king: reigning })}
      </>
    );
  if (place === "mould")
    return (
      <>
        <b>{t.mould}</b> · {fill(t.mouldNote, { margin, king: reigning })}
      </>
    );
  if (place === "original")
    return (
      <>
        <b>{t.original}</b> · <span className="ink">{fill(t.originalNote, { all: CELLS })}</span>
      </>
    );
  if (!slice) return null;
  return (
    <>
      {writing ? `${t.writing} ` : ""}
      <b>{slice.genesis ? slice.numeral : `King ${slice.numeral}`}</b> · {day(slice.at)} ·{" "}
      {slice.genesis ? (
        fill(t.genesisNote, { all: CELLS })
      ) : (
        <>
          <span className="ink">{fill(t.king, { cells: slice.cells, all: CELLS })}</span> ·{" "}
          {fill(t.gain, { gain: pct(slice.gain), genesis })}
        </>
      )}
    </>
  );
}
