import page from "../../content/page.json";
import start from "../../content/start.json";
import { day, pct } from "../../lib/format";
import type { Slice } from "../../lib/ingot";
import { fill } from "../../lib/text";

const t = start.ingot;
const D = page.dataset;

// what a slice is called: the genesis by its name, a king by its numeral, a closed chapter's kings by their span
export const sliceName = (s: Slice) =>
  s.genesis ? s.numeral : s.era ? fill(s.era.kings > 1 ? t.era : t.eraOne, { first: s.era.first, last: s.era.last }) : `King ${s.numeral}`;

// a few words under the bar: the king being cast or pointed at with its gain, the next king's blocks, or the
// original; nothing while the bar rests
export function IngotLine({
  slice,
  place,
  writing,
  margin,
  closedAt,
  genesis,
  scale = null,
}: {
  slice: Slice | null;
  place: "king" | "next" | "original";
  writing: boolean;
  margin: number;
  // the day a closed round ended, if this bar is one; the genesis model's name
  closedAt: string | null;
  genesis: string;
  // what the bar's length stands for, said while the bar rests: the whole way to the original, or its first part
  scale?: { span: number; gain: number; genesis: string } | null;
}) {
  if (place === "next" && closedAt)
    return (
      <>
        <b>{t.closed}</b> · {fill(t.closedNote, { date: day(Date.parse(closedAt)) })}
      </>
    );
  if (place === "next")
    return (
      <>
        <b>{t.mould}</b> · {fill(t.mouldNote, { margin })}
      </>
    );
  if (place === "original" && scale && scale.span < 100)
    return (
      <>
        <b>{fill(D.barEnd, { span: scale.span })}</b> · {D.barEndNote}
      </>
    );
  if (place === "original")
    return (
      <>
        <b>{t.original}</b> · <span className="ink">{t.originalNote}</span>
      </>
    );
  if (!slice && scale)
    return scale.span < 100 ? (
      <span className="ingot-scale" title={fill(D.barZoomTitle, { span: scale.span, genesis: scale.genesis })}>
        {fill(D.barZoom, { span: scale.span })}
        {/* the whole way as a strip: the part the bar shows, and how much of it is filled */}
        <i aria-hidden="true">
          <i style={{ width: `${scale.span}%` }}>
            <i style={{ width: `${Math.min(100, (100 * scale.gain) / scale.span)}%` }} />
          </i>
        </i>
      </span>
    ) : (
      <span className="ingot-scale">{fill(D.barTrue, { genesis: scale.genesis })}</span>
    );
  if (!slice) return null;
  if (slice.era)
    return (
      <>
        <b>{sliceName(slice)}</b> ·{" "}
        <span className="ink">{fill(t.eraNote, { was: slice.era.was, gain: pct(slice.gain), dataset: slice.on ?? "" })}</span>
      </>
    );
  return (
    <>
      {writing ? `${t.writing} ` : ""}
      <b>{sliceName(slice)}</b> ·{" "}
      {slice.genesis ? (
        t.genesisNote
      ) : (
        <span className="ink">{slice.on ? fill(t.gainOn, { gain: pct(slice.gain), dataset: slice.on }) : fill(t.gain, { gain: pct(slice.gain), genesis })}</span>
      )}
    </>
  );
}
