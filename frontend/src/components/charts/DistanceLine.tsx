import { useMemo, useRef, useState, type PointerEvent } from "react";
import { useWidth } from "../../hooks/useWidth";
import { hubUrl } from "../../lib/format";
import { END, ladderMarks, placeLabels, START, type KlLadder } from "../../lib/ladder";
import { nearest, pointerShare, SNAP } from "../../lib/nearest";
import { Crosshair } from "./Crosshair";

// a resting label's width: its name over its KL and size
const LABEL_PX = 104;

interface Props {
  ladder: KlLadder;
  king: { name: string; hf_repo: string } | null;
  kingLabel: string;
  gb: number;
  teacherRepo: string;
  // the original's size, for each model's share of it
  originalGb: number;
}

// every model as a point on one line out from the original; the king in brass.
// A line follows the pointer and reads the KL under it; near a model it snaps there and shows its numbers, a click opens it.
export function DistanceLine({ ladder, king, kingLabel, gb, teacherRepo, originalGb }: Props) {
  const { marks, top } = useMemo(
    () => ladderMarks(ladder, king, kingLabel, gb),
    [ladder, king, kingLabel, gb],
  );
  const line = useRef<HTMLDivElement>(null);
  const width = useWidth(line);
  const slots = useMemo(() => placeLabels(marks, width ? (100 * LABEL_PX) / width : 9), [marks, width]);
  const farUp = slots.some((slot) => slot.far && !slot.below);
  const farDown = slots.some((slot) => slot.far && slot.below);
  const [x, setX] = useState<number | null>(null);
  const on =
    x == null
      ? null
      : nearest(
          marks.map((m) => m.pos),
          x,
          SNAP,
        );
  const repo = (i: number) => marks[i].repo ?? teacherRepo;
  const kl = (m: (typeof marks)[number]) => (m.kl === 0 ? "0" : m.kl.toFixed(3));
  const share = (v: number) => Math.round((100 * v) / originalGb);

  const move = (e: PointerEvent<HTMLDivElement>) => setX(pointerShare(e));
  const open = () => {
    if (on != null) window.open(hubUrl(repo(on)), "_blank", "noopener");
  };

  return (
    <>
      <ol className="dlist" aria-label="KL to the original, by model">
        {marks.map((m, i) => (
          <li key={m.label} className={m.king ? "king" : undefined}>
            <a href={hubUrl(repo(i))} target="_blank" rel="noopener">{m.label}</a>
            <span className="num">{kl(m)}</span>
            <span className="num muted">{+m.gb.toPrecision(3)} GB</span>
            <i aria-hidden="true" style={{ width: `${m.pos}%` }} />
          </li>
        ))}
      </ol>
      <div
        ref={line}
        className={`dline${farUp ? " far-up" : ""}${farDown ? " far-down" : ""}${on != null ? " pointing" : ""}`}
        role="list"
        aria-label="KL to the original, by model"
        onPointerMove={move}
        onPointerLeave={() => setX(null)}
        onClick={open}
      >
        <i className="dline-track" aria-hidden="true" />
        {x != null ? (
          <Crosshair
            x={on != null ? marks[on].pos : x}
            reading={on != null ? undefined : `KL ${((x * top) / 100).toFixed(3)}`}
          />
        ) : null}
        {marks.map((m, i) => (
          <div
            key={m.label}
            role="listitem"
            className={`dline-mark${m.king ? " king" : ""}${slots[i].below ? " below" : ""}${slots[i].far ? " far" : ""}${m.pos > END ? " at-end" : m.pos < START ? " at-start" : ""}${on === i ? " on" : ""}`}
            style={{ left: `${m.pos}%` }}
          >
            <i aria-hidden="true" />
            <span className="dline-label">
              <a href={hubUrl(repo(i))} target="_blank" rel="noopener" onClick={(e) => e.stopPropagation()}>
                {m.label}
              </a>
              {on === i ? (
                <>
                  <small className="num">{`KL ${kl(m)} · ${+m.gb.toPrecision(3)} GB`}</small>
                  <small className="num">{`${share(m.gb)}% of the original's size`}</small>
                </>
              ) : (
                <>
                  <small className="num">{kl(m)}</small>
                  <small className="num">{`${+m.gb.toPrecision(3)} GB`}</small>
                </>
              )}
            </span>
          </div>
        ))}
      </div>
    </>
  );
}
