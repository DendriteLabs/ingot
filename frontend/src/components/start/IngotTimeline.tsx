import { useState, type PointerEvent, type RefObject } from "react";
import start from "../../content/start.json";
import { day } from "../../lib/format";
import type { Slice } from "../../lib/ingot";
import { sliceName } from "./IngotLine";

interface Props {
  slices: Slice[];
  // the track, where the scan's place is written as --at (0 to 1) each frame; and the timeline's end
  track: RefObject<HTMLDivElement>;
  last: number;
  // what the timeline's end is called: now, or the day a closed round ended
  end: string;
  // the kings the scan has reached, and the pointed one
  reached: number;
  hover: number | null;
  onScrub: (t: number) => void;
  onPlay: () => void;
}

// the kings on real time, from genesis to now: dragging runs the scan back and forth, ▶ replays it
export function IngotTimeline({ slices, track, last, end, reached, hover, onScrub, onPlay }: Props) {
  const first = slices[0]?.at ?? last;
  const pos = (t: number) => `${(100 * (t - first)) / Math.max(1, last - first)}%`;
  const [dragging, setDragging] = useState<number | null>(null);
  const scrub = (e: PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const t = first + Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (last - first);
    setDragging(t);
    onScrub(t);
  };
  return (
    <div className="ingot-timeline">
      <button type="button" className="ingot-play" aria-label={start.ingot.replay} onClick={onPlay}>
        ▶
      </button>
      <div
        className="ingot-track"
        ref={track}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          scrub(e);
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) scrub(e);
        }}
        onPointerUp={() => setDragging(null)}
      >
        <i className="ingot-rail" />
        <i className="ingot-run" />
        {slices.map((s, i) => (
          <i
            key={s.name}
            className={`ingot-tick${s.genesis ? " genesis" : ""}${i === slices.length - 1 ? " reign" : ""}${i >= reached ? " ahead" : ""}${i === hover ? " on" : ""}`}
            style={{ left: pos(s.at) }}
            title={sliceName(s)}
          />
        ))}
        <i className="ingot-handle" />
        <span className="ingot-ends">
          <span>{day(first)}</span>
          <span>{end}</span>
        </span>
        {dragging != null ? (
          <span className="ingot-when" style={{ left: pos(dragging) }}>
            {day(dragging)}
          </span>
        ) : null}
      </div>
    </div>
  );
}
