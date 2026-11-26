import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { go } from "../../hooks/useRoute";
import model from "../../content/model.json";
import start from "../../content/start.json";
import { useCanvas } from "../../hooks/useCanvas";
import { useNow } from "../../hooks/useNow";
import { useReducedMotion } from "../../hooks/useReducedMotion";
import { day, hubUrl } from "../../lib/format";
import { fitView, heightFor, pick, placesOf, slicesOf, type View } from "../../lib/ingot";
import { replay, scanOfTime, spotsOf, stepPulls, timeOfScan } from "../../lib/scan";
import { genesisTag } from "../../lib/kings";
import { closedRounds, liveRound } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { colors, isDark } from "../../lib/theme";
import type { King, Quant } from "../../types/feed";
import { IngotLine } from "./IngotLine";
import { IngotTimeline } from "./IngotTimeline";
import { newLayers } from "./ingotLayers";
import { paintIngot } from "./paintIngot";

const ORIGINAL = model.sizes[0].repo;
const LEGEND = ["genesis", "king", "original"] as const;
// how much of the bar must be in view for the scan to start
const START_AT = 0.6;

// a round as one bar the scanner writes king by king toward the BF16 original; a line under it names the king, a
// timeline under that runs the scan back and forth. n is the next king's mould, n + 1 the original. The live round
// is cast in brass and ends in the mould; a closed round, in silver, ends where it closed.
export function KingIngot({ kings, margin, round }: { kings: King[]; margin: number; round?: Quant }) {
  const live = liveRound(kings);
  const quant = round ?? live ?? undefined;
  const closedAt = quant && quant !== live ? (closedRounds(kings).find((r) => r.quant === quant)?.closed ?? null) : null;
  const slices = useMemo(() => slicesOf(kings, quant), [kings, quant]);
  const n = slices.length;
  const places = useMemo(() => placesOf(n), [n]);
  const times = useMemo(() => slices.map((s) => s.at), [slices]);
  const now = useNow(60_000);
  const last = Math.max(closedAt ? Date.parse(closedAt) : now, (times.at(-1) ?? 0) + 3_600_000);
  const run = useMemo(() => replay(times, places.end, last), [times, places.end, last]);
  const still = useReducedMotion();
  const [hover, setHover] = useState<number | null>(null);
  const [scan, setScan] = useState(still ? places.end : 0);
  const col = useRef<HTMLDivElement>(null);
  const track = useRef<HTMLDivElement>(null);
  const layers = useRef(newLayers());
  // the drawing's own state, kept out of React's renders: where the scan is, a replay's start or a glide's target,
  // and how far each king is pulled out
  const st = useRef({
    n,
    places,
    scan,
    playing: null as number | null,
    target: null as number | null,
    hover,
    pulls: new Map<number, number>(),
    view: null as View | null,
  });

  const { box, canvas, kick } = useCanvas({
    // as tall as the bar needs at the column's width, so a phone shows no empty band above it
    heightFor: (w) => heightFor(col.current?.getBoundingClientRect().width ?? w, st.current.places.length),
    draw: ({ ctx, w, h, dpr, now }) => {
      const s = st.current;
      const end = s.places.end;
      let busy = false;
      if (still) s.scan = end;
      else if (s.playing != null) {
        s.scan = run.at((now - s.playing) / 1000);
        if (s.scan >= end) s.playing = null;
        else busy = true;
      } else if (s.target != null) {
        const d = s.target - s.scan;
        s.scan = Math.abs(d) < 0.002 ? s.target : s.scan + d * 0.12;
        if (s.scan === s.target) s.target = null;
        else busy = true;
      }
      if (stepPulls(s.pulls, s.hover, s.scan >= s.n ? s.n - 1 : null, s.n, still)) busy = true;
      const c = col.current?.getBoundingClientRect();
      const b = box.current?.getBoundingClientRect();
      s.view = fitView(c && b ? c.left - b.left : 0, c?.width ?? w, h, s.places.length);
      paintIngot(ctx, {
        view: s.view,
        w,
        h,
        dpr,
        slices,
        scan: s.scan,
        places: s.places,
        hover: s.hover,
        pulls: s.pulls,
        dark: isDark(),
        beam: colors().beam,
        layers: layers.current,
        metal: closedAt ? "silver" : "king",
        closed: closedAt != null,
      });
      // the timeline's handle follows every frame on its own; React hears only when the king under the scan changes
      const first = times[0] ?? last;
      const k = (timeOfScan(s.scan, times, end, last) - first) / Math.max(1, last - first);
      track.current?.style.setProperty("--at", Math.min(1, Math.max(0, k)).toFixed(4));
      setScan(s.scan >= end ? end : Number.isInteger(s.scan) ? s.scan : Math.floor(s.scan) + 0.5);
      return busy;
    },
  });

  // a new king crowned while the page is open: the scanner steps back to it and writes it
  useEffect(() => {
    const s = st.current;
    if (n > s.n && s.playing == null && !still) {
      s.scan = Math.min(s.scan, s.n);
      s.target = places.end;
    }
    s.n = n;
    s.places = places;
    kick();
  }, [n, places, still, kick]);

  // the scan starts once most of the bar is in view, so a phone that opens above it does not miss the start
  useEffect(() => {
    const el = box.current;
    if (!el || still) return;
    const io = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting || e.intersectionRatio < START_AT) return;
        io.disconnect();
        if (st.current.playing == null && st.current.scan === 0) st.current.playing = performance.now() + 200;
        kick();
      },
      { threshold: START_AT },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [box, still, kick]);

  const point = (i: number | null) => {
    st.current.hover = i;
    setHover(i);
    kick();
  };
  const under = (e: PointerEvent<HTMLDivElement>) => {
    const { view, scan: at } = st.current;
    const r = e.currentTarget.getBoundingClientRect();
    return view ? pick(view, e.clientX - r.left, e.clientY - r.top, spotsOf(n, at, places)) : null;
  };
  // a mouse points by moving; a finger by tapping: the first tap on a king pulls it out, a second opens it
  const tapped = useRef(false);
  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch") return;
    const i = under(e);
    if (i !== st.current.hover) point(i);
  };
  const onDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== "touch") return;
    const i = under(e);
    tapped.current = i !== st.current.hover;
    if (tapped.current) point(i);
  };
  const open = (i: number | null) => {
    if (i == null) return;
    if (i === n) {
      if (!closedAt) go(start.ingot.mouldHref);
    } else if (i === n + 1) {
      if (ORIGINAL) window.open(hubUrl(ORIGINAL), "_blank", "noopener");
    } else if (slices[i]?.evalId != null) go(`/eval/${slices[i].evalId}`);
  };
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const right = e.key === "ArrowRight";
      point(Math.max(0, Math.min(n + 1, (hover ?? (right ? -1 : n + 2)) + (right ? 1 : -1))));
    } else if (e.key === "Enter") open(hover);
    else if (e.key === "Escape") point(null);
  };
  const glideTo = (target: number) => {
    Object.assign(st.current, { playing: null, target });
    kick();
  };

  const shown = hover ?? (scan > 0 ? Math.min(n - 1, Math.floor(scan - 1e-9)) : null);
  return (
    <div className="king-ingot">
      <div
        className={`ingot${hover != null ? " pointing" : ""}`}
        ref={box}
        role="group"
        tabIndex={0}
        aria-label={fill(closedAt ? start.ingot.ariaClosed : start.ingot.aria, { n })}
        onPointerMove={onMove}
        onPointerDown={onDown}
        onPointerLeave={(e) => e.pointerType !== "touch" && point(null)}
        onClick={() => {
          if (tapped.current) tapped.current = false;
          else open(hover);
        }}
        onKeyDown={onKey}
        onBlur={() => point(null)}
      >
        <canvas ref={canvas} aria-hidden="true" />
      </div>
      <div className="ingot-under" ref={col}>
        <span className="ingot-line" aria-live="polite">
          <IngotLine
            slice={shown != null && shown < n ? slices[shown] : null}
            place={shown === n ? "mould" : shown === n + 1 ? "original" : "king"}
            writing={hover == null && scan < n}
            margin={margin}
            reigning={slices.at(-1)?.numeral ?? "the king"}
            closedAt={closedAt}
            genesis={genesisTag(quant)}
          />
        </span>
        <span className="ingot-key">
          {LEGEND.map((k) => (
            <span key={k}>
              <i className={k === "king" && closedAt ? "king silver" : k} />
              {fill(start.ingot.legend[k], { genesis: genesisTag(quant) })}
            </span>
          ))}
        </span>
      </div>
      <IngotTimeline
        slices={slices}
        track={track}
        last={last}
        end={closedAt ? day(Date.parse(closedAt)) : start.ingot.now}
        reached={Math.ceil(scan)}
        hover={hover}
        onScrub={(t) => glideTo(scanOfTime(t, times, places.end, last))}
        onPlay={() => {
          Object.assign(st.current, { playing: performance.now(), target: null });
          kick();
        }}
      />
    </div>
  );
}
