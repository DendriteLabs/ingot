import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { go } from "../../hooks/useRoute";
import model from "../../content/model.json";
import page from "../../content/page.json";
import start from "../../content/start.json";
import { useCanvas } from "../../hooks/useCanvas";
import { useNow } from "../../hooks/useNow";
import { useReducedMotion } from "../../hooks/useReducedMotion";
import { day, hubUrl } from "../../lib/format";
import { barOf, castAt, endsOf, fitView, pick, placesOf, slicesOf, spanOf, type View } from "../../lib/ingot";
import { replay, scanOfTime, timeOfScan } from "../../lib/scan";
import { baselineOf, genesisTag } from "../../lib/kings";
import { closedRounds, liveRound, roundSlug } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { colors, isDark } from "../../lib/theme";
import type { Dataset, King, Quant } from "../../types/feed";
import { IngotLine } from "./IngotLine";
import { IngotTimeline } from "./IngotTimeline";
import { newLayers, paintIngot } from "./paintIngot";

const ORIGINAL = model.rounds.q2.teacher;
const LEGEND = ["genesis", "king", "original"] as const;
// with a closed dataset chapter in the bar, its kings are named before the newest chapter's
const LEGEND_ERA = ["genesis", "era", "king", "original"] as const;
// how much of the bar must be in view for the casting to start
const START_AT = 0.6;
// an inert bar is at the top of its page: it starts as soon as some of it shows
const START_INERT = 0.15;
// a light crosses the metal once every PERIOD, taking PASS; between passes nothing is painted
// a pointed king's blocks rise this far, in this long
const RISE_PX = 6;
const RISE_MS = 180;
const PERIOD = 9000;
const PASS = 3200;
// an inert bar fills in one even sweep from empty to where the round stands, in this many seconds
const SWEEP_S = 2.4;
const smooth = (t: number) => t * t * (3 - 2 * t);

// a round as one bar of blocks cast king by king toward the BF16 original, which is the whole bar; a line under it
// names the king, a timeline under that runs the casting back and forth. n is the next king's blocks, n + 1 the
// original. The live round is cast in brass; a closed round, in silver, ends where it closed. In a round that started
// again on a new dataset the kings of the dataset before are one silver slice, which opens the lineage.
// settled: the bar stands cast from the start, with no pour to watch (a bar switched to)
export function KingIngot({
  kings,
  margin,
  round,
  datasets,
  settled = false,
  zoom = false,
  inert = false,
}: {
  kings: King[];
  margin: number;
  round?: Quant;
  datasets?: Dataset[];
  settled?: boolean;
  // the bar as the first part of the way to the original, the part named under it, in place of the whole way
  zoom?: boolean;
  // the bar is a picture: nothing on it answers the pointer or the keyboard
  inert?: boolean;
}) {
  const live = liveRound(kings);
  const quant = round ?? live ?? undefined;
  const closedAt =
    quant && quant !== live ? (closedRounds(kings).find((r) => r.quant === quant)?.closed ?? null) : null;
  const slices = useMemo(() => slicesOf(kings, quant, datasets), [kings, quant, datasets]);
  const era = slices.find((s) => s.era);
  // the scale is said under a bar that started again on a new dataset, where the fill is short; a zoomed bar's span
  // follows the reigning king's gain
  const span = zoom ? spanOf(slices.at(-1)?.gain ?? 0) : 100;
  const scale = era || span < 100 ? { span, gain: slices.at(-1)?.gain ?? 0, genesis: baselineOf(quant) } : null;
  const n = slices.length;
  const places = useMemo(() => placesOf(n), [n]);
  const times = useMemo(() => slices.map((s) => s.at), [slices]);
  const now = useNow(60_000);
  const last = Math.max(closedAt ? Date.parse(closedAt) : now, (times.at(-1) ?? 0) + 3_600_000);
  const run = useMemo(() => replay(times, places.end, last), [times, places.end, last]);
  const still = useReducedMotion();
  const [hover, setHover] = useState<number | null>(null);
  const [scan, setScan] = useState(still || settled ? places.end : 0);
  const track = useRef<HTMLDivElement>(null);
  const layers = useRef(newLayers());
  // the drawing's own state, kept out of React's renders: where the scan is, a replay's start or a glide's target,
  // the view and how many blocks each king fills in it
  const st = useRef({
    n,
    places,
    scan,
    playing: null as number | null,
    target: null as number | null,
    hover,
    view: null as View | null,
    ends: [0] as number[],
    lifts: new Map<number, number>(),
    last: 0,
  });

  const { box, canvas, kick } = useCanvas({
    draw: ({ ctx, w, h, dpr, now }) => {
      const s = st.current;
      const end = s.places.end;
      let busy = false;
      if (still) s.scan = end;
      else if (s.playing != null) {
        const sec = (now - s.playing) / 1000;
        s.scan = inert ? end * smooth(Math.min(1, Math.max(0, sec) / SWEEP_S)) : run.at(sec);
        if (s.scan >= end) s.playing = null;
        else busy = true;
      } else if (s.target != null) {
        const d = s.target - s.scan;
        s.scan = Math.abs(d) < 0.002 ? s.target : s.scan + d * 0.12;
        if (s.scan === s.target) s.target = null;
        else busy = true;
      }
      // the pointed king rises and the others sink back, RISE_MS each way; at once with less motion
      // a frame after a pause counts as one frame, so a rise never starts with a jump
      const step = still ? 1 : Math.min(40, Math.max(0, now - s.last)) / RISE_MS;
      s.last = now;
      if (s.hover != null && s.hover < s.n && !s.lifts.has(s.hover)) s.lifts.set(s.hover, 0);
      s.lifts.forEach((t, k) => {
        const next = k === s.hover ? Math.min(1, t + step) : Math.max(0, t - step);
        if (next <= 0) s.lifts.delete(k);
        else s.lifts.set(k, next);
        if (next > 0 && next < 1) busy = true;
      });
      s.view = fitView(w, h, dpr);
      const bar = barOf(s.view.cols);
      s.ends = endsOf(slices, bar, span);
      const phase = (now % PERIOD) / PASS;
      const light = still || phase >= 1 ? null : -0.2 + 1.4 * (phase * phase * (3 - 2 * phase));
      if (light != null) busy = true;
      paintIngot(ctx, {
        view: s.view,
        bar,
        w,
        h,
        dpr,
        slices,
        ends: s.ends,
        cast: inert ? Math.round((s.ends.at(-1) ?? 0) * Math.min(1, s.scan / end)) : castAt(s.scan, s.ends),
        pouring: s.scan < (inert ? end : s.n),
        hover: s.hover,
        lifts: s.lifts,
        risePx: still ? 0 : Math.min(RISE_PX, s.view.s * 0.4),
        dark: isDark(),
        beam: colors().beam,
        metal: closedAt ? "silver" : "king",
        closed: closedAt != null,
        light,
        layers: layers.current,
      });
      // the timeline's handle follows every frame on its own; React hears only when the king under the scan changes
      const first = times[0] ?? last;
      // an inert bar's handle is where its fill is: the same share of the way
      const k = inert ? s.scan / end : (timeOfScan(s.scan, times, end, last) - first) / Math.max(1, last - first);
      track.current?.style.setProperty("--at", Math.min(1, Math.max(0, k)).toFixed(4));
      setScan(s.scan >= end ? end : Number.isInteger(s.scan) ? s.scan : Math.floor(s.scan) + 0.5);
      return busy;
    },
  });

  // the light's next pass
  useEffect(() => {
    if (still) return;
    const timer = window.setInterval(kick, 500);
    return () => window.clearInterval(timer);
  }, [still, kick]);

  // a new king crowned while the page is open: the casting steps back to it and pours it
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
    if (!el || still || settled) return;
    const io = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting || e.intersectionRatio < (inert ? START_INERT : START_AT)) return;
        io.disconnect();
        if (st.current.playing == null && st.current.scan === 0) st.current.playing = performance.now() + 200;
        kick();
      },
      { threshold: inert ? START_INERT : START_AT },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [box, still, settled, inert, kick]);

  const point = (i: number | null) => {
    st.current.hover = i;
    setHover(i);
    kick();
  };
  const under = (e: PointerEvent<HTMLDivElement>) => {
    const { view, scan: at, ends } = st.current;
    const r = e.currentTarget.getBoundingClientRect();
    return view ? pick(view, barOf(view.cols), e.clientX - r.left, e.clientY - r.top, ends, castAt(at, ends)) : null;
  };
  // a mouse points by moving; a finger by tapping: the first tap on a king lights it, a second opens it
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
    } else if (slices[i]?.era && quant) go(`${page.links.dashboard}?round=${roundSlug(quant)}#lineage`);
    else if (slices[i]?.evalId != null) go(`/eval/${slices[i].evalId}`);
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

  // the line names what is pointed at, or the king being cast; a bar at rest says nothing
  const shown = hover ?? (scan > 0 && scan < n ? Math.floor(scan - 1e-9) : null);
  return (
    <div className={settled ? "king-ingot settled" : "king-ingot"} data-span={span}>
      <div
        className={`ingot${!inert && hover != null ? " pointing" : ""}`}
        ref={box}
        role={inert ? "img" : "group"}
        aria-label={fill(closedAt ? start.ingot.ariaClosed : start.ingot.aria, { n })}
        {...(inert
          ? {}
          : {
              tabIndex: 0,
              onPointerMove: onMove,
              onPointerDown: onDown,
              onPointerLeave: (e: PointerEvent<HTMLDivElement>) => e.pointerType !== "touch" && point(null),
              onClick: () => {
                if (tapped.current) tapped.current = false;
                else open(hover);
              },
              onKeyDown: onKey,
              onBlur: () => point(null),
            })}
      >
        <canvas ref={canvas} aria-hidden="true" />
      </div>
      <div className="ingot-under">
        {inert ? null : (
          <span className="ingot-line" aria-live="polite">
            <IngotLine
              slice={shown != null && shown < n ? slices[shown] : null}
              place={shown === n ? "next" : shown === n + 1 ? "original" : "king"}
              writing={hover == null && scan < n}
              margin={margin}
              closedAt={closedAt}
              genesis={genesisTag(quant)}
              scale={scale}
            />
          </span>
        )}
        <span className="ingot-key">
          {(era ? LEGEND_ERA : LEGEND).map((k) => (
            <span key={k}>
              <i
                className={
                  (k === "king" && closedAt) || (k === "era" && !closedAt) ? "king silver" : k === "era" ? "king" : k
                }
              />
              {k === "era"
                ? start.ingot.eraKey
                : k === "original" && span < 100
                  ? // a zoomed bar's outline ends short of the original
                    fill(page.dataset.barEnd, { span })
                  : k === "king" && era
                    ? start.ingot.sinceKey
                    : start.ingot.legend[k]}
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
        onScrub={(t) => {
          const first = times[0] ?? last;
          glideTo(inert ? (places.end * (t - first)) / Math.max(1, last - first) : scanOfTime(t, times, places.end, last));
        }}
        onPlay={() => {
          Object.assign(st.current, { playing: performance.now(), target: null });
          kick();
        }}
      />
    </div>
  );
}
