import { useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

interface Props {
  // everything but the size and the cursor hook; a new object rebuilds the chart (theme, metric)
  options: Omit<uPlot.Options, "width" | "height">;
  data: uPlot.AlignedData;
  height: number;
  // time window in seconds; null fits all the data
  range?: [number, number] | null;
  // per series after x: false hides it
  shown?: boolean[];
  onCursor?: (idx: number | null) => void;
  // picks the point under the pointer (plot-area CSS pixels) instead of the closest along x; its series alone get a ring
  pick?: (u: uPlot, left: number, top: number) => { idx: number; series: number } | null;
  // with pick: the pointer on the plot but on no point, as the values under it and its place in the chart's box
  // (CSS pixels); null when it leaves or reads a point
  onFree?: (at: { x: number; y: number; left: number; top: number } | null) => void;
  label: string;
}

const span = (r: [number, number] | null) => (r ? r[1] - r[0] : null);

// a uPlot chart that follows its box's width; drag to zoom, double-click to reset.
// A zoom outlives new data and a rebuild: the feed refreshes while someone reads a part of the chart
export function UPlot({ options, data, height, range = null, shown, onCursor, pick, onFree, label }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const chart = useRef<uPlot | null>(null);
  const latest = useRef({ data, range, shown, onCursor, pick, onFree });
  latest.current = { data, range, shown, onCursor, pick, onFree };
  // the x window someone dragged to, null while the chart fits its data or range
  const zoom = useRef<{ min: number; max: number } | null>(null);
  const fitting = useRef(false);
  const windowSpan = useRef(span(range));

  const fit = (u: uPlot) => {
    const { range: r, data: d } = latest.current;
    const xs = d[0] as number[];
    if (!xs.length) return;
    const [min, max] = r ?? [xs[0], xs[xs.length - 1]];
    fitting.current = true;
    u.setScale("x", zoom.current ?? { min, max });
    fitting.current = false;
  };

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    // one pick per pointer position, shared by every series asking for its index
    let picked = { left: NaN, top: NaN, hit: null as { idx: number; series: number } | null };
    const pickAt = (u: uPlot) => {
      const { left = -1, top = -1 } = u.cursor;
      if (left !== picked.left || top !== picked.top)
        picked = { left, top, hit: left < 0 ? null : (latest.current.pick?.(u, left, top) ?? null) };
      return picked.hit;
    };
    const cursor: uPlot.Cursor = latest.current.pick
      ? {
          ...options.cursor,
          dataIdx: (u, series, closest) =>
            series === 0 ? closest : pickAt(u)?.series === series ? pickAt(u)!.idx : null,
        }
      : (options.cursor ?? {});
    const u = new uPlot(
      {
        ...options,
        cursor,
        width: Math.max(240, el.clientWidth),
        height,
        hooks: {
          ...options.hooks,
          setScale: [
            ...(options.hooks?.setScale ?? []),
            (p, key) => {
              if (key === "x" && !fitting.current && chart.current === p)
                zoom.current = { min: p.scales.x.min!, max: p.scales.x.max! };
            },
          ],
          setCursor: [
            (p) => {
              const hit = latest.current.pick ? pickAt(p) : null;
              // the cursor line stands on the point the pointer reads; uPlot's own cursor stays where the pointer
              // is, since moving it would swallow the click that opens the point
              const line = p.root.querySelector<HTMLElement>(".u-cursor-x");
              if (hit && line)
                line.style.transform = `translate(${Math.round(p.valToPos((p.data[0] as number[])[hit.idx], "x"))}px, 0)`;
              latest.current.onCursor?.(latest.current.pick ? (hit?.idx ?? null) : (p.cursor.idx ?? null));
              const { left = -1, top = -1 } = p.cursor;
              const free = latest.current.pick && !hit && left >= 0 && top >= 0;
              // off a point the line goes back to the pointer, where uPlot keeps it
              if (free && line) line.style.transform = `translate(${Math.round(left)}px, 0)`;
              latest.current.onFree?.(
                free
                  ? {
                      x: p.posToVal(left, "x"),
                      y: p.posToVal(top, "y"),
                      left: p.over.offsetLeft + left,
                      top: p.over.offsetTop + top,
                    }
                  : null,
              );
            },
          ],
        },
      },
      latest.current.data,
      el,
    );
    chart.current = u;
    latest.current.shown?.forEach((show, i) => u.setSeries(i + 1, { show }));
    fit(u);
    // uPlot's double-click resets to all the data; this goes back to the chosen window and forgets the zoom
    const reset = () => {
      zoom.current = null;
      fit(u);
    };
    el.addEventListener("dblclick", reset);
    // uPlot remembers where its plot area is on screen and asks again only on a scroll or a resize of the window;
    // when the page moves the chart some other way (a line above it wraps, a notice closes, a font arrives), the
    // remembered place is wrong and a band of the plot stops answering. The place is checked on every pointer move,
    // before uPlot reads the pointer
    let at = { left: NaN, top: NaN };
    const place = () => {
      const r = u.over.getBoundingClientRect();
      if (r.left !== at.left || r.top !== at.top) {
        at = { left: r.left, top: r.top };
        u.syncRect(true);
      }
    };
    el.addEventListener("pointermove", place, true);
    el.addEventListener("pointerenter", place, true);
    const ro = new ResizeObserver(([entry]) =>
      u.setSize({ width: Math.max(240, Math.round(entry.contentRect.width)), height }),
    );
    ro.observe(el);
    return () => {
      el.removeEventListener("dblclick", reset);
      el.removeEventListener("pointermove", place, true);
      el.removeEventListener("pointerenter", place, true);
      ro.disconnect();
      u.destroy();
      chart.current = null;
    };
  }, [options, height]);

  useEffect(() => {
    const u = chart.current;
    if (!u) return;
    // a new window (24h, 7d, all) drops the zoom; the same window sliding with the clock keeps it
    if (span(range) !== windowSpan.current) zoom.current = null;
    windowSpan.current = span(range);
    u.setData(data, false);
    fit(u);
  }, [data, range]);

  useEffect(() => {
    const u = chart.current;
    if (!u || !shown) return;
    shown.forEach((show, i) => {
      if (u.series[i + 1] && u.series[i + 1].show !== show) u.setSeries(i + 1, { show });
    });
  }, [shown]);

  return <div ref={box} className="uplot-box" role="img" aria-label={label} />;
}
