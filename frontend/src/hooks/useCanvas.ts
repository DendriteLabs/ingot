import { useCallback, useEffect, useRef } from "react";

export interface Frame {
  ctx: CanvasRenderingContext2D;
  w: number;
  h: number;
  dpr: number;
  now: number;
}

// past 2× a phone's screen shows no sharper picture, only more pixels to fill each frame; and no canvas is asked
// for more pixels than a browser will give one
const MAX_RATIO = 2;
const MAX_SIDE = 8192;
const ratio = () => Math.min(MAX_RATIO, window.devicePixelRatio || 1);

// calls back when the screen's pixel ratio changes (browser zoom, a window moved to another screen). A resolution
// query only says that its own value stopped matching, so it is asked again at each new ratio
export function onPixelRatio(change: () => void): () => void {
  let stop = () => {};
  const arm = () => {
    const query = window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
    const heard = () => {
      stop();
      arm();
      change();
    };
    query.addEventListener("change", heard);
    stop = () => query.removeEventListener("change", heard);
  };
  arm();
  return () => stop();
}

interface Options {
  // paints one frame; returns true to be called again on the next one
  draw: (f: Frame) => boolean;
  // the canvas height for a width, when the box does not set one
  heightFor?: (width: number) => number;
  onResize?: (w: number, h: number) => void;
  // each time the canvas comes into view
  onShow?: () => void;
  threshold?: number;
}

// a canvas sized to its box at the screen's pixel ratio, painted in animation frames only while it is on screen;
// kick() asks for a frame after a change (data, pointer, theme). The box's size and the pixel ratio are read in one
// place, fit(): on every resize of the box, on every change of the ratio, and before each frame, so a frame never
// paints at one scale into a canvas sized for another. Each frame starts on a canvas cleared whole, its transform set
// from the canvas's own pixels
export function useCanvas(options: Options) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const latest = useRef(options);
  latest.current = options;
  const kickRef = useRef(() => {});

  useEffect(() => {
    const el = canvas.current;
    const wrap = box.current;
    const ctx = el?.getContext("2d");
    if (!el || !wrap || !ctx) return;
    let w = 0;
    let h = 0;
    let dpr = 0;
    let frame = 0;
    let visible = false;

    // the canvas for a box width: its CSS size, its pixels and the ratio between them; true when any of them changed
    const fit = (width: number, height: number) => {
      const { heightFor, onResize } = latest.current;
      const nh = heightFor ? heightFor(width) : height;
      const nd = Math.min(ratio(), MAX_SIDE / Math.max(1, width, nh));
      if (width === w && nh === h && nd === dpr) return false;
      const resized = width !== w || nh !== h;
      [w, h, dpr] = [width, nh, nd];
      if (heightFor) el.style.height = `${h}px`;
      const [pw, ph] = [Math.max(1, Math.round(w * dpr)), Math.max(1, Math.round(h * dpr))];
      if (el.width !== pw) el.width = pw;
      if (el.height !== ph) el.height = ph;
      if (resized) onResize?.(w, h);
      return true;
    };
    // the box as the observer last saw it, for a change of the ratio alone
    const seen = { w: 0, h: 0 };
    const measure = () => fit(seen.w, seen.h);

    const tick = (now: number) => {
      frame = 0;
      // a ratio that changed without a word (no query fired, no resize) is caught here
      if (Math.min(ratio(), MAX_SIDE / Math.max(1, w, h)) !== dpr) measure();
      if (!w || !h) return;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, el.width, el.height);
      // the canvas's pixels are whole, so the scale that fills it exactly can differ from the ratio by a hair
      ctx.setTransform(el.width / w, 0, 0, el.height / h, 0, 0);
      if (latest.current.draw({ ctx, w, h, dpr, now }) && visible) frame = requestAnimationFrame(tick);
    };
    const kick = () => {
      if (!frame && visible && w) frame = requestAnimationFrame(tick);
    };
    kickRef.current = kick;

    const ro = new ResizeObserver(([entry]) => {
      Object.assign(seen, { w: entry.contentRect.width, h: entry.contentRect.height });
      measure();
      kick();
    });
    const offRatio = onPixelRatio(() => {
      measure();
      kick();
    });
    const io = new IntersectionObserver(
      ([entry]) => {
        const was = visible;
        visible = entry.isIntersecting;
        if (visible && !was) latest.current.onShow?.();
        kick();
      },
      { threshold: latest.current.threshold ?? 0 },
    );
    // the theme switch repaints in the new colours
    const mo = new MutationObserver(kick);
    ro.observe(wrap);
    io.observe(wrap);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => {
      ro.disconnect();
      io.disconnect();
      mo.disconnect();
      offRatio();
      cancelAnimationFrame(frame);
      kickRef.current = () => {};
    };
  }, []);

  const kick = useCallback(() => kickRef.current(), []);
  return { box, canvas, kick };
}
