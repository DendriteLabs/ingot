import { useCallback, useEffect, useRef } from "react";

export interface Frame {
  ctx: CanvasRenderingContext2D;
  w: number;
  h: number;
  dpr: number;
  now: number;
}

// past 2× a phone's screen shows no sharper picture, only more pixels to fill each frame
const ratio = () => Math.min(2, window.devicePixelRatio || 1);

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
// kick() asks for a frame after a change (data, pointer, theme)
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
    let frame = 0;
    let visible = false;

    const tick = (now: number) => {
      frame = 0;
      const dpr = ratio();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (latest.current.draw({ ctx, w, h, dpr, now }) && visible) frame = requestAnimationFrame(tick);
    };
    const kick = () => {
      if (!frame && visible && w) frame = requestAnimationFrame(tick);
    };
    kickRef.current = kick;

    const ro = new ResizeObserver(([entry]) => {
      const { heightFor, onResize } = latest.current;
      const dpr = ratio();
      w = entry.contentRect.width;
      h = heightFor ? heightFor(w) : entry.contentRect.height;
      if (heightFor) el.style.height = `${h}px`;
      el.width = Math.round(w * dpr);
      el.height = Math.round(h * dpr);
      onResize?.(w, h);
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
      cancelAnimationFrame(frame);
      kickRef.current = () => {};
    };
  }, []);

  const kick = useCallback(() => kickRef.current(), []);
  return { box, canvas, kick };
}
