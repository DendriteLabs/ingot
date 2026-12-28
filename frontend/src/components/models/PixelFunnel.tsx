import { useEffect, useRef, useState } from "react";
import { useCanvas, type Frame } from "../../hooks/useCanvas";
import { useReducedMotion } from "../../hooks/useReducedMotion";
import { isDark } from "../../lib/theme";
import { Icon } from "../ui/Icon";

const smooth = (t: number) => t * t * (3 - 2 * t);
const fade = (t: number) => smooth(Math.min(1, Math.max(0, t)));

// Stagger each group so its pixels interleave as they merge into a single row.
const input = Array.from({ length: 15 * 20 }, (_, i) => ({
  phase: (Math.floor(i / 15) + (i % 3) / 3) / 20,
  lane: (i % 15 - 7) / 7,
  row: Math.floor((i % 15) / 3) - 2,
  dx: Math.random() - .5,
  dy: Math.random() - .5,
  opacity: .3 + Math.random() * .55,
}));

interface Pointer {
  x: number;
  y: number;
  targetX: number;
  targetY: number;
  strength: number;
  inside: boolean;
}

function drawStream({ ctx, w, h, dpr }: Frame, time: number, pointer: Pointer) {
  const size = Math.max(1, Math.round(Math.min(w / 150, 6) * dpr)) / dpr;
  const cx = w / 2;
  const cy = h / 2;
  const reach = cx - h * .22;
  if (reach <= 0) return;
  const radius = Math.min(95, w / 6);
  const dark = isDark();
  const pixel = (x: number, y: number, opacity: number) => {
    if (pointer.strength > .001) {
      const dx = x - pointer.x;
      const dy = y - pointer.y;
      const falloff = Math.max(0, 1 - (dx * dx + dy * dy) / (radius * radius));
      const push = falloff * falloff * pointer.strength * .38;
      x += dx * push;
      y += dy * push;
    }
    ctx.globalAlpha = opacity;
    ctx.fillRect(x - size / 2, y - size / 2, size, size);
  };

  ctx.fillStyle = dark ? "#c9c6be" : "#57534b";
  for (const p of input) {
    const t = (p.phase + time * .115) % 1;
    const spread = 1 - smooth(t);
    const wave = Math.sin(t * 9 + p.phase * 30 + p.lane * 3);
    const x = t * (.66 + .34 * t * t) * reach + size * spread * p.dx * 3;
    const y = h * (.425 * p.lane * spread + p.row * .052 * (1 - spread));
    const drift = size * spread * (p.dy * 1.65 + wave * .75);
    pixel(x, cy + y + drift, p.opacity * fade(t * 3.6) * fade((1 - t) * 18));
  }

  ctx.fillStyle = dark ? "#ffbf00" : "#d89100";
  const columns = Math.round(reach / (size * 2.25));
  for (let i = 0; i < columns; i++) {
    const t = (i / columns + time * .14) % 1;
    const alpha = fade(t * 16) * fade((1 - t) * 3);
    const x = w - (1 - t) * reach;
    for (let row = -1; row <= 1; row++) {
      if ((i + row * 3) % 7 === 0) continue;
      pixel(x, cy + row * size * 1.9, alpha * (row === 0 ? 1 : .68));
    }
  }
  ctx.globalAlpha = 1;
}

export function PixelFunnel() {
  const reduced = useReducedMotion();
  const [paused, setPaused] = useState(false);
  const clock = useRef({ last: 0, time: 0 });
  const pointer = useRef<Pointer>({ x: 0, y: 0, targetX: 0, targetY: 0, inside: false, strength: 0 });
  const { box, canvas, kick } = useCanvas({
    onShow: () => { clock.current.last = 0; },
    draw(frame) {
      const p = pointer.current;
      const timer = clock.current;
      const playing = !paused && !reduced;
      const dt = timer.last && playing ? Math.min((frame.now - timer.last) / 1000, .05) : 0;
      timer.last = playing ? frame.now : 0;
      timer.time += dt;
      const follow = 1 - Math.exp(-dt * 22);
      p.x += (p.targetX - p.x) * follow;
      p.y += (p.targetY - p.y) * follow;
      p.strength = playing ? p.strength + (Number(p.inside) - p.strength) * (1 - Math.exp(-dt * 10)) : 0;
      drawStream(frame, timer.time, p);
      return playing;
    },
  });
  useEffect(() => { kick(); }, [kick, paused, reduced]);
  return (
    <div className="pixel-funnel" ref={box}>
      <canvas
        ref={canvas}
        aria-hidden="true"
        onPointerMove={(event) => {
          if (event.pointerType === "touch") return;
          const p = pointer.current;
          p.targetX = event.nativeEvent.offsetX;
          p.targetY = event.nativeEvent.offsetY;
          if (!p.inside) {
            p.x = p.targetX;
            p.y = p.targetY;
          }
          p.inside = true;
        }}
        onPointerLeave={() => { pointer.current.inside = false; }}
      />
      <img src="/favicon.svg" alt="" />
      {!reduced && (
        <button className="icon-btn" type="button" aria-label={paused ? "Play animation" : "Pause animation"} onClick={() => setPaused(!paused)}>
          <Icon name={paused ? "play" : "pause"} />
        </button>
      )}
    </div>
  );
}
