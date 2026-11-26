import { useEffect, useRef, useState } from "react";
import { useReducedMotion } from "./useReducedMotion";

// 0 to 1 over ms, eased, once the element first comes into view; straight to 1 when the reader asked for less motion
export function useCountUp<T extends Element>(ready: boolean, ms = 1600) {
  const ref = useRef<T>(null);
  const reduced = useReducedMotion();
  const [p, setP] = useState(0);
  useEffect(() => {
    if (!ready) return;
    if (reduced) return setP(1);
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const io = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting) return;
        io.disconnect();
        const t0 = performance.now();
        const tick = (t: number) => {
          const k = Math.min(1, (t - t0) / ms);
          setP(1 - (1 - k) ** 3);
          if (k < 1) raf = requestAnimationFrame(tick);
        };
        raf = requestAnimationFrame(tick);
      },
      { threshold: 0.5 },
    );
    io.observe(el);
    return () => {
      io.disconnect();
      cancelAnimationFrame(raf);
    };
  }, [ready, reduced, ms]);
  return { ref, p };
}
