import { useEffect } from "react";

const HOLD_MS = 3000;
const INPUT = ["wheel", "touchstart", "keydown", "mousedown"] as const;

// an address with #section lands on that section once the page has drawn what it shows (the browser's own jump comes
// before the app has drawn anything), and stays on it while figures above it still load, until the reader moves
export function useHashScroll(ready: boolean) {
  useEffect(() => {
    const id = decodeURIComponent(window.location.hash.slice(1));
    const el = id ? document.getElementById(id) : null;
    if (!ready || !el) return;
    const pin = () => el.scrollIntoView({ block: "start" });
    const ro = new ResizeObserver(pin);
    const stop = () => {
      ro.disconnect();
      window.clearTimeout(timer);
      INPUT.forEach((t) => window.removeEventListener(t, stop));
    };
    const timer = window.setTimeout(stop, HOLD_MS);
    INPUT.forEach((t) => window.addEventListener(t, stop, { passive: true }));
    ro.observe(document.body);
    pin();
    return stop;
  }, [ready]);
}
