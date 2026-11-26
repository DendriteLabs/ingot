import { useEffect, useState } from "react";
import { loadKlDemo } from "../lib/feed";
import type { KlDemo } from "../lib/tokens";

// the token by token passages, fetched once when the figure mounts; null until they arrive or if they cannot
export function useKlDemo() {
  const [demo, setDemo] = useState<KlDemo | null>(null);
  useEffect(() => {
    const ctrl = new AbortController();
    loadKlDemo(ctrl.signal).then(setDemo, (err: Error) => {
      if (err.name !== "AbortError") console.warn("token demo:", err.message);
    });
    return () => ctrl.abort();
  }, []);
  return demo;
}
