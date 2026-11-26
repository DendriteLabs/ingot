import { useEffect, useState } from "react";

export interface Polled<T> {
  data: T | null;
  error: string | null;
  at: number | null;
}

// fetches now and every `every` ms while the tab is visible; keeps the last good data on an error
export function usePoll<T>(load: (signal: AbortSignal) => Promise<T>, every: number): Polled<T> {
  const [state, setState] = useState<Polled<T>>({ data: null, error: null, at: null });

  useEffect(() => {
    let timer: number | undefined;
    let ctrl: AbortController | null = null;
    const run = async () => {
      ctrl?.abort();
      ctrl = new AbortController();
      try {
        const data = await load(ctrl.signal);
        setState({ data, error: null, at: Date.now() });
      } catch (err) {
        if ((err as Error).name !== "AbortError") setState((s) => ({ ...s, error: (err as Error).message }));
      }
    };
    const start = () => {
      window.clearInterval(timer);
      if (document.hidden) return;
      void run();
      timer = window.setInterval(run, every);
    };
    start();
    document.addEventListener("visibilitychange", start);
    return () => {
      window.clearInterval(timer);
      ctrl?.abort();
      document.removeEventListener("visibilitychange", start);
    };
  }, [load, every]);

  return state;
}
