import { useEffect, useState } from "react";

export interface Polled<T> {
  data: T | null;
  // set once the quick retries after a failure have failed too; cleared by the next good answer
  error: string | null;
  // when the data shown was fetched, in ms
  at: number | null;
}

// a failed request is asked again after these waits, then at the last one for as long as it keeps failing
const RETRY_MS = [1000, 3000, 8000, 30_000];
// the failures in a row after which the page says so: the first request and the quick retries
const SAY_AFTER = 3;

const KEY = "ingot-data:";
function kept<T>(name: string): { at: number; data: T } | null {
  try {
    const raw = window.localStorage.getItem(KEY + name);
    const doc = raw ? (JSON.parse(raw) as { at?: number; data?: T }) : null;
    return doc && typeof doc.at === "number" && doc.data != null ? { at: doc.at, data: doc.data } : null;
  } catch {
    return null;
  }
}
function keep<T>(name: string, at: number, data: T) {
  try {
    window.localStorage.setItem(KEY + name, JSON.stringify({ at, data }));
  } catch {
    // no room or no storage: the next visit starts from the network
  }
}

// fetches now and every `every` ms while the tab is visible (once, with every = null). The last good answer is
// what the page shows: it is kept in the browser under `name`, shown at once on the next visit and then refreshed,
// and a failed request never takes it away. A failure is retried on its own, sooner than the next poll
export function usePoll<T>(load: (signal: AbortSignal) => Promise<T>, every: number | null, name?: string): Polled<T> {
  const [state, setState] = useState<Polled<T>>(() => {
    const k = name ? kept<T>(name) : null;
    return { data: k?.data ?? null, error: null, at: k?.at ?? null };
  });

  useEffect(() => {
    let timer: number | undefined;
    let ctrl: AbortController | null = null;
    let failures = 0;
    let done = false;
    const plan = (ms: number | null) => {
      window.clearTimeout(timer);
      if (ms != null && !document.hidden) timer = window.setTimeout(run, ms);
    };
    const run = async () => {
      ctrl?.abort();
      ctrl = new AbortController();
      try {
        const data = await load(ctrl.signal);
        const at = Date.now();
        failures = 0;
        done = true;
        setState({ data, error: null, at });
        if (name) keep(name, at, data);
        plan(every);
      } catch (err) {
        if ((err as Error).name === "AbortError") return;
        failures += 1;
        if (failures > SAY_AFTER) setState((s) => ({ ...s, error: (err as Error).message }));
        plan(RETRY_MS[Math.min(failures, RETRY_MS.length) - 1]);
      }
    };
    // a tab shown again asks at once, unless a one-time fetch already has its answer
    const start = () => {
      window.clearTimeout(timer);
      if (document.hidden || (every == null && done)) return;
      void run();
    };
    start();
    document.addEventListener("visibilitychange", start);
    return () => {
      window.clearTimeout(timer);
      ctrl?.abort();
      document.removeEventListener("visibilitychange", start);
    };
  }, [load, every, name]);

  return state;
}
