import { useCallback, useEffect, useState } from "react";

const EVENT = "ingot:query";
const read = (name: string) => new URLSearchParams(window.location.search).get(name) ?? "";

// sets a value in the address (?miner=41) without a reload and tells every useQueryParam on the page
export function setQueryParam(name: string, next: string) {
  const url = new URL(window.location.href);
  if (next) url.searchParams.set(name, next);
  else url.searchParams.delete(name);
  window.history.replaceState(null, "", url);
  window.dispatchEvent(new Event(EVENT));
}

// a value kept in the address (?miner=41), so a view can be linked; replaceState, no history noise
export function useQueryParam(name: string) {
  const [value, setValue] = useState(() => read(name));
  useEffect(() => {
    const sync = () => setValue(read(name));
    window.addEventListener(EVENT, sync);
    window.addEventListener("popstate", sync);
    return () => {
      window.removeEventListener(EVENT, sync);
      window.removeEventListener("popstate", sync);
    };
  }, [name]);
  const set = useCallback((next: string) => setQueryParam(name, next), [name]);
  return [value, set] as const;
}
