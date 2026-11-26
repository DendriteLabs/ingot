import { useEffect, useState } from "react";
import { getJson } from "../lib/api";
import type { EvalDoc } from "../lib/evalDoc";

// a finished eval's document does not change: fetched once per id and kept for the page's life
const cache = new Map<number, Promise<EvalDoc>>();

export function useEvalDoc(id: number | null) {
  const [state, setState] = useState<{ id: number | null; doc: EvalDoc | null; error: string | null }>({
    id: null,
    doc: null,
    error: null,
  });
  useEffect(() => {
    if (id == null) return;
    let live = true;
    if (!cache.has(id)) cache.set(id, getJson<EvalDoc>(`/api/evals/${id}.json`));
    cache
      .get(id)!
      .then((doc) => live && setState({ id, doc, error: null }))
      .catch((err: Error) => {
        cache.delete(id);
        if (live) setState({ id, doc: null, error: err.message });
      });
    return () => {
      live = false;
    };
  }, [id]);
  return state.id === id ? state : { id, doc: null, error: null };
}
