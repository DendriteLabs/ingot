import { useCallback } from "react";
import { clockOf, parseSchedule, rotationOf, type TeacherClock, type TeacherHead } from "../lib/teacher";
import type { Quant } from "../types/feed";
import { useNow } from "./useNow";
import { usePoll } from "./usePoll";

// a rotating original's clock for a competition: its schedule read from the mirror every ten minutes (the last good
// copy kept in the browser), the time moving every 30 s. Null for a competition whose original is fixed, and until
// the schedule has been read once
function useSchedule(round: Quant): TeacherHead[] | null {
  const rotation = rotationOf(round);
  const url = rotation?.url ?? null;
  const load = useCallback(
    async (signal: AbortSignal) => {
      if (!url) return null;
      const res = await fetch(url, { signal, cache: "no-cache" });
      if (!res.ok) throw new Error(`schedule ${res.status}`);
      return parseSchedule(await res.json());
    },
    [url],
  );
  const polled = usePoll(load, url ? 600_000 : null, url ? `schedule-${round}` : undefined);
  return url ? polled.data : null;
}

// the versions so far and the one announced, oldest first
export const useTeacherHeads = (round: Quant) => useSchedule(round);

export function useTeacherClock(round: Quant): TeacherClock | null {
  const heads = useSchedule(round);
  const rotation = rotationOf(round);
  const now = useNow(30_000);
  if (!rotation || !heads) return null;
  return clockOf(heads, rotation, now);
}
