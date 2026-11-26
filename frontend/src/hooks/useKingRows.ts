import { useMemo } from "react";
import { isRunning, type KingBench } from "../lib/bench";
import { crowned, numeral, romanValue, type RankedKing } from "../lib/kings";
import type { Quant } from "../types/feed";
import { useFeed } from "./useFeed";
import { useModel } from "./useModel";

export interface KingRow extends RankedKing {
  n: number;
  bench: KingBench | null;
  benchRunning: boolean;
  downloads: number | null;
}

// the round's crowned kings with everything the table sorts on
export function useKingRows(round: Quant) {
  const { downloads } = useFeed();
  const m = useModel(round);
  const dl = downloads.data;
  const rows = useMemo<KingRow[]>(
    () =>
      crowned(m.kings).map((k) => {
        const bench = m.runs.length ? m.benchOf(k.name) : null;
        return {
          ...k,
          n: romanValue(numeral(k.name)),
          bench: bench && bench.done ? bench : null,
          benchRunning: isRunning(m.runs, k.name),
          downloads: dl?.[k.hf_repo] ?? null,
        };
      }),
    [m, dl],
  );
  return { ...m, rows };
}
