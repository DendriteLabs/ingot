import { useMemo } from "react";
import model from "../content/model.json";
import { aaEstimate, errorOf, scoreOf } from "../lib/bench";
import { numeral, romanValue, type RankedKing } from "../lib/kings";
import type { BenchRun } from "../types/feed";
import { BENCHMARKS } from "./useModel";

export interface BenchRow {
  name: string;
  kind: string;
  teacher: number | null;
  genesis: number | null;
  king: number | null;
  delta: number | null;
  error: number | null;
}

// one row per benchmark for the picked king, and the kings that can be picked: those with a full suite, each with its
// estimated AA index
export function useBenchRows(runs: BenchRun[], kings: RankedKing[], picked: string | null, noise: Record<string, number>) {
  const options = useMemo(
    () =>
      kings
        .filter((k) => k.submission_id && BENCHMARKS.every((b) => scoreOf(runs, k.name, b) != null))
        .sort((a, b) => romanValue(numeral(b.name)) - romanValue(numeral(a.name)))
        .map((king) => ({ king, aa: aaEstimate(runs, king.name, model.bench.teacherRun, model.aa)?.aa ?? null })),
    [kings, runs],
  );
  const rows = useMemo<BenchRow[]>(
    () =>
      model.bench.benchmarks.map(({ name, kind }) => {
        const genesis = scoreOf(runs, model.bench.genesisRun, name);
        const king = picked ? scoreOf(runs, picked, name) : null;
        return {
          name,
          kind,
          teacher: scoreOf(runs, model.bench.teacherRun, name),
          genesis,
          king,
          delta: king != null && genesis != null ? king - genesis : null,
          error: errorOf(
            noise,
            name,
            runs.find((r) => r.benchmark === name && r.model === model.bench.genesisRun),
          ),
        };
      }),
    [runs, picked, noise],
  );
  return { options, rows };
}
