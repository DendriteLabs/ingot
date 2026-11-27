import { useMemo } from "react";
import { aaEstimate, errorOf, runningOf, scoreOf, type BenchSpec } from "../lib/bench";
import { numeral, romanValue, type RankedKing } from "../lib/kings";
import type { BenchRun } from "../types/feed";

export type Which = "teacher" | "genesis" | "king";

export interface BenchRow {
  name: string;
  kind: string;
  teacher: number | null;
  genesis: number | null;
  king: number | null;
  delta: number | null;
  error: number | null;
  // a model with no score yet whose run is still going, and how far it has got
  running: Partial<Record<Which, string>>;
}

// one row per benchmark for the picked king, and the kings that can be picked: every king with a score or a run
// going on the suite, with how many benchmarks it has finished and, for a full suite, its estimated AA index where
// the round has one
export function useBenchRows(
  runs: BenchRun[],
  kings: RankedKing[],
  picked: string | null,
  noise: Record<string, number>,
  spec: BenchSpec | null,
) {
  const options = useMemo(() => {
    if (!spec) return [];
    const { aa, benchmarks } = spec;
    return kings
      .filter((k) => k.submission_id)
      .map((king) => {
        const done = benchmarks.filter((b) => scoreOf(runs, king.name, b.name) != null).length;
        const going = benchmarks.some((b) => runningOf(runs, king.name, b.name) != null);
        const full = done === benchmarks.length;
        return {
          king,
          done,
          total: benchmarks.length,
          listed: done > 0 || going,
          aa: aa && full ? (aaEstimate(runs, king.name, spec.teacherRun, aa)?.aa ?? null) : null,
        };
      })
      .filter((o) => o.listed)
      .sort((a, b) => romanValue(numeral(b.king.name)) - romanValue(numeral(a.king.name)));
  }, [kings, runs, spec]);
  const rows = useMemo<BenchRow[]>(() => {
    if (!spec) return [];
    return spec.benchmarks.map(({ name, kind }) => {
      const teacher = scoreOf(runs, spec.teacherRun, name);
      const genesis = scoreOf(runs, spec.genesisRun, name);
      const king = picked ? scoreOf(runs, picked, name) : null;
      const running: Partial<Record<Which, string>> = {};
      const pending = (which: Which, model: string | null, score: number | null) => {
        const progress = model && score == null ? runningOf(runs, model, name) : null;
        if (progress) running[which] = progress;
      };
      pending("teacher", spec.teacherRun, teacher);
      pending("genesis", spec.genesisRun, genesis);
      pending("king", picked, king);
      return {
        name,
        kind,
        teacher,
        genesis,
        king,
        delta: king != null && genesis != null ? king - genesis : null,
        error: errorOf(
          noise,
          name,
          runs.find((r) => r.benchmark === name && r.model === spec.genesisRun),
        ),
        running,
      };
    });
  }, [runs, picked, noise, spec]);
  return { options, rows };
}
