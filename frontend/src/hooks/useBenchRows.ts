import { useMemo } from "react";
import { aaEstimate, errorOf, runningOf, scoreOf, type BenchSpec } from "../lib/bench";
import { numeral, romanValue, type RankedKing } from "../lib/kings";
import type { BenchRun } from "../types/feed";

export type Which = "teacher" | "genesis" | "king";

export interface BenchRow {
  name: string;
  kind: string;
  // "milestone" for a benchmark run at milestone kings only
  when?: string;
  // neither the original, genesis nor the picked king has a score or a run on it yet
  unrun: boolean;
  teacher: number | null;
  genesis: number | null;
  king: number | null;
  delta: number | null;
  error: number | null;
  // a model with no score yet whose run is still going, and how far it has got
  running: Partial<Record<Which, string>>;
}

// one row per benchmark for the picked king, and the kings that can be picked: every king with a score or a run
// going on the suite. A benchmark only the original has a score on (run now and then, not for every king) gets no
// row until genesis or a king of the round has one; with how many benchmarks it has finished and, for a full suite, its estimated AA index where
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
    const { aa } = spec;
    // a king's progress counts the benchmarks genesis has a score on
    const benchmarks = spec.benchmarks.filter((b) => scoreOf(runs, spec.genesisRun, b.name) != null);
    return kings
      .filter((k) => k.submission_id)
      .map((king) => {
        const done = benchmarks.filter((b) => scoreOf(runs, king.name, b.name) != null).length;
        const going = spec.benchmarks.some((b) => runningOf(runs, king.name, b.name) != null);
        return {
          king,
          done,
          total: benchmarks.length,
          listed: done > 0 || going,
          aa: aa ? (aaEstimate(runs, king.name, spec.teacherRun, aa)?.aa ?? null) : null,
        };
      })
      .filter((o) => o.listed)
      .sort((a, b) => romanValue(numeral(b.king.name)) - romanValue(numeral(a.king.name)));
  }, [kings, runs, spec]);
  const rows = useMemo<BenchRow[]>(() => {
    if (!spec) return [];
    const models = [spec.genesisRun, ...kings.filter((k) => k.submission_id).map((k) => k.name)];
    const ran = (model: string, name: string) =>
      scoreOf(runs, model, name) != null || runningOf(runs, model, name) != null;
    return spec.benchmarks.flatMap(({ name, kind, when }) => {
      if (!models.some((m) => ran(m, name))) return [];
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
        when,
        unrun: teacher == null && genesis == null && king == null && !Object.keys(running).length,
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
  }, [runs, kings, picked, noise, spec]);
  return { options, rows };
}
