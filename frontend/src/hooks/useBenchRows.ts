import { useMemo } from "react";
import { aaEstimate, errorOf, runningOf, scoreOf, type BenchSpec } from "../lib/bench";
import { numeral, romanValue, type RankedKing } from "../lib/kings";
import type { BenchRun } from "../types/feed";

// the models a benchmark compares: the original and a king. Genesis is left out: a competition's genesis can be
// another size than its kings, which makes it no fair comparison
export type Which = "teacher" | "king";

export interface BenchRow {
  name: string;
  kind: string;
  // "milestone" for a benchmark run at milestone kings only
  when?: string;
  // neither the original nor the picked king has a score or a run on it yet
  unrun: boolean;
  teacher: number | null;
  king: number | null;
  // the king's score minus the original's
  delta: number | null;
  error: number | null;
  // a model with no score yet whose run is still going, and how far it has got
  running: Partial<Record<Which, string>>;
}

// one row per benchmark for the picked king (a milestone benchmark only when that king ran it), and the kings that
// can be picked: every king with a score or a run going on the suite, with how many benchmarks it has finished and,
// for a full suite, its estimated AA index where the round has one. A benchmark gets a row once the original or a
// king of the round has run it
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
    return kings
      .filter((k) => k.submission_id)
      .map((king) => {
        // a king's progress counts the benchmarks its cards show: those the original has a score on and those the
        // king has a score or a run going on; one run at milestone kings only is counted when the king ran it
        const ran = (name: string) =>
          scoreOf(runs, king.name, name) != null || runningOf(runs, king.name, name) != null;
        const counted = spec.benchmarks.filter(
          (b) => ran(b.name) || (b.when !== "milestone" && scoreOf(runs, spec.teacherRun, b.name) != null),
        );
        const done = counted.filter((b) => scoreOf(runs, king.name, b.name) != null).length;
        return {
          king,
          done,
          total: counted.length,
          extra: counted.filter((b) => b.when === "milestone").length,
          listed: spec.benchmarks.some((b) => ran(b.name)),
          aa: aa ? (aaEstimate(runs, king.name, spec.teacherRun, aa)?.aa ?? null) : null,
        };
      })
      .filter((o) => o.listed)
      .sort((a, b) => romanValue(numeral(b.king.name)) - romanValue(numeral(a.king.name)));
  }, [kings, runs, spec]);
  const rows = useMemo<BenchRow[]>(() => {
    if (!spec) return [];
    const models = [spec.teacherRun, ...kings.filter((k) => k.submission_id).map((k) => k.name)];
    const ran = (model: string, name: string) =>
      scoreOf(runs, model, name) != null || runningOf(runs, model, name) != null;
    return spec.benchmarks.flatMap(({ name, kind, when }) => {
      if (!models.some((m) => ran(m, name))) return [];
      // a milestone benchmark the picked king did not run has no card for that king
      if (when === "milestone" && picked && !ran(picked, name)) return [];
      const teacher = scoreOf(runs, spec.teacherRun, name);
      const king = picked ? scoreOf(runs, picked, name) : null;
      const running: Partial<Record<Which, string>> = {};
      const pending = (which: Which, model: string | null, score: number | null) => {
        const progress = model && score == null ? runningOf(runs, model, name) : null;
        if (progress) running[which] = progress;
      };
      pending("teacher", spec.teacherRun, teacher);
      pending("king", picked, king);
      return {
        name,
        kind,
        when,
        unrun: teacher == null && king == null && !Object.keys(running).length,
        teacher,
        king,
        delta: king != null && teacher != null ? king - teacher : null,
        error: errorOf(
          noise,
          name,
          runs.find((r) => r.benchmark === name && r.model === (picked ?? spec.teacherRun)),
        ),
        running,
      };
    });
  }, [runs, kings, picked, noise, spec]);
  return { options, rows };
}
