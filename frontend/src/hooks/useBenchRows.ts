import { useMemo } from "react";
import { errorOf, runningOf, runOf, scoreOf, suiteFor, type BenchSpec } from "../lib/bench";
import { useFeed } from "./useFeed";
import type { BenchRun } from "../types/feed";

// the models a benchmark compares: the original and a king. Genesis is left out: a competition's genesis can be
// another size than its kings, which makes it no fair comparison
export type Which = "teacher" | "king";

export interface BenchRow {
  name: string;
  kind: string;
  teacher: number | null;
  king: number | null;
  // the larger error of the two scores, in points: a difference inside it is no difference
  spread: number | null;
  // a model with no score yet whose run is still going, and how far it has got
  running: Partial<Record<Which, string>>;
}

// Pending tests stay in the comparison. Optional tests appear only for a release that ran them.
export function useBenchRows(
  runs: BenchRun[],
  picked: string | null,
  spec: BenchSpec | null,
  // when the picked release was crowned: it decides which tests it gets
  crownedAt: string | null = null,
) {
  const noise = useFeed().noise.data;
  return useMemo<BenchRow[]>(() => {
    if (!spec || !picked) return [];
    return suiteFor(runs, picked, spec, crownedAt).map(({ name, kind }) => {
      const teacher = scoreOf(runs, spec.teacherRun, name);
      const king = scoreOf(runs, picked, name);
      const running: Partial<Record<Which, string>> = {};
      const pending = (which: Which, model: string | null, score: number | null) => {
        const progress = model && score == null ? runningOf(runs, model, name) : null;
        if (progress) running[which] = progress;
      };
      pending("teacher", spec.teacherRun, teacher);
      pending("king", picked, king);
      const errors = [spec.teacherRun, picked].flatMap((m) => errorOf(noise ?? {}, name, runOf(runs, m, name)) ?? []);
      return { name, kind, teacher, king, running, spread: errors.length ? Math.max(...errors) : null };
    });
  }, [runs, picked, spec, crownedAt, noise]);
}
