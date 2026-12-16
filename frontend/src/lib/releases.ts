import { scoreOf, suiteFor, type BenchSpec } from "./bench";
import { resultOf, type HeldoutFeed } from "./heldout";
import type { KlLadder } from "./ladder";
import type { RankedKing } from "./kings";
import type { BenchRun } from "../types/feed";

export function releasesFor(
  kings: RankedKing[],
  runs: BenchRun[],
  spec: BenchSpec | null,
  held: HeldoutFeed | null,
  ladder?: KlLadder,
) {
  return kings.map((king) => {
    const tests = spec ? suiteFor(runs, king.name, spec, king.crowned_at) : [];
    const done = tests.filter((b) => scoreOf(runs, king.name, b.name) != null).length;
    const heldKL = held?.models[king.hf_repo]
      ? resultOf(held, king)?.kl ?? null
      : ladder?.kings[king.name] ?? null;
    const duelKL = king.duel_challenger ?? king.score;
    return { king, done, total: tests.length, heldKL, duelKL };
  }).reverse();
}

export type Release = ReturnType<typeof releasesFor>[number];

export function defaultRelease(releases: Release[]) {
  const complete = releases.filter((r) => r.total && r.done === r.total);
  return complete.find((r) => r.heldKL != null)
    ?? complete.find((r) => r.duelKL != null)
    ?? complete[0]
    ?? releases.find((r) => r.done)
    ?? releases[0];
}

// Duels draw different samples. Chain only the within-duel ratios, starting at the first eligible release.
export function releaseProgress(releases: Release[]) {
  const oldest = [...releases].reverse();
  let ratio: number | null = 1;
  return oldest.map(({ king, duelKL }, i) => {
    if (duelKL == null) ratio = null;
    if (i > 0) {
      if (king.step == null || king.beat !== oldest[i - 1].king.name) ratio = null;
      else if (ratio != null) ratio *= 1 - king.step / 100;
    }
    return { king, value: ratio == null ? null : 100 * (1 - ratio) };
  });
}
