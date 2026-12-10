import { useMemo } from "react";
import { aaEstimate, benchSpec, bestOnBenchmarks, kingBench, roundRuns, scoreOf } from "../lib/bench";
import { chaptersOf, roundStart } from "../lib/datasets";
import { crowned, reigning, standingOf, withGains } from "../lib/kings";
import type { Quant } from "../types/feed";
import { useFeed } from "./useFeed";

// a round's kings and benchmarks, and the two models people ask about: the reigning king (closest
// by KL, live) and the recommended one (the best AA estimate, else the best on the external benchmarks, else the
// furthest through them)
export function useModel(round: Quant = "q2") {
  const { state, bench } = useFeed();
  const feed = state.data;
  const results = bench.data?.results;

  return useMemo(() => {
    const spec = benchSpec(round);
    const kings = feed ? withGains(feed.kings, round, feed.datasets) : [];
    const chapters = chaptersOf(feed?.datasets, round, roundStart(kings));
    const standing = standingOf(kings, round, feed?.datasets);
    const runs = results && spec ? roundRuns(results, spec) : [];
    // kings are ranked on the benchmarks genesis has a score on: a suite still being baselined counts what is measured.
    // A benchmark run at milestone kings only is not part of the count
    const suite = spec
      ? spec.benchmarks
          .filter((b) => b.when !== "milestone" && scoreOf(runs, spec.genesisRun, b.name) != null)
          .map((b) => b.name)
      : [];
    const king = reigning(kings);
    // the benchmarks show genesis and the kings crowned since the eval dataset was last replaced: an earlier king was
    // tuned to the earlier samples and is not offered
    const since = chapters.at(-1)?.from ?? -Infinity;
    const benchKings = crowned(kings).filter((k) => Date.parse(k.crowned_at ?? "") >= since);
    const names = benchKings.map((k) => k.name);
    const benchOf = (name: string) => kingBench(runs, suite, name, spec?.genesisRun ?? "");
    const aaOf = (name: string) => (spec?.aa ? aaEstimate(runs, name, spec.teacherRun, spec.aa) : null);
    const bestAa = names
      .map((name) => ({ name, aa: aaOf(name)?.aa ?? null }))
      .filter((r): r is { name: string; aa: number } => r.aa != null)
      .sort((a, b) => b.aa - a.aa)[0]?.name;
    const bestName = bestAa ?? (spec ? bestOnBenchmarks(runs, suite, names, spec.genesisRun) : null);
    // with no estimate yet, the king furthest through its benchmarks (the newest of equals), so the figure shows scores
    const furthest = [...names].reverse().sort((a, b) => benchOf(b).done - benchOf(a).done)[0];
    const recommended =
      kings.find((k) => k.name === bestName) ??
      kings.find((k) => k.name === furthest && benchOf(furthest).done > 0) ??
      benchKings.find((k) => k.name === king?.name) ??
      null;
    return { feed, kings, benchKings, chapters, standing, runs, king, recommended, benchOf, aaOf, spec };
  }, [feed, results, round]);
}
