import { useMemo } from "react";
import { aaEstimate, benchSpec, bestOnBenchmarks, kingBench, roundRuns, scoreOf } from "../lib/bench";
import { chaptersOf, roundStart } from "../lib/datasets";
import { crowned, reigning, standingOf, withGains } from "../lib/kings";
import type { Quant } from "../types/feed";
import { useFeed } from "./useFeed";

// a round's kings and benchmarks, and the two models people ask about: the reigning king (closest
// by KL, live) and the recommended one (best on the external benchmarks)
export function useModel(round: Quant = "q2") {
  const { state, bench } = useFeed();
  const feed = state.data;
  const results = bench.data?.results;

  return useMemo(() => {
    const spec = benchSpec(round);
    const kings = feed ? withGains(feed.kings, round, feed.datasets) : [];
    const chapters = chaptersOf(feed?.datasets, round, roundStart(kings));
    const standing = standingOf(kings, round, feed?.datasets);
    const runs = results && spec ? roundRuns(results, spec.protocol) : [];
    // kings are ranked on the benchmarks genesis has a score on: a suite still being baselined counts what is measured
    const suite = spec ? spec.benchmarks.map((b) => b.name).filter((b) => scoreOf(runs, spec.genesisRun, b) != null) : [];
    const king = reigning(kings);
    // the benchmarks show genesis and the kings crowned since the eval dataset was last replaced: an earlier king was
    // tuned to the earlier samples and is not offered
    const since = chapters.at(-1)?.from ?? -Infinity;
    const benchKings = crowned(kings).filter((k) => Date.parse(k.crowned_at ?? "") >= since);
    const names = benchKings.map((k) => k.name);
    const bestName = spec ? bestOnBenchmarks(runs, suite, names, spec.genesisRun) : null;
    const recommended = kings.find((k) => k.name === bestName) ?? benchKings.find((k) => k.name === king?.name) ?? null;
    const benchOf = (name: string) => kingBench(runs, suite, name, spec?.genesisRun ?? "");
    const aaOf = (name: string) => (spec?.aa ? aaEstimate(runs, name, spec.teacherRun, spec.aa) : null);
    return { feed, kings, benchKings, chapters, standing, runs, king, recommended, benchOf, aaOf, spec };
  }, [feed, results, round]);
}
