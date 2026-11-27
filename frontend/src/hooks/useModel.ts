import { useMemo } from "react";
import { aaEstimate, benchSpec, bestOnBenchmarks, kingBench, roundRuns } from "../lib/bench";
import { crowned, reigning, withGains } from "../lib/kings";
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
    const suite = spec ? spec.benchmarks.map((b) => b.name) : [];
    const kings = feed ? withGains(feed.kings, round) : [];
    const runs = results && spec ? roundRuns(results, spec.protocol) : [];
    const king = reigning(kings);
    const names = crowned(kings).map((k) => k.name);
    const bestName = spec ? bestOnBenchmarks(runs, suite, names, spec.genesisRun) : null;
    const recommended = kings.find((k) => k.name === bestName) ?? king;
    const benchOf = (name: string) => kingBench(runs, suite, name, spec?.genesisRun ?? "");
    const aaOf = (name: string) => (spec?.aa ? aaEstimate(runs, name, spec.teacherRun, spec.aa) : null);
    return { feed, kings, runs, king, recommended, benchOf, aaOf, spec };
  }, [feed, results, round]);
}
