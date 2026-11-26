import { useMemo } from "react";
import model from "../content/model.json";
import { aaEstimate, bestOnBenchmarks, kingBench, roundRuns } from "../lib/bench";
import { crowned, reigning, withGains } from "../lib/kings";
import type { Quant } from "../types/feed";
import { useFeed } from "./useFeed";

export const BENCHMARKS = model.bench.benchmarks.map((b) => b.name);

// a round's kings and benchmarks, and the two models people ask about: the reigning king (closest
// by KL, live) and the recommended one (best on the external benchmarks)
export function useModel(round: Quant = "q2") {
  const { state, bench } = useFeed();
  const feed = state.data;
  const results = bench.data?.results;

  return useMemo(() => {
    const kings = feed ? withGains(feed.kings, round) : [];
    const runs = results && round === "q2" ? roundRuns(results, model.bench.protocol) : [];
    const king = reigning(kings);
    const names = crowned(kings).map((k) => k.name);
    const bestName = bestOnBenchmarks(runs, BENCHMARKS, names, model.bench.genesisRun);
    const recommended = kings.find((k) => k.name === bestName) ?? king;
    const benchOf = (name: string) => kingBench(runs, BENCHMARKS, name, model.bench.genesisRun);
    const aaOf = (name: string) => aaEstimate(runs, name, model.bench.teacherRun, model.aa);
    return { feed, kings, runs, king, recommended, benchOf, aaOf };
  }, [feed, results, round]);
}
