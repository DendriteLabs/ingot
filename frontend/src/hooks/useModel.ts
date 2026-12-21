import { useMemo } from "react";
import { benchSpec, kingBench, roundRuns, scoreOf, teacherRunFor } from "../lib/bench";
import { chaptersOf, roundStart } from "../lib/datasets";
import { currentCrowns, currentSince, reigning, standingOf, withGains } from "../lib/kings";
import type { Quant } from "../types/feed";
import { useFeed } from "./useFeed";

// Keep the full lineage for archives. The release selector only offers current models.
export function useModel(round: Quant = "q2") {
  const { state, bench } = useFeed();
  const feed = state.data;
  const results = bench.data?.results;

  return useMemo(() => {
    const roundSpec = benchSpec(round);
    const kings = feed ? withGains(feed.kings, round, feed.datasets) : [];
    const chapters = chaptersOf(feed?.datasets, round, roundStart(kings));
    const standing = standingOf(kings, round, feed?.datasets);
    const runs = results && roundSpec ? roundRuns(results, roundSpec, currentSince(round)) : [];
    const spec = roundSpec && { ...roundSpec, teacherRun: teacherRunFor(roundSpec, runs, null, null) };
    const suite = spec
      ? spec.benchmarks
          .filter((b) => !b.when && !b.since && scoreOf(runs, spec.teacherRun, b.name) != null)
          .map((b) => b.name)
      : [];
    const king = reigning(kings);
    const benchKings = currentCrowns(kings, round).filter((k) => k.chapter === chapters.length - 1);
    const benchOf = (name: string) => kingBench(runs, suite, name, spec?.teacherRun ?? "");
    return { feed, kings, benchKings, chapters, standing, runs, king, benchOf, spec };
  }, [feed, results, round]);
}
