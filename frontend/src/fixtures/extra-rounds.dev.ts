// DEV-ONLY LAYOUT FIXTURE, not data. With the dev server and ?fixture=rounds3 (or rounds4) in the address the page
// gets one (or two) made-up open competitions beside the real ones, to see how the start page lays out with three
// or more. Every name and number in it is invented and says so. A production build never turns it on: the switch
// below is false there, and the bundler drops what hangs on it.
//
// It must be the first import of main.tsx: the round tables in lib/ are built from model.json as they load.

import model from "../content/model.json";
import type { FeedCompetition, FeedState, King } from "../types/feed";

const asked = import.meta.env.DEV ? new URLSearchParams(window.location.search).get("fixture") : null;
const count = asked === "rounds4" ? 2 : asked === "rounds3" ? 1 : 0;

const EXTRA = !import.meta.env.DEV
  ? []
  : [
  { key: "q2_fixture_a", family: "fixture_a", label: "4B 1.75-bit", short: "4B", slug: "fixture-a", teacher: "Fixture/Example-4B", gb: 1.1, originalGb: 8 },
  { key: "q2_fixture_b", family: "fixture_b", label: "70B 1.75-bit", short: "70B", slug: "fixture-b", teacher: "Fixture/Example-70B", gb: 15, originalGb: 140 },
    ].slice(0, count);

if (import.meta.env.DEV) {
  for (const x of EXTRA)
    (model.rounds as Record<string, unknown>)[x.key] = {
      label: x.label,
      short: x.short,
      slug: x.slug,
      open: true,
      start: false,
      genesis: `Fixture ${x.short}`,
      baseline: `Fixture ${x.short}`,
      versus: `Fixture ${x.short}`,
      versusRepo: "fixture/none",
      family: x.family,
      quant: "q2",
      teacher: x.teacher,
      bits: "1.75-bit",
      gb: x.gb,
      originalGb: x.originalGb,
    };
}

// the feed with the made-up competitions in it: each a genesis and two kings a day apart
export function withExtraRounds(feed: FeedState): FeedState {
  if (!import.meta.env.DEV) return feed;
  if (!EXTRA.length) return feed;
  const now = Date.now();
  const kings: King[] = [];
  const competitions: FeedCompetition[] = [];
  EXTRA.forEach((x, i) => {
    const at = (days: number) => new Date(now - days * 86_400_000).toISOString();
    const king = (n: number, name: string, days: number, duel: [number, number] | null): King => ({
      id: -1000 - 10 * i - n,
      submission_id: duel ? `fixture-${i}-${n}` : null,
      hotkey: duel ? "5FixtureFixtureFixtureFixtureFixtureFixtureFixtu" : null,
      uid: duel ? 0 : null,
      hf_repo: "fixture/none",
      crowned_at: at(days),
      family: x.family,
      quant: "q2",
      ordinal: n,
      score: duel ? duel[0] : 0.1,
      duel_challenger: duel ? duel[0] : null,
      duel_king: duel ? duel[1] : null,
      eval_id: null,
      name,
    });
    const own = [king(0, "GENESIS", 3, null), king(1, `Ingot-I-${x.short}-Q2`, 2, [0.09, 0.1]), king(2, `Ingot-II-${x.short}-Q2`, 1, [0.085, 0.09])];
    kings.push(...own);
    competitions.push({
      id: `${x.family}.q2`,
      family: x.family,
      quant: "q2",
      label: `${x.short}-Q2`,
      open: true,
      teacher: x.teacher,
      genesis: "fixture/none",
      margin: 0.03,
      share: 0,
      slots: 1,
      king: own[2],
    });
  });
  return { ...feed, kings: [...feed.kings, ...kings], competitions: [...(feed.competitions ?? []), ...competitions] };
}
