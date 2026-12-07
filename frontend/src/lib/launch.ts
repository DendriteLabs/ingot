// The announced setup, for a validator that is older than the site. The content (model.json) marks the competitions
// open and gives each its announced margin, share of the emission and paid slots. While the feed does not list every
// one of them as open, the content is merged in: a competition the feed lacks is added on its genesis, and the
// margin, share and slots of every open competition are the content's. Once the feed lists them all, the feed is
// used as it comes and nothing here applies.

import model from "../content/model.json";
import type { FeedCompetition, FeedState, King } from "../types/feed";

interface Announced {
  margin: number;
  share: number;
  slots: number;
  label?: string;
  genesisRepo?: string;
}
type RoundSpec = { open: boolean; family: string; quant: string; teacher?: string; opens?: string; announced?: Announced };
const OPEN = Object.values(model.rounds as Record<string, RoundSpec>).filter((r) => r.open && r.announced);

const same = (c: { family: string; quant: string | null }, r: RoundSpec) => c.quant === r.quant && c.family.startsWith(r.family);

export function withAnnounced(feed: FeedState, now: string): FeedState {
  const listed = feed.competitions ?? [];
  if (OPEN.every((r) => listed.some((c) => c.open && same(c, r)))) return feed;
  const kings = [...feed.kings];
  const competitions = listed.map((c) => {
    const a = OPEN.find((r) => same(c, r))?.announced;
    return a ? { ...c, open: true, margin: a.margin, share: a.share, slots: a.slots } : c;
  });
  for (const r of OPEN) {
    if (listed.some((c) => same(c, r))) continue;
    const a = r.announced!;
    // its genesis row as the validator sends one before any eval: no submission, no score
    const own = kings.filter((k) => same(k, r));
    const genesis: King = own[0] ?? {
      id: -100 - kings.filter((k) => k.id <= -100).length,
      submission_id: null,
      hotkey: null,
      uid: null,
      hf_repo: a.genesisRepo ?? "",
      crowned_at: r.opens ?? now,
      family: r.family,
      quant: r.quant,
      ordinal: null,
      score: null,
      duel_challenger: null,
      duel_king: null,
      eval_id: null,
      name: "GENESIS",
    };
    if (!own.length) kings.push(genesis);
    const competition: FeedCompetition = {
      id: `${r.family}.${r.quant}`,
      family: r.family,
      quant: r.quant,
      label: a.label ?? r.family,
      open: true,
      teacher: r.teacher ?? null,
      genesis: a.genesisRepo ?? "",
      margin: a.margin,
      share: a.share,
      slots: a.slots,
      king: own.at(-1) ?? genesis,
    };
    competitions.push(competition);
  }
  const open = competitions.filter((c) => c.open);
  const slots = open.reduce((n, c) => n + (c.slots ?? 1), 0);
  // a king paid under the older rules is paid by the feed's own figures; the strip's places follow the announced ones
  return { ...feed, kings, competitions, reign: { ...feed.reign, slots, share: open[0] ? (open[0].share ?? 0) / (open[0].slots ?? 1) : feed.reign.share } };
}
