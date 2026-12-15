// The rounds so far, from the kings: when each opened, its last coronation and how many kings it crowned.

import model from "../content/model.json";
import type { FeedState, King, Loser, Quant } from "../types/feed";
import { chaptersOf, roundStart } from "./datasets";
import { relIn, roundOf, standingOf, withGains, type RankedKing, type Standing } from "./kings";
import type { Dataset } from "../types/feed";

type RoundSpec = {
  label: string;
  short?: string;
  slug?: string;
  open: boolean;
  start?: boolean;
  teacher?: string;
  model?: string;
  tiny?: string;
  format?: string;
};
const ROUNDS = model.rounds as Record<Quant, RoundSpec>;
const KEYS = Object.keys(ROUNDS) as Quant[];

// a round run beside another (the 9B one) is on the dashboard only: the start page follows one round at a time
const onStart = (q: Quant) => ROUNDS[q]?.start !== false;

// the rounds miners compete in now, in model.json's order: the feed's competitions when it sends them
export function openRounds(feed: FeedState | null): Quant[] {
  const fromFeed = feed?.competitions?.filter((c) => c.open).map((c) => roundOf(c));
  const open = fromFeed?.length ? new Set(fromFeed) : new Set(KEYS.filter((q) => ROUNDS[q].open));
  return KEYS.filter((q) => open.has(q));
}

// the dashboard's address names a round by its slug (?round=9b)
export const roundSlug = (q: Quant) => ROUNDS[q]?.slug ?? q;
export const roundOfSlug = (slug: string): Quant | null => KEYS.find((q) => roundSlug(q) === slug) ?? null;
export const roundShort = (q: Quant) => ROUNDS[q]?.short ?? roundLabel(q);
// the fewest words that tell the competitions apart, where a phone has room for little more (27B, Affine)
export const roundTiny = (q: Quant) => ROUNDS[q]?.tiny ?? roundShort(q);

// the model a round shrinks, by the name people know it under (Qwen3.8-27B; its own `model` where the repo's name
// is not that), and the round as a section names it (Qwen3.8-27B · 10 GB cap); both from the content, so they read
// the same before the feed arrives
export const roundModel = (q: Quant) => ROUNDS[q]?.model ?? ROUNDS[q]?.teacher?.split("/").pop() ?? roundShort(q);
export const roundTitle = (q: Quant) => (ROUNDS[q]?.format ? `${roundModel(q)} · ${ROUNDS[q].format}` : roundModel(q));
// what a round holds its files to: a size cap (10 GB cap) or, for the older rounds, a weight format (Ternary, FP8)
export const roundFormat = (q: Quant) => ROUNDS[q]?.format ?? "";
// whether the open competitions differ in format: only then do the list and the tabs name it beside each model
export const formatsDiffer = (rounds: Quant[]) => new Set(rounds.map(roundFormat)).size > 1;

// the competition last picked, kept across pages and visits; an address that names one (?round=9b) comes first
const PICKED = "ingot-round";
const heard = new Set<() => void>();
let picked: string | null = null;
try {
  picked = window.localStorage.getItem(PICKED);
} catch {
  picked = null;
}
export const pickedRound = () => picked;
export function rememberRound(q: Quant) {
  if (picked === q) return;
  picked = q;
  try {
    window.localStorage.setItem(PICKED, q);
  } catch {
    // without storage the pick lasts for this page
  }
  heard.forEach((f) => f());
}
export function onPickedRound(f: () => void) {
  heard.add(f);
  return () => void heard.delete(f);
}

export interface RoundSpan {
  quant: Quant;
  from: string | null;
  last: string | null;
  kings: number;
}

export function roundSpans(kings: King[], order: Quant[]): RoundSpan[] {
  return order.map((quant) => {
    const own = kings.filter((k) => roundOf(k) === quant);
    const crowned = own.filter((k) => k.submission_id);
    return { quant, from: own[0]?.crowned_at ?? null, last: crowned.at(-1)?.crowned_at ?? null, kings: crowned.length };
  });
}

// the round being played is the last king's; every other round in the feed is closed. A closed round, newest first,
// with when it opened, its final king and when the next round took over
export interface ClosedRound {
  quant: Quant;
  from: string;
  closed: string;
  kings: number;
  final: string | null;
}

// the crowned kings of one round, the genesis not counted
export const crownedIn = (kings: King[], quant: Quant) =>
  kings.filter((k) => roundOf(k) === quant && k.submission_id).length;

// a round's name as people say it: 27B, Affine 9B, 27B FP8
export const roundLabel = (q: Quant): string => ROUNDS[q]?.label ?? q;

// the start page's round: the newest of the rounds it follows
export const liveRound = (kings: King[]): Quant | null => {
  const own = kings.filter((k) => onStart(roundOf(k)));
  return own.length ? roundOf(own[own.length - 1]) : null;
};

export function closedRounds(allKings: King[]): ClosedRound[] {
  const kings = allKings.filter((k) => onStart(roundOf(k)));
  const order = [...new Set(kings.map(roundOf))];
  return order
    .slice(0, -1)
    .map((quant, i) => {
      const own = kings.filter((k) => roundOf(k) === quant);
      const crowned = own.filter((k) => k.submission_id);
      const next = kings.find((k) => roundOf(k) === order[i + 1]);
      return {
        quant,
        from: own[0].crowned_at,
        closed: next?.crowned_at ?? own[own.length - 1].crowned_at,
        kings: crowned.length,
        final: crowned.at(-1)?.name ?? null,
      };
    })
    .reverse();
}

// a closed chapter of a round: its kings up to the switch to the next dataset, by the dataset their figures are on.
// The round goes on; the chapter's lineage is in the archive under its own address (/archive/27b-v7)
export interface ClosedChapter {
  quant: Quant;
  // its place in the round's chapters, and its address
  chapter: number;
  slug: string;
  dataset: Dataset;
  next: Dataset;
  from: string | null;
  closed: string;
  kings: number;
  final: string | null;
  // where its figure stood when it closed, in %
  gain: number | null;
}

export function closedChapters(feed: FeedState): ClosedChapter[] {
  const out: ClosedChapter[] = [];
  for (const quant of KEYS) {
    const ranked = withGains(feed.kings, quant, feed.datasets);
    const chapters = chaptersOf(feed.datasets, quant, roundStart(ranked));
    if (chapters.length < 2) continue;
    for (let c = chapters.length - 2; c >= 0; c--) {
      const own = ranked.filter((k) => k.submission_id && k.chapter <= c);
      const last = own.at(-1);
      if (!last) continue;
      out.push({
        quant,
        chapter: c,
        slug: `${roundSlug(quant)}-${chapters[c].dataset.id}`,
        dataset: chapters[c].dataset,
        next: chapters[c + 1].dataset,
        from: ranked[0]?.crowned_at ?? null,
        closed: new Date(chapters[c + 1].from).toISOString(),
        kings: own.filter((k) => k.chapter === c).length,
        final: last.name,
        gain: 100 * (1 - relIn(last, chapters, c)),
      });
    }
  }
  return out;
}

// the models a round evaluated: every duel its kings won or held, counted from the lost challenges and the crowns
export function evaluatedIn(kings: King[], losers: Loser[], quant: Quant) {
  const own = new Set(kings.filter((k) => roundOf(k) === quant).map((k) => k.id));
  return losers.filter((l) => own.has(l.king_id)).length + crownedIn(kings, quant);
}

// the UTC days a span touches, both ends counted: 16 to 19 Oct is four days
export const calendarDays = (from: string, to: string) =>
  Math.floor(Date.parse(to.slice(0, 10)) / 86_400_000) - Math.floor(Date.parse(from.slice(0, 10)) / 86_400_000) + 1;

// the feed's entry for a round, when the backend sends competitions
export const competitionOf = (feed: FeedState, round: Quant) =>
  feed.competitions?.find((c) => roundOf(c) === round) ?? null;

// how many kings a competition pays at once: its own count, else the feed's slots shared out evenly
export const slotsPerRound = (feed: FeedState, round: Quant) =>
  competitionOf(feed, round)?.slots ?? Math.max(1, Math.round(feed.reign.slots / Math.max(1, openRounds(feed).length)));

export interface RoundFacts {
  round: Quant;
  teacher: string;
  // the share of the king's KL a challenger must be closer by; the round's share of the emission, and how it is paid:
  // to its newest `paid` kings, `kingShare` each
  margin: number;
  share: number | null;
  paid: number;
  kingShare: number;
  king: RankedKing | null;
  kings: number;
  // how far the round has come on the dataset live now; null before its first king
  standing: Standing | null;
}

// what a round's tab and its sections say about it: the teacher, the rules, its reigning king and how far it has come
export function roundFacts(feed: FeedState, round: Quant): RoundFacts {
  const c = competitionOf(feed, round);
  const ranked = withGains(feed.kings, round, feed.datasets);
  const crowned = ranked.filter((k) => k.submission_id);
  return {
    round,
    teacher: c?.teacher ?? ROUNDS[round]?.teacher ?? feed.teacher,
    margin: c?.margin ?? feed.margins.kl,
    share: c?.share ?? null,
    paid: slotsPerRound(feed, round),
    kingShare: c?.share != null ? c.share / Math.max(1, c.slots ?? 1) : feed.reign.share,
    king: crowned.at(-1) ?? null,
    kings: crowned.length,
    standing: standingOf(ranked, round, feed.datasets),
  };
}
