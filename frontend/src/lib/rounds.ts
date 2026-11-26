// The rounds so far, from the kings: when each opened, its last coronation and how many kings it crowned.

import model from "../content/model.json";
import type { FeedState, King, Loser, Quant } from "../types/feed";
import { roundOf, withGains, type RankedKing } from "./kings";

type RoundSpec = { label: string; short?: string; slug?: string; open: boolean; start?: boolean; teacher?: string };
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
export const crownedIn = (kings: King[], quant: Quant) => kings.filter((k) => roundOf(k) === quant && k.submission_id).length;

// a round's name as people say it: 8-bit, 1.75-bit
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

// the models a round evaluated: every duel its kings won or held, counted from the lost challenges and the crowns
export function evaluatedIn(kings: King[], losers: Loser[], quant: Quant) {
  const own = new Set(kings.filter((k) => roundOf(k) === quant).map((k) => k.id));
  return losers.filter((l) => own.has(l.king_id)).length + crownedIn(kings, quant);
}

// the UTC days a span touches, both ends counted: 16 to 19 Oct is four days
export const calendarDays = (from: string, to: string) =>
  Math.floor(Date.parse(to.slice(0, 10)) / 86_400_000) - Math.floor(Date.parse(from.slice(0, 10)) / 86_400_000) + 1;

// the feed's entry for a round, when the backend sends competitions
export const competitionOf = (feed: FeedState, round: Quant) => feed.competitions?.find((c) => roundOf(c) === round) ?? null;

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
}

// what a round's tab and its sections say about it: the teacher, the rules, its reigning king and how far it has come
export function roundFacts(feed: FeedState, round: Quant): RoundFacts {
  const c = competitionOf(feed, round);
  const ranked = withGains(feed.kings, round);
  const crowned = ranked.filter((k) => k.submission_id);
  return {
    round,
    teacher: c?.teacher ?? ROUNDS[round]?.teacher ?? feed.teacher,
    margin: c?.margin ?? feed.margins.kl,
    share: c?.share ?? null,
    paid: slotsPerRound(feed, round),
    kingShare: feed.reign.share,
    king: crowned.at(-1) ?? null,
    kings: crowned.length,
  };
}
