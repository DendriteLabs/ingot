// The rounds the site shows as open: the start page's round (the competition the feed names, else model.json's
// "round") and every round open beside it. Until the feed has a king of an open round, its genesis is added, dated
// when the round opened. For the start page's round that also makes it the live round, the round before it moves to
// the archive and the queue (the round before's) reads empty. A round with its genesis in the feed is left as it is.

import model from "../content/model.json";
import type { FeedState, King, Quant } from "../types/feed";
import { roundOf } from "./kings";
import { openRounds } from "./rounds";

type RoundSpec = { family: string; quant: string; opens?: string };
const ROUNDS = model.rounds as Record<string, RoundSpec>;

// the start page's round and when it opened: from the feed's competition when it has one, else from model.json
export function liveFrom(feed: FeedState, now: string): { round: Quant; opens: string } {
  const c = feed.competition;
  const round = c ? roundOf(c) : (model.round as Quant);
  return { round, opens: c?.opened_at ?? ROUNDS[round]?.opens ?? now };
}

// beside: a round open next to the start page's one, which neither takes the feed's king nor clears its queue
export function withRound(feed: FeedState, round: Quant, opens: string, beside = false): FeedState {
  if (feed.kings.some((k) => roundOf(k) === round)) return feed;
  const spec = ROUNDS[round];
  const genesis: King = {
    id: -1 - feed.kings.filter((k) => k.id < 0).length,
    submission_id: null,
    hotkey: null,
    uid: null,
    hf_repo: "",
    crowned_at: opens,
    family: (!beside && feed.competition?.family) || spec.family,
    quant: spec.quant,
    ordinal: null,
    score: null,
    duel_challenger: null,
    duel_king: null,
    eval_id: null,
    name: "GENESIS",
  };
  if (beside) return { ...feed, kings: [...feed.kings, genesis] };
  return { ...feed, king: genesis, kings: [...feed.kings, genesis], queue: { ...feed.queue, rows: [] } };
}

// the feed with every open round in it: the start page's round first, then the ones beside it
export function withOpenRounds(feed: FeedState, now: string): FeedState {
  const { round, opens } = liveFrom(feed, now);
  const live = withRound(feed, round, opens);
  return openRounds(live)
    .filter((q) => q !== round)
    .reduce((f, q) => withRound(f, q, ROUNDS[q]?.opens ?? now, true), live);
}
