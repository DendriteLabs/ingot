// DEV-ONLY FIXTURE, not data. With the dev server and ?fixture=qwen4 in the address the feed is shown as the
// validator will send it at the launch of the third competition (chain.toml's qwen4_35b.q2): the competition's entry
// and its genesis row, no king and no eval yet, and every open competition's margin, share and paid slots as
// chain.toml has them now. The shapes are those of src/dashboard/state.py (_competitions, _kings, _reign). A
// production build never turns it on: the switch below is false there, and the bundler drops what hangs on it.

import type { FeedCompetition, FeedState, King } from "../types/feed";

const on = import.meta.env.DEV && new URLSearchParams(window.location.search).get("fixture")?.split(",").includes("qwen4");

// chain.toml [quants.*]: kl_margin, emission_share, slots
const RULES: Record<string, { margin: number; share: number; slots: number }> = {
  "qwen38_27b.q2": { margin: 0.015, share: 0.3333333333, slots: 1 },
  "qwen35_9b.q2": { margin: 0.03, share: 0.3333333333, slots: 1 },
  "qwen4_35b.q2": { margin: 0.06, share: 0.3333333333, slots: 1 },
};
const QWEN4 = { family: "qwen4_35b", quant: "q2", label: "35B-Q2", teacher: "Qwen/Qwen4-35B-A3B", genesis: "dendriteholdings/Ingot-genesis-35B-Q2" };
// the genesis row's time: the competition's opening, a little before the page was loaded
const OPENED = new Date(Date.now() - 3_600_000).toISOString();

export function withQwen4(feed: FeedState): FeedState {
  if (!import.meta.env.DEV) return feed;
  if (!on) return feed;
  const id = `${QWEN4.family}.${QWEN4.quant}`;
  const competitions = (feed.competitions ?? []).map((c) => (c.open && RULES[c.id] ? { ...c, ...RULES[c.id] } : c));
  const reign = { ...feed.reign, slots: 3, share: RULES[id].share };
  if (competitions.some((c) => c.id === id)) return { ...feed, competitions, reign };
  // a genesis row as _kings sends one before any eval: no submission, no score
  const genesis: King = {
    id: Math.max(0, ...feed.kings.map((k) => k.id)) + 1,
    submission_id: null,
    hotkey: null,
    uid: null,
    hf_repo: QWEN4.genesis,
    crowned_at: OPENED,
    family: QWEN4.family,
    quant: QWEN4.quant,
    ordinal: null,
    score: null,
    duel_challenger: null,
    duel_king: null,
    eval_id: null,
    name: "GENESIS",
  };
  const competition: FeedCompetition = { id, ...QWEN4, open: true, ...RULES[id], king: genesis };
  return { ...feed, kings: [...feed.kings, genesis], competitions: [...competitions, competition], reign };
}
