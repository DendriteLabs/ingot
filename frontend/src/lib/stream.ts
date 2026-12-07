// Duels and failures as one stream of events, newest first.

import type { Fail, QueueRow, Quant } from "../types/feed";
import type { DuelRow } from "./duels";
import { roundOf } from "./kings";

export type EventKind = "crowned" | "lost" | "diverged" | "failed";

export interface StreamEvent {
  key: string;
  at: string;
  kind: EventKind;
  uid: number | null;
  hotkey: string | null;
  king: string | null;
  // the competition's round, for naming its genesis
  round: Quant | null;
  lead: number | null;
  evalId: number | null;
  stage: Fail["stage"] | null;
  reason: string | null;
}

export function stream(duels: DuelRow[], fails: Fail[]): StreamEvent[] {
  const fromDuels = duels
    .filter((d) => d.finished_at)
    .map<StreamEvent>((d) => ({
      key: `d${d.id}`,
      at: d.finished_at as string,
      kind: d.verdict === "crowned" ? "crowned" : d.lead == null ? "diverged" : "lost",
      uid: d.uid,
      hotkey: d.hotkey,
      king: d.king,
      round: roundOf({ quant: d.quant ?? null, family: d.family }),
      lead: d.lead,
      evalId: d.id,
      stage: null,
      reason: d.error,
    }));
  const fromFails = fails.map<StreamEvent>((f, i) => ({
    key: `f${i}-${f.at}`,
    at: f.at,
    kind: "failed",
    uid: f.uid,
    hotkey: f.hotkey,
    king: null,
    round: null,
    lead: null,
    evalId: null,
    stage: f.stage,
    reason: f.reason,
  }));
  return [...fromDuels, ...fromFails].sort((a, b) => Date.parse(b.at) - Date.parse(a.at));
}

export interface MinerView {
  query: string;
  hotkeys: string[];
  uids: number[];
  events: StreamEvent[];
  queue: QueueRow[];
  crowns: number;
  bestLead: number | null;
}

// a hotkey (or the start of one, 6+ characters) or a uid; null when nothing matches
export function findMiner(query: string, events: StreamEvent[], queue: QueueRow[]): MinerView | null {
  const q = query.trim();
  if (!q) return null;
  const asUid = /^\d{1,4}$/.test(q) ? Number(q) : null;
  const matches = (uid: number | null, hotkey: string | null) =>
    asUid != null ? uid === asUid : q.length >= 6 && !!hotkey && hotkey.toLowerCase().startsWith(q.toLowerCase());
  const mine = events.filter((e) => matches(e.uid, e.hotkey));
  const waiting = queue.filter((r) => matches(r.uid, r.hotkey));
  if (!mine.length && !waiting.length) return null;
  const leads = mine.map((e) => e.lead).filter((v): v is number => v != null);
  return {
    query: q,
    hotkeys: [...new Set([...mine, ...waiting].map((e) => e.hotkey).filter((h): h is string => !!h))],
    uids: [...new Set([...mine, ...waiting].map((e) => e.uid).filter((u): u is number => u != null))],
    events: mine,
    queue: waiting,
    crowns: mine.filter((e) => e.kind === "crowned").length,
    bestLead: leads.length ? Math.max(...leads) : null,
  };
}
