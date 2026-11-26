// The queue and the recent duels, for the opening of 02 Duels: duels come in bursts, days apart, so the page counts a week.

import type { QueueRow } from "../types/feed";
import type { StreamEvent } from "./stream";

const DAY = 86_400_000;

// the running eval, everything behind it, and how far the run has got (0–1, null before it starts)
export interface QueueView {
  run: QueueRow | null;
  waiting: QueueRow[];
  share: number | null;
}

export function queueView(rows: QueueRow[]): QueueView {
  const run = rows.find((r) => r.state === "EVALUATING") ?? null;
  const waiting = rows.filter((r) => r !== run);
  const share = run?.sample_count && run.samples_done != null ? run.samples_done / run.sample_count : null;
  return { run, waiting, share };
}

// the last `days` of the stream: duels finished, crowns, failures, and the closest any challenger came
export function tally(events: StreamEvent[], now: number, days = 7) {
  const recent = events.filter((e) => now - Date.parse(e.at) < days * DAY);
  const duels = recent.filter((e) => e.kind !== "failed");
  const leads = duels.map((e) => e.lead).filter((l): l is number => l != null);
  return {
    duels: duels.length,
    crowns: duels.filter((e) => e.kind === "crowned").length,
    fails: recent.length - duels.length,
    bestLead: leads.length ? Math.max(...leads) : null,
  };
}

// the newest finished duel, failures aside
export const lastDuel = (events: StreamEvent[]) =>
  events.filter((e) => e.kind !== "failed").reduce<StreamEvent | null>((a, e) => (!a || e.at > a.at ? e : a), null);
