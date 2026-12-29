// A competition whose original moves on: Ingot follows another subnet's newest model (Affine's head). Its heads are
// published in a schedule beside the mirrored model, each with the time it comes into force; a new head may come into
// force only at fixed slots (weekdays at an hour, UTC) and is in the schedule a notice period before.

import model from "../content/model.json";
import type { Quant } from "../types/feed";

export interface Rotation {
  // the schedule file and the repo its heads are commits of
  url: string;
  repo: string;
  // UTC weekdays (Sunday 0) and hour a head may take over at
  weekdays: number[];
  hour: number;
  noticeHours: number;
  // who trains the original
  source: string;
  sourceUrl: string;
}

export interface TeacherHead {
  revision: string;
  // ms
  from: number;
  // the source's own name for it (r000295), else our commit
  name: string;
  // how its benchmark runs name it after the prefix: the source's name, else the start of the source's version hash
  run: string;
}

export interface TeacherClock {
  current: TeacherHead | null;
  // a head published to take over at the next slot
  next: TeacherHead | null;
  // the next slot a head may take over at, ms; with `next`, its time
  slot: number;
  // where the current stretch started: the later of the last slot and the current head's start, ms
  since: number;
}

const ROUNDS = model.rounds as Record<string, { teacherRotation?: Rotation }>;

export const rotationOf = (q: Quant): Rotation | null => ROUNDS[q]?.teacherRotation ?? null;

interface ScheduleDoc {
  heads?: { revision?: string; active_from?: string; source_round?: string; source_version?: string }[];
}

export function parseSchedule(doc: ScheduleDoc): TeacherHead[] {
  return (doc.heads ?? [])
    .filter((h) => h.revision && h.active_from)
    .map((h) => ({
      revision: h.revision!,
      from: Date.parse(h.active_from!),
      name: h.source_round ?? h.revision!.slice(0, 7),
      run: h.source_round ?? (h.source_version ?? h.revision!).slice(0, 8),
    }))
    .filter((h) => Number.isFinite(h.from))
    .sort((a, b) => a.from - b.from);
}

// the slot after `now`, or before it with step -1
export function slot(now: number, r: Rotation, step: 1 | -1 = 1): number {
  const d = new Date(now);
  const base = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate(), r.hour);
  for (let i = 0; i <= 8; i++) {
    const t = base + step * i * 86_400_000;
    if ((step === 1 ? t > now : t <= now) && r.weekdays.includes(new Date(t).getUTCDay())) return t;
  }
  return now + step * 7 * 86_400_000;
}

export function clockOf(heads: TeacherHead[], r: Rotation, now: number): TeacherClock {
  const past = heads.filter((h) => h.from <= now);
  const current = past.at(-1) ?? null;
  const next = heads.find((h) => h.from > now) ?? null;
  const since = Math.max(slot(now, r, -1), current?.from ?? 0);
  return { current, next, slot: next?.from ?? slot(now, r), since };
}

// a span ahead as days, hours and minutes: "2d 20h 34m", "20h 34m", "34m"
export function countdown(ms: number): string {
  const m = Math.max(0, Math.floor(ms / 60_000));
  const d = Math.floor(m / 1440);
  const h = Math.floor((m % 1440) / 60);
  const min = m % 60;
  if (d) return `${d}d ${h}h ${min}m`;
  if (h) return `${h}h ${min}m`;
  return `${min}m`;
}

// a moment as "Thu 18 Dec, 12:00", in UTC
export const slotLabel = (ms: number) =>
  new Date(ms).toLocaleString("en-GB", {
    weekday: "short",
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
    timeZone: "UTC",
  });
