// The scan along the king ingot: a number along the bar. King i is written while the scan runs from i to i + 1:
// the scanner's grid glides in, two heads write its blocks row by row, and the blocks heat from raw to their metal
// behind it. After the last king the scan glides on to the original, at `end`.

import { DEPTH, HEIGHT, profile } from "./ingot";

// within a king's step (0 to 1): the grid glides in, the heads write until WRITE_END; a block heats over HEAT steps
export const GLIDE = 0.15;
export const WRITE_END = 0.8;
export const HEAT = 0.9;
// two heads, one on the even rows and one on the odd, bottom up, each row front to back, the second LAG of a row behind
const PASSES = HEIGHT / 2;
const LAG = 0.5;

export const writeAt = (y: number, z: number) =>
  GLIDE + ((Math.floor(z / 2) + y / DEPTH + (z % 2) * LAG) / (PASSES + LAG)) * (WRITE_END - GLIDE);

// from this scan on king i is written and cold: it no longer changes
export const settledAt = (i: number) => i + WRITE_END + HEAT;

// the kings in painting order as runs: a run of kings that do not change can be painted once and kept as a picture,
// the others are painted every frame
export function runsOf(n: number, moving: (i: number) => boolean) {
  const runs: { from: number; to: number; kept: boolean }[] = [];
  for (let i = 0; i < n; i++) {
    const kept = !moving(i);
    const last = runs[runs.length - 1];
    if (last && kept && last.kept) last.to = i + 1;
    else runs.push({ from: i, to: i + 1, kept });
  }
  return runs;
}

// how hot a written block is at a scan, 0 raw to 1 its metal; null while it is not written yet
export function heatOf(scan: number, i: number, y: number, z: number) {
  const since = scan - i - writeAt(y, z);
  return since < 0 ? null : Math.min(1, since / HEAT);
}

// where the heads are within a king's step: each head's row and depth, while it writes
export function headsAt(step: number): { y: number; z: number }[] {
  const f = (step - GLIDE) / (WRITE_END - GLIDE);
  if (f <= 0 || f >= 1) return [];
  return [0, 1].flatMap((k) => {
    const local = f * (PASSES + LAG) - k * LAG;
    if (local < 0 || local >= PASSES) return [];
    const pass = Math.floor(local);
    const y = (local - pass) * DEPTH;
    const z = pass * 2 + k;
    const [lo, hi] = profile(z);
    return y < lo || y > hi ? [] : [{ y, z }];
  });
}

// a replay at a steady pace: the handle runs the timeline once, slowing only to land; each step of the scan (genesis,
// every king, the glide to the original) gets a share that is half equal, half its stretch of real time, so neither
// a burst of kings nor a quiet week drags
const EVEN = 0.5;
export function replay(at: number[], end: number, last: number) {
  const n = at.length;
  const first = at[0] ?? 0;
  const span = Math.max(1, last - first);
  const stops = [0, ...at.map((_, i) => i + 1), end];
  const times = [first, ...at, Math.max(last, at[n - 1] ?? first)];
  const marks = stops.map((_, k) => EVEN * (k / (stops.length - 1)) + (1 - EVEN) * ((times[k] - first) / span));
  const seconds = Math.min(8, 3 + 0.12 * n);
  return {
    seconds,
    // the scan a replay has reached after `sec` seconds
    at(sec: number) {
      if (sec <= 0) return 0;
      if (sec >= seconds) return end;
      const u = 1 - (1 - sec / seconds) ** 1.4;
      let k = 1;
      while (k < marks.length - 1 && marks[k] < u) k++;
      const f = Math.min(1, (u - marks[k - 1]) / Math.max(1e-9, marks[k] - marks[k - 1]));
      return stops[k - 1] + f * (stops[k] - stops[k - 1]);
    },
  };
}

// the scan at a time and back: king i is fully written when it was crowned; `last` is the timeline's end
export function scanOfTime(t: number, at: number[], end: number, last: number) {
  const n = at.length;
  if (!n || t <= at[0]) return 0;
  for (let i = 0; i < n - 1; i++) if (t < at[i + 1]) return i + 1 + ((t - at[i]) / (at[i + 1] - at[i])) * 0.999;
  return n + Math.min(1, (t - at[n - 1]) / Math.max(1, last - at[n - 1])) * (end - n);
}

export function timeOfScan(scan: number, at: number[], end: number, last: number) {
  const n = at.length;
  if (!n || scan <= 1) return at[0] ?? 0;
  if (scan >= n) return at[n - 1] + ((scan - n) / (end - n)) * (last - at[n - 1]);
  const i = Math.floor(scan) - 1;
  return at[i] + (scan - Math.floor(scan)) * (at[i + 1] - at[i]);
}

// eases each king's pull toward where it belongs: the pointed one all the way out, the reigning one a little, the
// rest back in (and forgotten once in); at once with less motion. True while any still moves.
export function stepPulls(pulls: Map<number, number>, pointed: number | null, reign: number | null, n: number, still: boolean) {
  for (const i of [pointed, reign]) if (i != null && i < n && !pulls.has(i)) pulls.set(i, 0);
  let moving = false;
  pulls.forEach((t, i) => {
    const to = i === pointed ? 1 : i === reign ? 0.35 : 0;
    const next = still || Math.abs(to - t) < 0.01 ? to : t + (to - t) * 0.14;
    if (next !== to) moving = true;
    if (next === 0 && to === 0) pulls.delete(i);
    else pulls.set(i, next);
  });
  return moving;
}

// the places the pointer can pick at a scan: the kings it has reached, the mould once all are, and the original
export function spotsOf(n: number, scan: number, places: { mould: number; original: number }) {
  const spots = Array.from({ length: Math.min(n, Math.ceil(scan)) }, (_, i) => ({ id: i, x: i }));
  if (scan >= n) spots.push({ id: n, x: places.mould });
  spots.push({ id: n + 1, x: places.original });
  return spots;
}
