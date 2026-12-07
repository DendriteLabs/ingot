// The scan along the king ingot: a number along the bar's kings. King i is cast while the scan runs from i to i + 1;
// after the last king it rests a moment, to `end`. The replay's pace and the scan's place in real time.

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
