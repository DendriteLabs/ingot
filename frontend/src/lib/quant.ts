// A toy layer for the compression figure: random weights, and the ternary version a round keeps.

export const BLOCK = 8;

const mulberry = (seed: number) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

// rows of normally spread weights, clipped to −1…1, the same every time for a seed
export function weights(cols: number, rows: number, seed = 97): number[][] {
  const rnd = mulberry(seed);
  const normal = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => Math.max(-1, Math.min(1, normal() * 0.38))));
}

// absmean ternary: one scale per block (its mean |w|), each weight rounded to −1, 0 or +1 of it
export function ternary(row: number[], block = BLOCK) {
  const t: number[] = [];
  const scale: number[] = [];
  for (let i = 0; i < row.length; i += block) {
    const part = row.slice(i, i + block);
    const s = part.reduce((a, w) => a + Math.abs(w), 0) / part.length || 1;
    scale.push(s);
    for (const w of part) t.push(Math.max(-1, Math.min(1, Math.round(w / s))) || 0);
  }
  return { t, scale };
}
