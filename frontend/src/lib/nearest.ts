// The index of the position closest to x, or null when there is none within reach; snaps a pointer to a mark near it.

// how close, in % of the width, a pointer must come to a mark to snap to it
export const SNAP = 3;

export function nearest(positions: (number | null)[], x: number, within = Infinity): number | null {
  let best: number | null = null;
  positions.forEach((p, i) => {
    if (p != null && (best == null || Math.abs(p - x) < Math.abs((positions[best] as number) - x))) best = i;
  });
  return best != null && Math.abs((positions[best] as number) - x) <= within ? best : null;
}

// where a pointer is across an element, in % of its width
export const pointerShare = (e: { clientX: number; currentTarget: Element }) => {
  const r = e.currentTarget.getBoundingClientRect();
  return r.width ? Math.min(100, Math.max(0, (100 * (e.clientX - r.left)) / r.width)) : 0;
};

// the index of the point closest to (x, y) on screen, among those given; null when there are none
export function nearest2d(points: ({ x: number; y: number } | null)[], x: number, y: number): number | null {
  let best: number | null = null;
  let dist = Infinity;
  points.forEach((p, i) => {
    if (!p) return;
    const d = (p.x - x) ** 2 + (p.y - y) ** 2;
    if (d < dist) [best, dist] = [i, d];
  });
  return best;
}
