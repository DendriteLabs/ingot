// fills {placeholders} in content strings
export const fill = (text: string, values: Record<string, string | number>) =>
  text.replace(/\{(\w+)\}/g, (_, k: string) => String(values[k] ?? `{${k}}`));

// of n things, the one whose text is longest, which in a monospaced face is the widest
export function widest(n: number, text: (i: number) => string): number | null {
  let best: number | null = null;
  let len = -1;
  for (let i = 0; i < n; i++) {
    const l = text(i).length;
    if (l > len) [best, len] = [i, l];
  }
  return best;
}
