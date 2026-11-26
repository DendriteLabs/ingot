// "19 hours", "2 days": how long something has lasted, in words for a sentence
export function lasted(fromIso: string, now: number) {
  const h = Math.max(0, (now - Date.parse(fromIso)) / 3_600_000);
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} minutes`;
  if (h < 48) return `${Math.round(h)} hour${Math.round(h) === 1 ? "" : "s"}`;
  return `${Math.round(h / 24)} days`;
}

export const daysSince = (fromIso: string, now: number) => Math.max(1, Math.round((now - Date.parse(fromIso)) / 86_400_000));
