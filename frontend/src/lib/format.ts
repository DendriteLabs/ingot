// Text for numbers, times and hotkeys, as every view shows them.

const MINUS = "−";

export const int = (n: number) => n.toLocaleString("en-US");

export const pct = (v: number, digits = 1) => `${v < 0 ? MINUS : ""}${Math.abs(v).toFixed(digits)}%`;

// a share of the emission as people say it: a third, half, else whole percents
export const shareWords = (v: number) => (Math.abs(v - 1 / 3) < 0.005 ? "a third" : Math.abs(v - 0.5) < 0.005 ? "half" : `${Math.round(v * 100)}%`);

export const signed = (v: number, digits = 1) => `${v < 0 ? MINUS : "+"}${Math.abs(v).toFixed(digits)}`;

export const kl = (v: number | null | undefined) => (v == null || !Number.isFinite(v) ? "—" : v.toFixed(4));

export const gb = (v: number) => `${v.toFixed(v < 100 ? 2 : 1)} GB`;

export const shortKey = (hotkey: string | null | undefined) => (hotkey ? `${hotkey.slice(0, 6)}…${hotkey.slice(-4)}` : "—");

const span = (seconds: number) => {
  const m = Math.floor(seconds / 60);
  if (m < 1) return `${Math.max(0, Math.floor(seconds))}s`;
  if (m < 60) return `${m}m`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h`;
  return `${Math.floor(h / 24)}d`;
};

export function ago(iso: string | null | undefined, now = Date.now()) {
  if (!iso) return "—";
  const s = (now - new Date(iso).getTime()) / 1000;
  return s < 5 ? "just now" : `${span(s)} ago`;
}

export function until(iso: string | null | undefined, now = Date.now()) {
  if (!iso) return "—";
  const s = (new Date(iso).getTime() - now) / 1000;
  if (s <= 0) return "ended";
  const h = Math.floor(s / 3600);
  return h >= 24 ? `in ${Math.floor(h / 24)}d ${h % 24}h` : `in ${span(s)}`;
}

export function stamp(iso: string | null | undefined) {
  if (!iso) return "—";
  return new Date(iso).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "UTC",
    hour12: false,
  });
}

// a day as "10 Nov", in UTC
export const day = (ms: number) => new Date(ms).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });

export const hubUrl = (repo: string) => `https://huggingface.co/${repo}`;

export const minerUrl = (netuid: number, hotkey: string) =>
  `https://taomarketcap.com/subnets/${netuid}/miners?query=${encodeURIComponent(hotkey)}`;
