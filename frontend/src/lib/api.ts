// Fetching the feed: JSON or an error with the status in it.

export async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { cache: "no-store", signal });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

export const DOWNLOADS_URL =
  "https://huggingface.co/api/models?author=dendriteholdings&search=Ingot&limit=200&expand%5B%5D=downloadsAllTime";

export async function getDownloads(signal?: AbortSignal) {
  const rows = await getJson<{ id: string; downloadsAllTime?: number }[]>(DOWNLOADS_URL, signal);
  return Object.fromEntries(rows.map((m) => [m.id, m.downloadsAllTime ?? 0]));
}
