// The eval dataset's versions. Each eval draws its samples from the dataset live at the time, and a KL compares only
// with KLs on the same dataset. A version that names a baseline for a competition (the genesis's KL and the reigning
// king's on the new samples) opens a new chapter there: the chained figure starts again from that measurement. A
// version without one leaves the chain as it is.

import content from "../content/datasets.json";
import preview from "../fixtures/dataset-v8.preview.json";
import type { Dataset, FeedState, Quant } from "../types/feed";
import { roundOf } from "./kings";

const CONTENT = content.datasets as Dataset[];

// the address parameter that asks for a preview (?dataset=v8)
export const PREVIEW_PARAM = "dataset";
const PREVIEWS: Record<string, Dataset> = { [preview.param]: preview.dataset as Dataset };

const startOf = (d: Dataset) => (d.started_at ? Date.parse(d.started_at) : -Infinity);

// the versions in force at `now`, oldest first: the feed's own when it sends them, else the content's; a preview
// adds its version on top of either. A version that has not started yet is not on the page
export function datasetsOf(feed: FeedState, asked: string, now: number): Dataset[] {
  const known = feed.datasets?.length ? feed.datasets : CONTENT;
  const extra = PREVIEWS[asked];
  const all = extra && !known.some((d) => d.id === extra.id) ? [...known, extra] : known;
  return all.filter((d) => startOf(d) <= now).sort((a, b) => startOf(a) - startOf(b));
}

export const withDatasets = (feed: FeedState, asked: string, now: number): FeedState => ({ ...feed, datasets: datasetsOf(feed, asked, now) });

export interface Chapter {
  dataset: Dataset;
  // when it began, in ms; the first runs from the round's start
  from: number;
  // where its chain starts: the reigning king's KL relative to genesis on this dataset, that KL, and the king
  // measured; null for the first chapter, which starts at the genesis
  base: { rel: number; kl: number; king: string | null } | null;
}

// a round's chapters, oldest first: the dataset live when the round opened (start, in ms; the first dataset when
// not given), then every later one with a baseline for the round
export function chaptersOf(datasets: Dataset[] | undefined, round: Quant, start?: number | null): Chapter[] {
  const chapters: Chapter[] = [];
  const all = datasets ?? [];
  // the datasets replaced before the round opened are not its own
  let first = 0;
  if (start != null) while (first + 1 < all.length && startOf(all[first + 1]) <= start) first++;
  for (const dataset of all.slice(first)) {
    if (!chapters.length) {
      chapters.push({ dataset, from: -Infinity, base: null });
      continue;
    }
    const b = dataset.baselines.find((x) => roundOf(x) === round);
    if (b && b.genesis_kl > 0) chapters.push({ dataset, from: startOf(dataset), base: { rel: b.king_kl / b.genesis_kl, kl: b.king_kl, king: b.king } });
  }
  return chapters;
}

// the chapter a time falls in, by its place in the list
export function chapterAt(chapters: Chapter[], t: number): number {
  let i = 0;
  while (i + 1 < chapters.length && t >= chapters[i + 1].from) i++;
  return i;
}

// when a round opened: its genesis's time, in ms
export const roundStart = (kings: { crowned_at: string }[]) => (kings.length ? Date.parse(kings[0].crowned_at) : null);

// figures name their dataset once the site has had more than one
export const named = (datasets: Dataset[] | undefined) => (datasets?.length ?? 0) > 1;

// a dataset inside a sentence ("on dataset v8"), and its version alone ("v8")
export const datasetWords = (d: Dataset) => d.name.charAt(0).toLowerCase() + d.name.slice(1);
export const datasetShort = (d: Dataset) => d.id;

// the newest version, when figures restarted on it somewhere: what the dashboard's notice is about
export function restartOf(datasets: Dataset[] | undefined): Dataset | null {
  const last = datasets?.at(-1);
  return last && datasets!.length > 1 && last.baselines.length ? last : null;
}
