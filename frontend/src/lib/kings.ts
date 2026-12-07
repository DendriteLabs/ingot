// Kings by round, with how much closer to the teacher each is than genesis.

import model from "../content/model.json";
import type { Dataset, King, Quant } from "../types/feed";
import { chapterAt, chaptersOf, named, roundStart, type Chapter } from "./datasets";

type RoundSpec = { family: string; quant: string };
const ROUNDS = Object.entries(model.rounds) as [Quant, RoundSpec][];

// a round is a model family and a quantization, as the validator's chain.toml pairs them: the 27B 1.75-bit round is
// qwen38_27b + q2, the 9B one qwen35_9b + q2. A family is matched by its start. A row that carries no family (from a
// backend before rounds had one) goes by its quant alone, to the first round that has it; a backend from before the
// 2-bit round sends no quant: everything it knew was 8-bit
export function roundOf(row: { quant: string | null; family?: string | null }): Quant {
  const quant = row.quant ?? "fp8";
  const family = row.family;
  const hit = family ? ROUNDS.find(([, r]) => r.quant === quant && family.startsWith(r.family)) : undefined;
  return (hit ?? ROUNDS.find(([, r]) => r.quant === quant))?.[0] ?? "fp8";
}

// genesis goes by its name too where it has one, " (Bonsai 2)" in the 1.75-bit round; the live round when not known
export const genesisTag = (quant: Quant = model.round as Quant) => {
  const name = model.rounds[quant].genesis;
  return name ? ` (${name})` : "";
};

// what a round's gains are measured from, by the name its competition gives it: "Bonsai 2 27B", "Bonsai 2 9B"; a
// round whose genesis is Ingot's own quantization has no such name and says "genesis"
export const baselineOf = (quant: Quant = model.round as Quant) => {
  const r = model.rounds[quant] as { baseline?: string; genesis?: string };
  return r.baseline || r.genesis || "genesis";
};

export const numeral = (name: string, quant?: Quant) => (name === "GENESIS" ? `Genesis${genesisTag(quant)}` : (name.split("-")[1] ?? name));

// a king by its own name, Ingot-VIII-9B-Q2; genesis by the model it is
export const kingName = (name: string, quant?: Quant) => (name === "GENESIS" ? numeral(name, quant) : name);

export function romanValue(roman: string) {
  const values: Record<string, number> = { I: 1, V: 5, X: 10, L: 50, C: 100 };
  const digits = [...roman].map((c) => values[c] ?? 0);
  return digits.reduce((total, v, i) => total + (v < (digits[i + 1] ?? 0) ? -v : v), 0);
}

export interface RankedKing extends King {
  // KL relative to genesis (1 = genesis), chained through each coronation duel within its dataset's chapter
  rel: number;
  // how much closer to the teacher than genesis, in %, on the dataset it was crowned on
  gain: number;
  // how much lower its KL was than the king it beat, in that duel, in %
  step: number | null;
  // the king it dethroned
  beat: string | null;
  // the chapter it was crowned in, by its place in the round's chapters
  chapter: number;
}

// each eval scores its own samples, so KLs from different evals do not compare; the chain does, within one dataset.
// A chapter that opens with a baseline starts the chain again from it
export function withGains(kings: King[], round: Quant, datasets: Dataset[] | undefined): RankedKing[] {
  const own = kings.filter((k) => roundOf(k) === round);
  const chapters = chaptersOf(datasets, round, roundStart(own));
  let rel = 1;
  let at = 0;
  let previous: string | null = null;
  return own.map((k) => {
    const chapter = chapterAt(chapters, Date.parse(k.crowned_at));
    if (chapter !== at) rel = chapters[chapter].base?.rel ?? rel;
    at = chapter;
    const duel = k.duel_challenger != null && k.duel_king ? k.duel_challenger / k.duel_king : null;
    if (duel != null) rel *= duel;
    const row = { ...k, rel, gain: 100 * (1 - rel), step: duel == null ? null : 100 * (1 - duel), beat: previous, chapter };
    previous = k.name;
    return row;
  });
}

// a king's KL relative to genesis in a chapter: its own where it was crowned there, else that chapter's baseline
// (the king as measured on the new samples)
export const relIn = (king: RankedKing, chapters: Chapter[], chapter: number) =>
  king.chapter === chapter ? king.rel : (chapters[chapter]?.base?.rel ?? king.rel);

export interface Standing {
  // the reigning king's KL below genesis on the dataset live now, in %, and that KL where one measurement gives it
  gain: number;
  kl: number | null;
  // the dataset the figure is on, once the site has had more than one; else the figure needs no name
  dataset: Dataset | null;
  // the chapter before: its dataset and where its figure stood when it closed
  previous: { dataset: Dataset; gain: number } | null;
}

// where a round stands now: the reigning king on the newest chapter
export function standingOf(ranked: RankedKing[], round: Quant, datasets: Dataset[] | undefined): Standing | null {
  const king = crowned(ranked).at(-1);
  if (!king) return null;
  const chapters = chaptersOf(datasets, round, roundStart(ranked));
  const now = Math.max(0, chapters.length - 1);
  const before = now - 1;
  const closing = before >= 0 ? crowned(ranked).filter((k) => k.chapter <= before).at(-1) : undefined;
  return {
    gain: 100 * (1 - relIn(king, chapters, now)),
    kl: king.chapter === now ? king.score : (chapters[now]?.base?.kl ?? king.score),
    dataset: named(datasets) ? (chapters[now]?.dataset ?? null) : null,
    previous: closing ? { dataset: chapters[before].dataset, gain: 100 * (1 - relIn(closing, chapters, before)) } : null,
  };
}

export const crowned = (kings: RankedKing[]) => kings.filter((k) => k.submission_id);

export const reigning = (kings: RankedKing[]) => crowned(kings).at(-1) ?? null;
