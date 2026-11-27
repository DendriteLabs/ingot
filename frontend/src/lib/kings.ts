// Kings by round, with how much closer to the teacher each is than genesis.

import model from "../content/model.json";
import type { King, Quant } from "../types/feed";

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

export const numeral = (name: string, quant?: Quant) => (name === "GENESIS" ? `Genesis${genesisTag(quant)}` : (name.split("-")[1] ?? name));

// a king by its own name, Ingot-VIII-9B-Q2; genesis by the model it is
export const kingName = (name: string, quant?: Quant) => (name === "GENESIS" ? numeral(name, quant) : name);

export function romanValue(roman: string) {
  const values: Record<string, number> = { I: 1, V: 5, X: 10, L: 50, C: 100 };
  const digits = [...roman].map((c) => values[c] ?? 0);
  return digits.reduce((total, v, i) => total + (v < (digits[i + 1] ?? 0) ? -v : v), 0);
}

export interface RankedKing extends King {
  // KL relative to genesis (1 = genesis), chained through each coronation duel
  rel: number;
  // how much closer to the teacher than genesis, in %
  gain: number;
  // how much lower its KL was than the king it beat, in that duel, in %
  step: number | null;
  // the king it dethroned
  beat: string | null;
}

// each eval scores its own samples, so KLs from different evals do not compare; the chain does
export function withGains(kings: King[], round: Quant): RankedKing[] {
  let rel = 1;
  let previous: string | null = null;
  return kings
    .filter((k) => roundOf(k) === round)
    .map((k) => {
      const duel = k.duel_challenger != null && k.duel_king ? k.duel_challenger / k.duel_king : null;
      if (duel != null) rel *= duel;
      const row = { ...k, rel, gain: 100 * (1 - rel), step: duel == null ? null : 100 * (1 - duel), beat: previous };
      previous = k.name;
      return row;
    });
}

export const crowned = (kings: RankedKing[]) => kings.filter((k) => k.submission_id);

export const reigning = (kings: RankedKing[]) => crowned(kings).at(-1) ?? null;
