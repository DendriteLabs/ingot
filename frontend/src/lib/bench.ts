// The external benchmarks: a round's runs, scores per model, the ranking of kings and the
// Artificial Analysis estimate. Same rules as the validator's own site.

import model from "../content/model.json";
import type { BenchRun, Quant } from "../types/feed";

export interface AaConfig {
  version: string;
  url: string;
  teacher: number;
  exponent: number;
  shared: Record<string, string[]>;
}

// a round's benchmark setup: its protocol, its reference runs, its suite and, where it has been fitted, the AA estimate
export interface BenchSpec {
  protocol: string;
  topK: number;
  teacherRun: string;
  // a rotating original: its runs are named this prefix plus the head's own name (Affine-9B-head-r000295), and a
  // king is compared with the head that was in force when it was crowned
  teacherPrefix?: string;
  genesisRun: string;
  // `when: "milestone"`: run at milestone kings only. `since`: run for kings crowned from that time on
  benchmarks: { name: string; kind: string; when?: string; since?: string }[];
  aa: AaConfig | null;
  // reference runs recorded under the same settings before the protocol was renamed: old run name -> the name it counts as
  carried?: { protocol: string; runs: Record<string, string> };
}

const SPECS = model.bench as Partial<Record<Quant, BenchSpec>>;

export const benchSpec = (round: Quant): BenchSpec | null => SPECS[round] ?? null;

export const complete = (r: BenchRun) =>
  r.status === "complete" && typeof r.score === "number" && Number.isFinite(r.score);

// a king's name is used again when its competition is set back to genesis
const KING = /^Ingot-[IVXLCDM]+-/;

// a round's runs: its protocol only, a stopped run left out, plus its carried reference runs under their new name.
// `since`: a king's run from before the round's kings start is an earlier king's of the same name, and is left out
export const roundRuns = (results: BenchRun[], { protocol, carried }: BenchSpec, since = -Infinity) =>
  results.flatMap((r) => {
    if (r.status === "stopped") return [];
    if (since > -Infinity && KING.test(r.model) && !(Date.parse(r.evaluated_at ?? "") >= since)) return [];
    if (r.protocol?.id?.startsWith(`${protocol}-`)) return [r];
    const as = carried && r.protocol?.id?.startsWith(`${carried.protocol}-`) ? carried.runs[r.model] : undefined;
    return as ? [{ ...r, model: as }] : [];
  });

// a model's run on a benchmark: the newest complete one, or the one under a given protocol version
export function runOf(runs: BenchRun[], model: string, benchmark: string, protocol?: string) {
  const own = runs.filter(
    (r) => r.model === model && r.benchmark === benchmark && complete(r) && (!protocol || r.protocol?.id === protocol),
  );
  return own.sort((a, b) => (b.evaluated_at ?? "").localeCompare(a.evaluated_at ?? ""))[0];
}

export function scoreOf(runs: BenchRun[], model: string, benchmark: string) {
  return runOf(runs, model, benchmark)?.score ?? null;
}

export const isRunning = (runs: BenchRun[], model: string) =>
  runs.some((r) => r.model === model && r.status === "running");

// the original's run to compare a king with: for a rotating original, the head in force when the king was crowned
// (from the schedule), else its newest run; otherwise the round's one original
export function teacherRunFor(
  spec: BenchSpec,
  runs: BenchRun[],
  heads: { name: string; from: number }[] | null,
  crownedAt: string | null | undefined,
): string {
  const prefix = spec.teacherPrefix;
  if (!prefix) return spec.teacherRun;
  const at = Date.parse(crownedAt ?? "");
  const head = heads && Number.isFinite(at) ? heads.filter((h) => h.from <= at).at(-1) : undefined;
  if (head) return `${prefix}${head.name}`;
  const newest = runs
    .filter((r) => r.model.startsWith(prefix))
    .sort((a, b) => (b.evaluated_at ?? "").localeCompare(a.evaluated_at ?? ""))[0];
  return newest?.model ?? spec.teacherRun;
}

// how far a model's run still going on a benchmark has got, "118 / 198 tasks"; null when none runs
export function runningOf(runs: BenchRun[], model: string, benchmark: string) {
  const run = runs.find((r) => r.model === model && r.benchmark === benchmark && r.status === "running");
  return run ? `${run.completed ?? "—"} / ${run.samples ?? "—"} tasks` : null;
}

// A release's tests: those every king gets, those that began with kings crowned by then (`since`), and any other
// it has a run on.
export const suiteFor = (runs: BenchRun[], model: string, spec: BenchSpec, crownedAt?: string | null) =>
  spec.benchmarks.filter(
    (b) =>
      (!b.when && (!b.since || (crownedAt != null && Date.parse(crownedAt) >= Date.parse(b.since)))) ||
      scoreOf(runs, model, b.name) != null ||
      runningOf(runs, model, b.name) != null,
  );

export interface KingBench {
  // benchmarks in the suite
  total: number;
  // benchmarks with a score
  done: number;
  // benchmarks at or above the reference (the original)
  ahead: number;
  // points against the reference, summed over the suite
  sum: number;
}

export function kingBench(runs: BenchRun[], benchmarks: string[], model: string, reference: string): KingBench {
  const pairs = benchmarks.map((b) => [scoreOf(runs, model, b), scoreOf(runs, reference, b)] as const);
  return {
    total: benchmarks.length,
    done: pairs.filter(([mine]) => mine != null).length,
    ahead: pairs.filter(([mine, base]) => mine != null && base != null && mine >= base).length,
    sum: pairs.reduce((total, [mine, base]) => total + (mine != null && base != null ? mine - base : 0), 0),
  };
}

// the best model on the full suite by summed points against the reference; null until one has a full suite, or while
// the suite has no benchmark to rank on
export function bestOnBenchmarks(runs: BenchRun[], benchmarks: string[], models: string[], reference: string) {
  if (!benchmarks.length) return null;
  const full = models
    .map((model) => ({
      model,
      ...kingBench(runs, benchmarks, model, reference),
    }))
    .filter((r) => r.done === benchmarks.length);
  return full.sort((a, b) => b.sum - a.sum)[0]?.model ?? null;
}

// AA has not run our models: the share of the teacher's scores a model keeps on four shared
// benchmarks, raised to the power that maps two published models onto their AA scores
export function aaEstimate(runs: BenchRun[], model: string, teacherRun: string, aa: AaConfig) {
  const groups: number[] = [];
  for (const names of Object.values(aa.shared)) {
    // the teacher's run under the same protocol version as the model's, so a rerun of the teacher does not skew it
    const pairs = names.map((name) => {
      const mine = runOf(runs, model, name);
      const ref = (mine && runOf(runs, teacherRun, name, mine.protocol?.id)) ?? runOf(runs, teacherRun, name);
      return [mine?.score ?? null, ref?.score ?? null] as const;
    });
    if (pairs.some(([mine]) => mine == null)) return null;
    const shares = pairs
      .filter(([, ref]) => ref != null && ref > 0)
      .map(([mine, ref]) => Math.min((mine as number) / (ref as number), 1));
    if (!shares.length) return null;
    groups.push(shares.reduce((a, b) => a + b, 0) / shares.length);
  }
  const share = groups.reduce((a, b) => a + b, 0) / groups.length;
  return { aa: aa.teacher * share ** aa.exponent, share };
}

// the error of a score: the larger of run-to-run noise and the binomial error at the run's score
export function errorOf(noise: Record<string, number>, benchmark: string, run: BenchRun | undefined) {
  const p = run && complete(run) && run.samples ? (run.score as number) / 100 : null;
  const binomial = p == null || !run?.samples ? null : 100 * Math.sqrt((p * (1 - p)) / run.samples);
  const errors = [noise[benchmark], binomial].filter((v): v is number => v != null);
  return errors.length ? Math.max(...errors) : null;
}

// the settings every model ran with, in one sentence
export function protocolSentence(runs: BenchRun[], topK: number) {
  const p = runs.map((r) => r.protocol).find((x) => x?.harbor_agent_timeout_multiplier) ?? runs[0]?.protocol;
  if (!p) return null;
  const sampling = [
    `temperature ${p.temperature.toFixed(1)}`,
    `top-p ${p.top_p}`,
    p.min_p != null ? `min-p ${p.min_p}` : null,
    `top-k ${topK}`,
  ]
    .filter(Boolean)
    .join(", ");
  return `All models use the same settings: ${sampling}; replies up to ${p.max_tokens.toLocaleString("en-US")} tokens; agents get ${p.step_limit} steps.`;
}
