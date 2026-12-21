// One eval's page document (/api/evals/<id>.json) and what the page computes from its samples.

export interface RoleRun {
  kl: number;
  top1_agreement: number;
  // only older evals recorded hidden states, per layer
  one_minus_cos_by_layer?: Record<string, number>;
  dist_by_layer?: Record<string, number>;
}

export type LayerField = "one_minus_cos_by_layer" | "dist_by_layer";

export interface EvalSample {
  sample_id: string;
  domain: string;
  prompt_tokens: number;
  answer_tokens: number;
  ended_with_eos: boolean;
  runs: Record<string, RoleRun>;
}

export interface EvalRow {
  id: number;
  batch_round?: number | null;
  batch_rank?: number | null;
  submission_id: string;
  king_id: number;
  teacher: string;
  dataset_hash: string;
  seed: string;
  sample_count: number;
  score_challenger: number | null;
  score_king: number | null;
  // the KL drop the challenger needed, absolute
  margin: number | null;
  // KL of the teacher against its own rerun: the floor of what can be measured
  noise_kl: number | null;
  won: boolean | null;
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
  samples_done: number | null;
}

export interface EvalDoc {
  eval: EvalRow;
  // the competition the eval was run in
  family?: string | null;
  quant?: string | null;
  hotkey: string;
  uid: number | null;
  king: string;
  crowned_as: string | null;
  teacher: string;
  netuid: number;
  links?: { github?: string };
  samples: EvalSample[];
  artifacts: string[];
}

// lead of the challenger over the king on one sample, as a share of the king's KL, in %
export const sampleLead = (s: EvalSample) => {
  const king = s.runs.king?.kl;
  const chal = s.runs.challenger?.kl;
  return king && king > 0 && chal != null ? (100 * (king - chal)) / king : null;
};

export interface DomainRow {
  domain: string;
  n: number;
  tokens: number;
  king: number;
  challenger: number;
  // how much lower the challenger's KL is than the king's, in %
  gain: number;
}

// per domain, KL averaged over answer tokens, the way the eval's own score is
export function byDomain(samples: EvalSample[]): DomainRow[] {
  const acc = new Map<string, { n: number; tokens: number; king: number; challenger: number }>();
  for (const s of samples) {
    const king = s.runs.king?.kl;
    const chal = s.runs.challenger?.kl;
    if (king == null || chal == null) continue;
    const a = acc.get(s.domain) ?? { n: 0, tokens: 0, king: 0, challenger: 0 };
    a.n += 1;
    a.tokens += s.answer_tokens;
    a.king += king * s.answer_tokens;
    a.challenger += chal * s.answer_tokens;
    acc.set(s.domain, a);
  }
  return [...acc.entries()]
    .map(([domain, a]) => {
      const king = a.king / a.tokens;
      const challenger = a.challenger / a.tokens;
      return { domain, n: a.n, tokens: a.tokens, king, challenger, gain: 100 * (1 - challenger / king) };
    })
    .sort((x, y) => y.tokens - x.tokens);
}

// every sample's lead, low to high, against its rank in %: where the curve crosses 0 is the share
// of samples on which the challenger was closer
export function leadCurve(samples: EvalSample[]) {
  const leads = samples
    .map(sampleLead)
    .filter((v): v is number => v != null)
    .sort((a, b) => a - b);
  const n = leads.length;
  const x = leads.map((_, i) => (n > 1 ? (100 * i) / (n - 1) : 50));
  const closer = n ? leads.filter((v) => v > 0).length / n : 0;
  const median = n ? (n % 2 ? leads[(n - 1) / 2] : (leads[n / 2 - 1] + leads[n / 2]) / 2) : null;
  return { x, y: leads, closer, median };
}

// the eval's own result, in %: lead and what the margin asked for
export function evalLead(e: EvalRow) {
  if (!e.score_king || e.score_challenger == null) return { lead: null, needed: null };
  return {
    lead: (100 * (e.score_king - e.score_challenger)) / e.score_king,
    needed: e.margin != null ? (100 * e.margin) / e.score_king : null,
  };
}

export const hasLayers = (samples: EvalSample[], field: LayerField = "one_minus_cos_by_layer") =>
  samples.some((s) => s.runs.challenger?.[field]);

// a per-layer measure's mean for one role, weighted by answer tokens like the eval's means; layers in their recorded order
export function layerMeans(samples: EvalSample[], role: string, field: LayerField) {
  const sums = new Map<string, number>();
  let weight = 0;
  for (const s of samples) {
    const byLayer = s.runs[role]?.[field];
    if (!byLayer) continue;
    weight += s.answer_tokens;
    for (const [layer, v] of Object.entries(byLayer)) sums.set(layer, (sums.get(layer) ?? 0) + v * s.answer_tokens);
  }
  return weight ? [...sums].map(([layer, v]) => ({ layer, v: v / weight })) : [];
}
