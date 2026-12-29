// The validator's feed as the site reads it: /api/state.json, /api/benchmarks.json, /api/noise.json.

// a round's key in content/model.json: a model family and a quantization (q2 is the 27B round)
export type Quant = "q2" | "q2_9b" | "affine_6gb" | "q2_35b" | "muse_11gb" | "affine_10gb" | "fp8";

export interface King {
  id: number;
  submission_id: string | null;
  hotkey: string | null;
  uid: number | null;
  hf_repo: string;
  // the file to download and run; absent for kings mirrored before the feed carried it
  hf_file?: string | null;
  crowned_at: string;
  family: string;
  // the quantization as chain.toml names it (q2, fp8); with the family it makes the round, see roundOf
  quant: string | null;
  ordinal: number | null;
  score: number | null;
  duel_challenger: number | null;
  duel_king: number | null;
  eval_id: number | null;
  name: string;
  // a king from before its competition was set back to genesis
  retired?: boolean;
}

export interface ReignRow {
  name: string;
  uid: number;
  hotkey: string;
  hf_repo: string;
  crowned_at: string;
  ends_at: string;
  weight: number;
  family?: string | null;
  quant?: string | null;
}

export interface QueueRow {
  id: string;
  hotkey: string;
  uid: number | null;
  // the round the submission is for, once the backend sends it
  family?: string | null;
  quant?: string | null;
  state: string;
  created_at: string;
  updated_at: string;
  eval_id: number | null;
  samples_done: number | null;
  sample_count: number | null;
  eval_started_at: string | null;
}

export interface Duel {
  id: number;
  started_at: string | null;
  finished_at: string | null;
  king_id: number;
  sample_count: number | null;
  margin: number | null;
  score_challenger: number | null;
  score_king: number | null;
  won: boolean | null;
  error: string | null;
  hotkey: string;
  uid: number | null;
  king: string;
  family?: string | null;
  quant?: string | null;
}

export interface Loser {
  id: number;
  finished_at: string;
  king_id: number;
  score_challenger: number;
  score_king: number;
  uid: number | null;
  king: string;
  family?: string | null;
  quant?: string | null;
}

export interface Fail {
  hotkey: string;
  uid: number | null;
  quant: string | null;
  family?: string | null;
  stage: "INVALID" | "DUPLICATE" | "FAILED" | "UPLOAD";
  reason: string | null;
  at: string;
  invalid_left: number;
  barred: boolean;
  barred_by: string | null;
  barred_at: string | null;
}

// (unix seconds, block, TAO)
export type RegistrationPoint = [number, number, number];

// the competition open now, as chain.toml's [competition] names it; when the feed has it, it says which round is live
export interface Competition {
  family: string;
  quant: string;
  opened_at?: string | null;
}

// every competition the validator runs, open or closed, with its own teacher, margin and emission share
export interface FeedCompetition {
  id: string;
  family: string;
  quant: string;
  label: string;
  open: boolean;
  teacher: string | null;
  genesis: string;
  margin: number | null;
  share: number | null;
  // how many of its newest kings it pays at once
  slots?: number;
  king: King | null;
}

// a competition's starting point on a dataset version: the KLs of its genesis and of the king reigning at the switch,
// both measured on that version's samples
export interface DatasetBaseline {
  family: string;
  quant: string;
  genesis_kl: number;
  king_kl: number;
  king: string | null;
}

// one version of the eval dataset; started_at is null for the version the rounds began on
export interface Dataset {
  id: string;
  name: string;
  started_at: string | null;
  baselines: DatasetBaseline[];
}

export interface FeedState {
  updated_at: string;
  // the eval dataset's versions, oldest first; filled from the content while the feed does not send them
  datasets?: Dataset[];
  competition?: Competition;
  competitions?: FeedCompetition[];
  netuid: number;
  teacher: string;
  genesis: string;
  links: { github: string; dataset: string | null; huggingface: string | null };
  margins: { kl: number };
  king: King | null;
  kings: King[];
  stats: { evaluated: number; crowned: number; queued: number };
  reign: { slots: number; share: number; reign_days: number; kings: ReignRow[]; burn: { uid: number; weight: number } };
  queue: { counts: Record<string, number>; rows: QueueRow[] };
  history: Duel[];
  losers: Loser[];
  fails: Fail[];
  registration: RegistrationPoint[];
}

export interface BenchProtocol {
  id: string;
  temperature: number;
  top_p: number;
  min_p?: number | null;
  max_tokens: number;
  step_limit: number;
  harbor_timeout_multiplier: number;
  harbor_agent_timeout_multiplier?: number | null;
  agent_network?: boolean | null;
}

export interface BenchRun {
  benchmark: string;
  model: string;
  score: number | null;
  samples: number | null;
  // tasks finished so far, while it runs
  completed?: number | null;
  status: "complete" | "running" | "failed" | "stopped";
  protocol: BenchProtocol | null;
  evaluated_at: string | null;
}

export interface BenchFeed {
  updated_at: string;
  results: BenchRun[];
}

export interface NoiseFeed {
  benchmarks: { benchmark: string; noise_pp: number }[];
}

// all-time Hugging Face downloads per repo
export type Downloads = Record<string, number>;
