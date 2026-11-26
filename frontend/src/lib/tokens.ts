// The token by token figure: the original's answers to held-out agent steps, read by each model token by token
// (/data/kl-demo.json, written by the duel tooling's kl_passages.py).

export interface TokenReader {
  // its probability of each token the original wrote
  p: number[];
  // its five likeliest next tokens at each position (vocab ids) and their probabilities
  top: number[][];
  top_p: number[][];
}

export interface ModelReader extends TokenReader {
  // KL(original ‖ model) at each token
  kl: number[];
  // mean KL per token over the shown window
  kl_window: number;
}

export interface Passage {
  id: string;
  domain: string;
  prompt_tokens: number;
  answer_tokens: number;
  // the shown tokens' place in the answer, [first, end) counted from 0
  window: [number, number];
  // the message the answer replies to
  last: { role: string; content: string };
  tokens: number[];
  teacher: TokenReader;
  models: Record<string, ModelReader>;
}

// one benchmark's held-out steps: each model's mean KL per token over all of them
export interface DemoSummary {
  domain: string;
  n: number;
  kl: Record<string, number>;
}

export interface KlDemo {
  // the models read in the passages
  models: string[];
  // the models in the summary, which may be newer than the passages'
  summary_models?: string[];
  summary: DemoSummary[];
  passages: Passage[];
  vocab: Record<string, string>;
}

// the reasoning and tool-call markers, drawn as marks rather than text
export const SPECIAL = new Set(["<think>", "</think>", "<tool_call>", "</tool_call>"]);

// a token's shade in four steps, so the text on it stays readable: none, two tints, then solid
export const HEAT = [0.05, 0.15, 0.4];
export const heat = (kl: number) => HEAT.filter((t) => kl >= t).length;

// whitespace made visible, for a token shown on its own
export const visible = (piece: string) => piece.replaceAll(" ", "␣").replaceAll("\n", "↵").replaceAll("\t", "⇥");

// a probability as people read it: whole percents, one decimal under 10%, and the ends named
export const prob = (p: number) => (p >= 0.995 ? "100%" : p < 0.001 ? "<0.1%" : `${(100 * p).toFixed(p < 0.1 ? 1 : 0)}%`);

// the demo's model keys as names: the genesis by its model's name, a king by its numeral
export const readerName = (key: string, genesis: string) => (key === "genesis" ? genesis : `King ${key.toUpperCase()}`);

// a short domain name for the step picker
export const domainKey = (domain: string) => (domain.startsWith("Terminal") ? "tb" : "swe");

// the passages of one domain, in the file's order
export const passagesOf = (demo: KlDemo, domain: string) => demo.passages.filter((p) => domainKey(p.domain) === domain);

// where a model reads the original worst in a passage: the figure opens there
export const worstAt = (kl: number[]) => kl.reduce((best, v, i) => (v > kl[best] ? i : best), 0);

// how much further from the original a model is than the closest one, in %
export const behind = (kl: number, best: number) => (100 * (kl - best)) / best;

// JSON string escapes as the characters they stand for
const ESCAPES: Record<string, string> = { n: "\n", t: "\t", r: "\r", '"': '"', "\\": "\\", "/": "/", b: "\b", f: "\f" };
const unescape = (s: string) =>
  s.replace(/\\(u[0-9a-fA-F]{4}|[ntr"\\/bf])/g, (_m, e: string) =>
    e.length === 5 ? String.fromCharCode(parseInt(e.slice(1), 16)) : ESCAPES[e],
  );

// a Terminal-Bench tool result comes as JSON ({"returncode": 0, "output": "..."}, escapes like \u003c for <), which is how
// the model reads it; for people its output is shown decoded. The file keeps the first 4,000 characters, so the JSON may be cut.
export function readableContext(content: string): { text: string; code: number | null; decoded: boolean } {
  if (!/^\s*\{\s*"returncode"/.test(content)) return { text: content, code: null, decoded: false };
  try {
    const o = JSON.parse(content) as { returncode?: number; output?: unknown };
    if (typeof o.output === "string") return { text: o.output, code: o.returncode ?? null, decoded: true };
  } catch {
    // cut short: read the output string as far as it goes
  }
  const code = /"returncode":\s*(-?\d+)/.exec(content);
  const at = content.indexOf('"output": "');
  if (at < 0) return { text: content, code: null, decoded: false };
  const rest = content.slice(at + 11).replace(/"\s*\}\s*$/, "");
  return { text: unescape(rest), code: code ? +code[1] : null, decoded: true };
}
