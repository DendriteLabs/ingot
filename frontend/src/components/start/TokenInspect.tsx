import start from "../../content/start.json";
import { fill } from "../../lib/text";
import { prob, visible, type Passage, type TokenReader } from "../../lib/tokens";

const t = start.tokens;

interface Props {
  passage: Passage;
  vocab: Record<string, string>;
  models: string[];
  names: Record<string, string>;
  at: number;
}

// one token of the original's answer: how likely each model found it, and the five next tokens each expected there
export function TokenInspect({ passage, vocab, models, names, at }: Props) {
  const actual = passage.tokens[at];
  const piece = (id: number) => visible(vocab[id] ?? "");
  const column = (key: string, title: string, r: TokenReader, tone: string) => (
    <div key={key} className={`tok-col ${tone}`}>
      <div className="label">{title}</div>
      {r.top[at].map((id, j) => (
        <div key={j} className={`tok-row${id === actual ? " actual" : ""}`}>
          <code>{piece(id)}</code>
          <span className="num">{prob(r.top_p[at][j])}</span>
          <span className="tok-bar" aria-hidden="true">
            <i style={{ width: `${100 * r.top_p[at][j]}%` }} />
          </span>
        </div>
      ))}
    </div>
  );
  const tone = (m: string) => (m === "genesis" ? "other" : "king");

  return (
    <div className="tok-inspect" aria-live="polite">
      <p className="tok-head">
        {t.wrote} <code>{piece(actual)}</code>{" "}
        <span className="muted">{fill(t.gave, { p: prob(passage.teacher.p[at]) })}</span>
      </p>
      <dl className="tok-reads">
        {models.map((m) => (
          <div key={m} className={tone(m)}>
            <dt>{names[m]}</dt>
            <dd className="num">
              {prob(passage.models[m].p[at])} · KL {passage.models[m].kl[at].toFixed(3)}
            </dd>
          </div>
        ))}
      </dl>
      <div className="tok-cols">
        {column("original", t.original, passage.teacher, "original")}
        {models.map((m) => column(m, names[m], passage.models[m], tone(m)))}
      </div>
    </div>
  );
}
