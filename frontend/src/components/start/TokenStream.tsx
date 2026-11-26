import type { KeyboardEvent } from "react";
import { heat, SPECIAL, type Passage } from "../../lib/tokens";

interface Props {
  passage: Passage;
  vocab: Record<string, string>;
  // the chosen model's KL at each token
  kl: number[];
  at: number;
  onAt: (i: number) => void;
  label: string;
}

// the original's answer as text, each token shaded by one model's KL there; pointing at a token, or the arrow keys, pick it
export function TokenStream({ passage, vocab, kl, at, onAt, label }: Props) {
  const last = passage.tokens.length - 1;
  const move = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    onAt(Math.min(last, Math.max(0, at + step)));
  };
  return (
    <div className="tok-stream" tabIndex={0} aria-label={label} onKeyDown={move}>
      {passage.tokens.map((id, i) => {
        const text = vocab[id] ?? "";
        const special = SPECIAL.has(text);
        return (
          <span
            key={i}
            className={`tok h${heat(kl[i])}${special ? " mark" : ""}${i === at ? " at" : ""}`}
            onPointerEnter={() => onAt(i)}
            onClick={() => onAt(i)}
          >
            {special ? text : text.replaceAll("\n", "↵\n")}
          </span>
        );
      })}
    </div>
  );
}
