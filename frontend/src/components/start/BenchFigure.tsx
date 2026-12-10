import { useState, type ReactNode } from "react";
import model from "../../content/model.json";
import start from "../../content/start.json";
import { useBenchRows } from "../../hooks/useBenchRows";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { numeral } from "../../lib/kings";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";
import { BenchBars } from "../charts/BenchBars";
import { BenchDots } from "../charts/BenchDots";
import { Section, type SectionMeta } from "../shell/Section";
import { Figure } from "../ui/Figure";
import { Loading } from "../ui/Loading";
import { KingPicker } from "./KingPicker";

// the rounds with a benchmark suite
export type BenchRound = keyof typeof model.bench & Quant;
export const isBenchRound = (q: Quant): q is BenchRound => q in model.bench;

const COUNT = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];

// a round's benchmark scores: the original, genesis and a king to pick, on one scale per benchmark
// section: the figure is a section of its own: its tooltip beside the section's name, the king picker at the head's
// right end, and `after` under the cards
export function BenchFigure({
  round,
  bars,
  section,
}: {
  round: BenchRound;
  bars?: boolean;
  section?: { id: string; meta: SectionMeta; after?: ReactNode };
}) {
  const { noise, bench } = useFeed();
  const { benchKings: kings, runs, recommended, spec } = useModel(round);
  const [pick, setPick] = useState<string | null>(null);
  const picked = pick ?? recommended?.name ?? null;
  const { options, rows } = useBenchRows(runs, kings, picked, noise.data ?? {}, spec);
  const r = model.rounds[round];
  const aa = spec?.aa ?? null;
  const b = start.bench;
  const count = rows.length;
  const pickedRepo = kings.find((k) => k.name === picked)?.hf_repo ?? r.teacher;
  const dotModels = {
    teacher: { label: "Original", repo: r.teacher },
    genesis: { label: r.versus, repo: r.versusRepo },
    king: { label: picked ? `King ${numeral(picked)}` : "King", repo: pickedRepo },
  };
  // the cards name the models under their bars, so they need no key: each by the name on its Hugging Face page
  // (Qwen3.8-27B, Bonsai 2, Ingot-XLIX) with its precision under it, the ternary quant by its name
  const size = /(\d+B)/.exec(r.teacher)?.[1] ?? "";
  const original = r.teacher.split("/").pop()?.split(`-${size}`)[0];
  const precision = (name: string) => {
    const tag = name.split(`${size}-`)[1] ?? "Q2";
    return tag === "Q2" ? "Ternary" : tag;
  };
  const barModels = {
    teacher: { label: original ?? "Original", tail: original ? `-${size}` : undefined, sub: "BF16", repo: r.teacher },
    genesis: {
      label: r.versus.replace(` ${size}`, ""),
      sub: precision(spec?.genesisRun.replace(/-g2$/, "") ?? ""),
      repo: r.versusRepo,
    },
    king: {
      label: picked ? numeral(picked) : "King",
      lead: picked ? "Ingot-" : undefined,
      sub: picked ? precision(picked) : undefined,
      repo: pickedRepo,
    },
  };

  const caption = (
    <>
      {fill(b.caption, { count: COUNT[count] ?? count })}{" "}
      <a className="link" href={b.methodHref}>
        {b.method}
      </a>
      {aa ? (
        <>
          <br />
          {b.aa}{" "}
          <a className="link" href={aa.url} target="_blank" rel="noopener">
            {b.aaLink}
          </a>
        </>
      ) : null}
    </>
  );
  const tools = (
    <>
      {bars ? null : (
        <span className="key">
          <span>
            <i className="kt" />
            Original
          </span>
          <span>
            <i className="kg" />
            {r.versus}
          </span>
          <span>
            <i className="kk" />
            King
          </span>
        </span>
      )}
      {options.length ? (
        <KingPicker
          options={options.map(({ king: k, aa: estimate, done, total, extra }) => ({
            name: k.name,
            label: `King ${numeral(k.name)}`,
            aa: estimate,
            note:
              done < total
                ? fill(b.picker.done, { done, total })
                : [
                    k.name === recommended?.name ? b.picker.recommended : null,
                    extra ? fill(b.picker.extra, { n: extra }) : null,
                  ]
                    .filter(Boolean)
                    .join(" · ") || undefined,
          }))}
          value={picked}
          onChange={setPick}
          top={aa?.teacher ?? null}
        />
      ) : null}
    </>
  );
  const body = (
    <>
      {bench.data ? (
        bars ? (
          <BenchBars rows={rows} models={barModels} />
        ) : (
          <BenchDots rows={rows} versus={r.versus} king={picked ? numeral(picked) : "King"} models={dotModels} />
        )
      ) : (
        <Loading height={542} phone={537} />
      )}
    </>
  );
  if (section)
    return (
      <Section compact id={section.id} meta={section.meta} info={caption} tools={tools}>
        <div className="bench-sec-body">{body}</div>
        {section.after}
      </Section>
    );
  return (
    <Figure panel={!bars} label={b.fig} caption={caption} tools={tools}>
      {body}
    </Figure>
  );
}
