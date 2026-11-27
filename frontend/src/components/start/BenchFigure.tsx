import { useState } from "react";
import model from "../../content/model.json";
import start from "../../content/start.json";
import { useBenchRows } from "../../hooks/useBenchRows";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { numeral } from "../../lib/kings";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";
import { BenchDots } from "../charts/BenchDots";
import { Figure } from "../ui/Figure";
import { Loading } from "../ui/Loading";
import { KingPicker } from "./KingPicker";

// the rounds with a benchmark suite
export type BenchRound = "q2" | "q2_9b";
export const BENCH_ROUNDS: BenchRound[] = ["q2", "q2_9b"];
export const isBenchRound = (q: Quant): q is BenchRound => (BENCH_ROUNDS as Quant[]).includes(q);

const COUNT = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];

// a round's benchmark scores: the original, genesis and a king to pick, on one scale per benchmark
export function BenchFigure({ round }: { round: BenchRound }) {
  const { noise } = useFeed();
  const { kings, runs, recommended, spec } = useModel(round);
  const [pick, setPick] = useState<string | null>(null);
  const picked = pick ?? recommended?.name ?? null;
  const { options, rows } = useBenchRows(runs, kings, picked, noise.data ?? {}, spec);
  const r = model.rounds[round];
  const aa = spec?.aa ?? null;
  const b = start.bench;
  const count = spec?.benchmarks.length ?? 0;
  const pickedRepo = kings.find((k) => k.name === picked)?.hf_repo ?? r.teacher;
  const dotModels = {
    teacher: { label: "Original", repo: r.teacher },
    genesis: { label: r.versus, repo: r.versusRepo },
    king: { label: picked ? `King ${numeral(picked)}` : "King", repo: pickedRepo },
  };

  return (
    <Figure
      label={b.fig}
      caption={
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
      }
      tools={
        <>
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
          {options.length ? (
            <KingPicker
              options={options.map(({ king: k, aa: estimate, done, total }) => ({
                name: k.name,
                label: `King ${numeral(k.name)}`,
                aa: estimate,
                note:
                  done < total
                    ? fill(b.picker.done, { done, total })
                    : k.name === recommended?.name
                      ? b.picker.recommended
                      : undefined,
              }))}
              value={picked}
              onChange={setPick}
              top={aa?.teacher ?? null}
            />
          ) : null}
        </>
      }
    >
      {runs.length ? (
        <BenchDots rows={rows} versus={r.versus} king={picked ? numeral(picked) : "King"} models={dotModels} />
      ) : (
        <Loading height={380} />
      )}
    </Figure>
  );
}
