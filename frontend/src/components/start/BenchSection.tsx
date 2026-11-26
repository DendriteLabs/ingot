import { useState } from "react";
import model from "../../content/model.json";
import start from "../../content/start.json";
import { useBenchRows } from "../../hooks/useBenchRows";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { numeral } from "../../lib/kings";
import { fill } from "../../lib/text";
import { BenchDots } from "../charts/BenchDots";
import { DistanceLine } from "../charts/DistanceLine";
import { Section } from "../shell/Section";
import { Figure } from "../ui/Figure";
import { Loading } from "../ui/Loading";
import { KingPicker } from "./KingPicker";
import { meta } from "./meta";

const versus = model.rounds.q2.versus;

// the two figures that compare the king with the original and with the usual quantizations
export function BenchSection() {
  const { noise, ladder, state } = useFeed();
  // the figures stay on the round they were measured in: its last king, not the live round's
  const { kings, runs, recommended, king } = useModel("q2");
  const [pick, setPick] = useState<string | null>(null);
  const picked = pick ?? recommended?.name ?? null;
  const { options, rows } = useBenchRows(runs, kings, picked, noise.data ?? {});
  const size = model.sizes.at(-1)!;
  const b = start.bench;
  const teacherRepo = state.data?.teacher ?? "Qwen/Qwen3.8-27B";
  const pickedRepo = kings.find((k) => k.name === picked)?.hf_repo ?? teacherRepo;
  const dotModels = {
    teacher: { label: "Original", repo: teacherRepo },
    genesis: { label: versus, repo: model.rounds.q2.versusRepo },
    king: { label: picked ? `King ${numeral(picked)}` : "King", repo: pickedRepo },
  };

  return (
    <Section id="benchmarks" meta={meta("benchmarks")}>
      {ladder.data ? (
        <Figure label={b.figDistance} caption={fill(b.captionDistance, { measured: ladder.data.measured_on })}>
          <DistanceLine
            ladder={ladder.data}
            king={king}
            kingLabel={king ? `King ${numeral(king.name)}` : "King"}
            gb={size.gb}
            teacherRepo={teacherRepo}
            originalGb={model.sizes[0].gb}
          />
        </Figure>
      ) : (
        <Loading height={160} />
      )}

      <Figure
        label={b.fig}
        caption={
          <>
            {b.caption}{" "}
            <a className="link" href={b.methodHref}>
              {b.method}
            </a>
            <br />
            {b.aa}{" "}
            <a className="link" href={model.aa.url} target="_blank" rel="noopener">
              {b.aaLink}
            </a>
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
                {versus}
              </span>
              <span>
                <i className="kk" />
                King
              </span>
            </span>
            {options.length ? (
              <KingPicker
                options={options.map(({ king: k, aa }) => ({
                  name: k.name,
                  label: `King ${numeral(k.name)}`,
                  aa,
                  note: k.name === recommended?.name ? b.picker.recommended : undefined,
                }))}
                value={picked}
                onChange={setPick}
                top={model.aa.teacher}
              />
            ) : null}
          </>
        }
      >
        {runs.length ? (
          <BenchDots rows={rows} versus={versus} king={picked ? numeral(picked) : "King"} models={dotModels} />
        ) : (
          <Loading height={380} />
        )}
      </Figure>
    </Section>
  );
}
