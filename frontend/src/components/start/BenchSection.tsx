import { useState } from "react";
import model from "../../content/model.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { numeral } from "../../lib/kings";
import { fill } from "../../lib/text";
import { DistanceLine } from "../charts/DistanceLine";
import { Section } from "../shell/Section";
import { Figure } from "../ui/Figure";
import { Loading } from "../ui/Loading";
import { Seg } from "../ui/Seg";
import { BENCH_ROUNDS, BenchFigure, type BenchRound } from "./BenchFigure";
import { meta } from "./meta";

// the two figures that compare the king with the original and with the usual quantizations, per model size
export function BenchSection() {
  const { ladder: ladder27b, ladder9b } = useFeed();
  const [round, setRound] = useState<BenchRound>("q2");
  // the figures stay on the round they were measured in: its last king, not the live round's
  const { king } = useModel(round);
  const r = model.rounds[round];
  const ladder = round === "q2_9b" ? ladder9b : ladder27b;
  const b = start.bench;

  return (
    <Section
      id="benchmarks"
      meta={meta("benchmarks")}
      headline={
        <Seg
          label={b.round}
          value={round}
          onChange={setRound}
          options={BENCH_ROUNDS.map((q) => ({ value: q, label: model.rounds[q].short }))}
        />
      }
    >
      {ladder.data ? (
        <Figure label={b.figDistance} caption={fill(b.captionDistance, { measured: ladder.data.measured_on })}>
          <DistanceLine
            ladder={ladder.data}
            king={king}
            kingLabel={king ? `King ${numeral(king.name)}` : "King"}
            gb={r.gb}
            teacherRepo={r.teacher}
            originalGb={r.originalGb}
          />
        </Figure>
      ) : (
        <Loading height={160} />
      )}

      <BenchFigure key={round} round={round} />
    </Section>
  );
}
