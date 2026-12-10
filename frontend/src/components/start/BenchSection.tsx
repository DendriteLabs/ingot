import model from "../../content/model.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { useRound } from "../../hooks/useRound";
import { numeral } from "../../lib/kings";
import { roundModel } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { DistanceLine } from "../charts/DistanceLine";
import { Section } from "../shell/Section";
import { Figure } from "../ui/Figure";
import { Loading } from "../ui/Loading";
import { BenchFigure, isBenchRound } from "./BenchFigure";
import { meta } from "./meta";

type RoundSpec = { teacher: string; gb?: number; originalGb?: number };

// the two figures that compare the picked competition's king with the original and with the usual quantizations; a
// competition without a benchmark suite says so
export function BenchSection() {
  const { ladders } = useFeed();
  const { round } = useRound();
  const { king } = useModel(round);
  const r = model.rounds[round] as RoundSpec;
  const b = start.bench;
  if (!isBenchRound(round))
    return (
      <Section compact id="benchmarks" meta={meta("benchmarks")}>
        <p className="sec-none">{fill(b.none, { model: roundModel(round) })}</p>
      </Section>
    );
  const ladder = ladders.data?.[round] ?? null;

  // the scores first, under the section's own head; the distance line, where the competition has one, after them
  const distance = ladder ? (
    <Figure
      className="fig-plain"
      label={b.figDistance}
      caption={fill(b.captionDistance, { measured: ladder.measured_on })}
    >
      <DistanceLine
        key={round}
        ladder={ladder}
        king={king}
        kingLabel={king ? `King ${numeral(king.name)}` : "King"}
        gb={r.gb ?? 0}
        teacherRepo={r.teacher}
        originalGb={r.originalGb ?? 1}
      />
    </Figure>
  ) : ladders.data ? null : (
    <Loading height={268} phone={471} />
  );
  return (
    <BenchFigure
      key={round}
      round={round}
      bars
      section={{ id: "benchmarks", meta: meta("benchmarks"), after: distance }}
    />
  );
}
