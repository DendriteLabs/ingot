import model from "../../content/model.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { useRound } from "../../hooks/useRound";
import { numeral } from "../../lib/kings";
import { closerThan, ladderMarks, measuredKing } from "../../lib/ladder";
import { roundLabel, roundModel, roundTitle } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { Section } from "../shell/Section";
import { CountUp } from "../ui/CountUp";
import { Stats, type Stat } from "../ui/Stats";
import { meta } from "./meta";

const r = start.results;
type RoundSpec = { versus: string; family: string; gb?: number };

// the picked competition's results side by side, counting up as they come into view: its king against the baseline
// on the held-out steps and its estimated index, from the feed (in brass), and, for the model family that had one,
// the closed round's result from its recap (in silver). A figure names the king it was measured on; one the
// competition has no measurement for says so
export function ResultsSection() {
  const { ladders } = useFeed();
  const { round } = useRound();
  const { recommended, aaOf, king, spec: suite } = useModel(round);
  const spec = model.rounds[round] as RoundSpec;
  const name = roundModel(round);
  // a round has a distance line when the content names its file
  const measured = (model.rounds[round] as { ladder?: string }).ladder != null;
  const ladder = ladders.data?.[round] ?? null;
  const marks = ladder ? ladderMarks(ladder, king, "", spec.gb ?? 0) : null;
  const closer = ladder && marks ? closerThan(ladder, spec.versus, marks.kl) : null;
  const from = ladder && marks?.estimated ? measuredKing(ladder) : null;
  const aa = recommended && suite?.aa ? aaOf(recommended.name) : null;
  const recap = r.fp8.family === spec.family ? r.fp8 : null;
  const k = king ? numeral(king.name) : "—";

  const items: Stat[] = [
    {
      className: measured ? "live" : "live none",
      label: fill(r.round.closer.label, { versus: spec.versus }),
      value: <CountUp value={closer} prefix={marks?.estimated ? "≈" : ""} suffix="%" />,
      note:
        !measured
          ? fill(r.round.closer.none, { model: name })
          : from
            ? fill(r.round.closer.noteEstimated, { king: k, measured: numeral(from) })
            : fill(r.round.closer.note, { king: k }),
    },
    {
      className: suite?.aa ? "live" : "live none",
      label: r.round.aa.label,
      value: suite?.aa ? <CountUp value={aa ? aa.aa : null} prefix="≈" /> : "—",
      note: suite?.aa ? (
        <a className="link" href={r.round.aa.href}>
          {recommended && aa
            ? fill(r.round.aa.note, { king: numeral(recommended.name), teacher: suite.aa.teacher })
            : fill(r.round.aa.waiting, { teacher: suite.aa.teacher })}
        </a>
      ) : (
        fill(r.round.aa.none, { model: name })
      ),
    },
    ...(recap
      ? [
          {
            className: "closed",
            label: recap.main.label,
            value: <CountUp value={recap.main.value} suffix={recap.main.unit} />,
            note: recap.main.note,
          },
        ]
      : []),
  ];

  return (
    <Section compact id="results" meta={meta("results")} tag={roundTitle(round)}>
      <div className="results">
        <p className="results-key label">
          <span className="live">{fill(r.round.label, { label: roundLabel(round) })}</span>
          {recap ? <span className="closed">{recap.label}</span> : null}
        </p>
        <Stats items={items} className={`trio n${items.length}`} />
        {recap ? (
          <p className="results-source">
            {recap.source}{" "}
            <a className="link nowrap" href={recap.href} target="_blank" rel="noopener">
              {recap.link} →
            </a>
          </p>
        ) : null}
      </div>
    </Section>
  );
}
