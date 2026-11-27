import model from "../../content/model.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useModel } from "../../hooks/useModel";
import { numeral } from "../../lib/kings";
import { closerThan, ladderMarks } from "../../lib/ladder";
import { fill } from "../../lib/text";
import { Section } from "../shell/Section";
import { CountUp } from "../ui/CountUp";
import { Stats, type Stat } from "../ui/Stats";
import { meta } from "./meta";

const versus = model.rounds.q2.versus;
const r = start.results;

// three results side by side, counting up as they come into view: the live round's two from the feed (in brass)
// and the closed round's one from its recap (in silver); the benchmarks have their own section below
export function ResultsSection() {
  const { ladder } = useFeed();
  // the summary stays on the two rounds it sums up: the 1.75-bit round's last king, the 8-bit round's recap
  const { recommended, aaOf, king } = useModel("q2");
  const small = model.sizes.at(-1)!;
  const marks = ladder.data ? ladderMarks(ladder.data, king, "", small.gb) : null;
  const closer = ladder.data && marks ? closerThan(ladder.data, versus, marks.kl) : null;
  const aa = recommended ? aaOf(recommended.name) : null;

  const items: Stat[] = [
    {
      className: "live",
      label: fill(r.q2.closer.label, { versus }),
      value: <CountUp value={closer} prefix={marks?.estimated ? "≈" : ""} suffix="%" />,
      note: fill(r.q2.closer.note, { king: king ? numeral(king.name) : "—" }),
    },
    {
      className: "live",
      label: r.q2.aa.label,
      value: <CountUp value={aa ? aa.aa : null} prefix="≈" />,
      note: (
        <a className="link" href={r.q2.aa.href}>
          {fill(r.q2.aa.note, { king: recommended && aa ? numeral(recommended.name) : "—", teacher: model.bench.q2.aa.teacher })}
        </a>
      ),
    },
    {
      className: "closed",
      label: r.fp8.main.label,
      value: <CountUp value={r.fp8.main.value} suffix={r.fp8.main.unit} />,
      note: r.fp8.main.note,
    },
  ];

  return (
    <Section id="results" meta={meta("results")}>
      <div className="results">
        <p className="results-key label">
          <span className="live">{r.q2.label}</span>
          <span className="closed">{r.fp8.label}</span>
        </p>
        <Stats items={items} className="trio" />
        <p className="results-source">
          {r.fp8.source}{" "}
          <a className="link nowrap" href={r.fp8.href} target="_blank" rel="noopener">
            {r.fp8.link} →
          </a>
        </p>
      </div>
    </Section>
  );
}
