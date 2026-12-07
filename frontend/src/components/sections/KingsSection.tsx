import { useMemo } from "react";
import model from "../../content/model.json";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useKingRows } from "../../hooks/useKingRows";
import { useNow } from "../../hooks/useNow";
import { kingName } from "../../lib/kings";
import { useRound } from "../../hooks/useRound";
import { datasetWords } from "../../lib/datasets";
import { closedChapters, roundFacts } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { DistanceLine } from "../charts/DistanceLine";
import { LineageChart } from "../charts/LineageChart";
import { Section } from "../shell/Section";
import { DomainBars } from "../charts/DomainBars";
import { Figure } from "../ui/Figure";
import { useEvalDoc } from "../../hooks/useEvalDoc";
import { byDomain } from "../../lib/evalDoc";
import { Loading } from "../ui/Loading";
import { BenchFigure, isBenchRound } from "../start/BenchFigure";
import { EarningSlots } from "./EarningSlots";

export function KingsSection() {
  const now = useNow();
  const { ladders } = useFeed();
  // the competition picked over the dashboard; closed rounds are in the archive
  const { round } = useRound();
  const { feed, kings, king, chapters, dataset } = useKingRows(round);
  const spec = model.rounds[round];
  const facts = feed ? roundFacts(feed, round) : null;
  // the chapter before the one the chart shows, which is in the archive
  const earlier = feed ? (closedChapters(feed).find((c) => c.quant === round) ?? null) : null;
  const ladder = ladders.data?.[round] ?? null;
  const coronation = useEvalDoc(king?.eval_id ?? null);
  const domains = useMemo(() => (coronation.doc ? byDomain(coronation.doc.samples) : []), [coronation.doc]);

  return (
    <Section id="kings">
      {feed ? (
        <>
          <LineageChart
            key={`lineage-${round}`}
            kings={kings}
            losers={feed.losers}
            now={now}
            open
            chapters={chapters}
            margin={facts?.margin ?? null}
            named={dataset != null}
            below={
              earlier ? (
                <a className="link" href={`/archive/${earlier.slug}`}>
                  {fill(page.dataset.earlier, { dataset: datasetWords(earlier.dataset) })}
                </a>
              ) : null
            }
          />

          {ladder && facts ? (
            <Figure
              label={page.kings.figDistance}
              caption={fill(page.kings.captionDistance, { teacher: facts.teacher.split("/").pop() ?? facts.teacher })}
            >
              <DistanceLine
                ladder={ladder}
                king={king ?? null}
                kingLabel={king ? king.name : ""}
                gb={"gb" in spec ? spec.gb : 0}
                teacherRepo={facts.teacher}
                originalGb={"originalGb" in spec ? spec.originalGb : 1}
              />
            </Figure>
          ) : null}

          {isBenchRound(round) ? <BenchFigure key={`bench-${round}`} round={round} /> : null}

          {king && coronation.doc && domains.length ? (
            <Figure
              label={page.kings.figDomains}
              caption={
                <>
                  {fill(page.kings.captionDomains, { king: king.name })}{" "}
                  <a className="link" href={`${page.links.evalPage}${king.eval_id}`}>
                    Open eval {king.eval_id}
                  </a>
                </>
              }
            >
              <DomainBars rows={domains} king={kingName(coronation.doc.king, round)} challenger={king.name} challengerWon />
            </Figure>
          ) : null}

          <EarningSlots feed={feed} round={round} now={now} />
        </>
      ) : (
        <Loading height={300} />
      )}
    </Section>
  );
}
