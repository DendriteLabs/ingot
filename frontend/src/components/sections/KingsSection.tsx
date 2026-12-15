import model from "../../content/model.json";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useKingRows } from "../../hooks/useKingRows";
import { useNow } from "../../hooks/useNow";
import { useRound } from "../../hooks/useRound";
import { competitionOf, roundFacts } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { DistanceLine } from "../charts/DistanceLine";
import { LineageChart } from "../charts/LineageChart";
import { Section } from "../shell/Section";
import { Figure } from "../ui/Figure";
import { Loading } from "../ui/Loading";
import { BenchFigure, isBenchRound } from "../start/BenchFigure";
import { EarningSlots } from "./EarningSlots";
import { KingList } from "./KingList";
import { RegistrationChart } from "../charts/RegistrationChart";

export function KingsSection({ n }: { n?: string }) {
  const now = useNow();
  const { ladders } = useFeed();
  // the competition picked over the dashboard; closed rounds are in the archive
  const { round } = useRound();
  const { feed, kings, king, chapters } = useKingRows(round);
  const spec = model.rounds[round];
  const facts = feed ? roundFacts(feed, round) : null;
  const ladder = ladders.data?.[round] ?? null;

  return (
    <Section compact id="kings" n={n}>
      {feed ? (
        <>
          <div className="kings-board">
            <LineageChart
              key={`lineage-${round}`}
              kings={kings}
              losers={feed.losers}
              now={now}
              open
              chapters={chapters}
              plain
            />
            <KingList
              kings={kings}
              round={round}
              chapter={Math.max(0, chapters.length - 1)}
              start={(1 - (chapters.at(-1)?.base?.rel ?? 1)) * 100}
              genesisRepo={competitionOf(feed, round)?.genesis ?? null}
              now={now}
            />
          </div>

          {ladder && facts ? (
            <Figure
              className="fig-plain"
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

          {isBenchRound(round) ? <BenchFigure key={`bench-${round}`} round={round} bars /> : null}

          <div className="earn-row">
            <EarningSlots feed={feed} round={round} now={now} />
            <RegistrationChart points={feed.registration} />
          </div>
        </>
      ) : (
        <Loading height={300} />
      )}
    </Section>
  );
}
