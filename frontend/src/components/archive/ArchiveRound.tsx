import model from "../../content/model.json";
import page from "../../content/page.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useKingRows } from "../../hooks/useKingRows";
import { useNow } from "../../hooks/useNow";
import { day, hubUrl, pct, stamp } from "../../lib/format";
import { baselineOf, numeral } from "../../lib/kings";
import { calendarDays, evaluatedIn, type ClosedRound } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { LineageChart } from "../charts/LineageChart";
import { Section } from "../shell/Section";
import { KingsTable } from "../sections/KingsTable";
import { KingIngot } from "../start/KingIngot";
import { Stats, type Stat } from "../ui/Stats";

const a = page.archive;
const meta = (id: string) => a.sections.find((s) => s.id === id)!;
// what a round's recap measured against its own baseline, where the content has one
const RECAPS = start.results as unknown as Record<
  string,
  { main?: { label: string; value: number; unit: string; note: string }; href?: string; link?: string }
>;

// one closed round: how it ended, its kings as a silver bar, its lineage and its kings
export function ArchiveRound({ closed }: { closed: ClosedRound }) {
  const now = useNow();
  const { state } = useFeed();
  const feed = state.data!;
  const q = closed.quant;
  const { kings, rows, king, chapters, standing } = useKingRows(q);
  const recap = RECAPS[q];
  const first = kings[0];

  const items: Stat[] = king
    ? [
        {
          label: a.stats.king,
          value: (
            <a className="ink stat-link" href={hubUrl(king.hf_repo)} target="_blank" rel="noopener" title={`${king.name} on Hugging Face`}>
              {numeral(king.name, q)}
            </a>
          ),
          note: fill(a.stats.kingNote, { uid: king.uid ?? "?", date: stamp(king.crowned_at) }),
        },
        ...(first
          ? [
              {
                label: a.stats.lasted,
                value: fill(a.stats.lastedValue, { days: calendarDays(first.crowned_at, closed.closed) }),
                note: fill(a.stats.lastedNote, { from: day(Date.parse(first.crowned_at)), to: day(Date.parse(closed.closed)) }),
              },
            ]
          : []),
        { label: a.stats.count, value: rows.length, note: fill(a.stats.countNote, { n: evaluatedIn(feed.kings, feed.losers, q) }) },
        { label: fill(a.stats.gain, { genesis: baselineOf(q) }), value: pct(standing?.gain ?? king.gain), note: page.gain.note },
        ...(recap?.main
          ? [
              {
                className: "closed",
                label: recap.main.label,
                value: `${recap.main.value}${recap.main.unit}`,
                note: recap.href ? (
                  <a className="link" href={recap.href} target="_blank" rel="noopener">
                    {recap.link}
                  </a>
                ) : (
                  recap.main.note
                ),
              },
            ]
          : []),
      ]
    : [];

  return (
    <>
      <Section
        id="round"
        meta={{ ...meta("round"), title: fill(a.round, { label: model.rounds[q].label }) }}
        headline={
          <>
            <p className="round-closed">
              <span className="round-pop-tag">{a.closed}</span>
              <span>{fill(a.closedNote, { date: day(Date.parse(closed.closed)) })}</span>
              <a className="link" href={page.links.dashboard}>
                {a.toLive}
              </a>
            </p>
            <Stats items={items} />
          </>
        }
      />
      <Section id="bar" meta={meta("bar")}>
        <KingIngot kings={feed.kings} margin={0} round={q} datasets={feed.datasets} />
      </Section>
      <Section id="lineage-sec" meta={meta("lineage-sec")}>
        <LineageChart kings={kings} losers={feed.losers} now={now} open={false} chapters={chapters} />
      </Section>
      <Section id="kings-sec" meta={meta("kings-sec")}>
        <KingsTable
          rows={rows}
          netuid={feed.netuid}
          now={now}
          reigning={king?.name ?? null}
          crown={a.final}
          recommended={null}
          versus={model.rounds[q].versus}
          chapters={chapters}
          top={Math.max(1, ...rows.map((r) => r.gain))}
        />
      </Section>
    </>
  );
}
