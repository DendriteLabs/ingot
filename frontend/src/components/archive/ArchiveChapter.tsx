import model from "../../content/model.json";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useKingRows } from "../../hooks/useKingRows";
import { useNow } from "../../hooks/useNow";
import { datasetWords } from "../../lib/datasets";
import { day, hubUrl, pct, stamp } from "../../lib/format";
import { baselineOf, numeral } from "../../lib/kings";
import { roundSlug, type ClosedChapter } from "../../lib/rounds";
import { fill } from "../../lib/text";
import { LineageChart } from "../charts/LineageChart";
import { Section } from "../shell/Section";
import { KingsTable } from "../sections/KingsTable";
import { Stats, type Stat } from "../ui/Stats";

const a = page.archive;
const D = page.dataset;
const meta = (id: string) => a.sections.find((s) => s.id === id)!;

// a closed chapter of a round that goes on: its kings on the dataset they were crowned on, as the lineage and the
// table stood when the next dataset took over. Its figures are on its own samples
export function ArchiveChapter({ closed }: { closed: ClosedChapter }) {
  const now = useNow();
  const { state } = useFeed();
  const feed = state.data!;
  const q = closed.quant;
  const { kings, rows, chapters } = useKingRows(q);
  const own = rows.filter((r) => r.chapter <= closed.chapter);
  const king = own.at(-1) ?? null;
  const words = datasetWords(closed.dataset);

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
        { label: a.stats.count, value: closed.kings, note: closed.from ? fill(a.stats.lastedNote, { from: day(Date.parse(closed.from)), to: day(Date.parse(closed.closed)) }) : undefined },
        { label: fill(D.chapterGain, { genesis: baselineOf(q), dataset: words }), value: closed.gain != null ? pct(closed.gain) : "—", note: page.gain.note },
      ]
    : [];

  return (
    <>
      <Section
        id="round"
        meta={{ ...meta("round"), title: fill(D.chapter, { label: model.rounds[q].label, dataset: words }) }}
        headline={
          <>
            <p className="round-closed">
              <span className="round-pop-tag">{a.closed}</span>
              <span>{fill(D.chapterClosed, { date: day(Date.parse(closed.closed)), next: datasetWords(closed.next), dataset: words })}</span>
              <a className="link" href={`${page.links.dashboard}?round=${roundSlug(q)}`}>
                {a.toLive}
              </a>
            </p>
            <Stats items={items} />
          </>
        }
      />
      <Section id="lineage-sec" meta={meta("lineage-sec")}>
        <LineageChart kings={kings} losers={feed.losers} now={now} open={false} chapters={chapters} only={closed.chapter} />
      </Section>
      <Section id="kings-sec" meta={meta("kings-sec")}>
        <KingsTable
          rows={own}
          netuid={feed.netuid}
          now={now}
          reigning={king?.name ?? null}
          crown={a.final}
          recommended={null}
          versus={model.rounds[q].versus}
          top={Math.max(1, ...own.map((r) => r.gain))}
        />
      </Section>
    </>
  );
}
