import { useMemo } from "react";
import model from "../../content/model.json";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useHashScroll } from "../../hooks/useHashScroll";
import { datasetWords } from "../../lib/datasets";
import { closedChapters, closedRounds } from "../../lib/rounds";
import { fill } from "../../lib/text";
import type { Quant } from "../../types/feed";
import { SectionIndex } from "../shell/SectionIndex";
import type { SectionMeta } from "../shell/Section";
import { Loading } from "../ui/Loading";
import { ArchiveChapter } from "./ArchiveChapter";
import { ArchiveRound } from "./ArchiveRound";

const a = page.archive;
const SECTIONS: SectionMeta[] = a.sections;
const labelOf = (q: Quant) => model.rounds[q]?.label ?? q;

// one closed round (/archive/fp8) or one closed dataset chapter of a live round, picked in the header's round menu;
// the bare /archive shows the newest closed round
export function ArchivePage({ round }: { round: string | null }) {
  const { state } = useFeed();
  const feed = state.data;
  const rounds = useMemo(() => (feed ? closedRounds(feed.kings) : []), [feed]);
  // a closed chapter of a round that goes on has an address of its own (/archive/27b-v7)
  const chapter = useMemo(() => (feed ? (closedChapters(feed).find((c) => c.slug === round) ?? null) : null), [feed, round]);
  const picked = rounds.find((r) => r.quant === round) ?? rounds[0] ?? null;
  useHashScroll(feed != null);
  if (feed && chapter)
    return (
      <div className="shell">
        <SectionIndex
          items={SECTIONS.filter((s) => s.id !== "bar")}
          note={`${fill(page.dataset.chapter, { label: labelOf(chapter.quant), dataset: datasetWords(chapter.dataset) })} · ${a.note}`}
        />
        <main id="main">
          <ArchiveChapter closed={chapter} />
        </main>
      </div>
    );

  return (
    <div className="shell">
      <SectionIndex items={SECTIONS} note={picked ? `${fill(a.round, { label: labelOf(picked.quant) })} · ${a.note}` : null} />
      <main id="main">
        {!feed ? <Loading height={340} /> : picked ? <ArchiveRound closed={picked} /> : <p className="chart-empty">{a.none}</p>}
      </main>
    </div>
  );
}
