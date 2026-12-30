import { Fragment, useMemo, useState } from "react";
import model from "../../content/model.json";
import page from "../../content/page.json";
import start from "../../content/start.json";
import { useBenchRows } from "../../hooks/useBenchRows";
import { useFeed } from "../../hooks/useFeed";
import { useHashScroll } from "../../hooks/useHashScroll";
import { useModel } from "../../hooks/useModel";
import { useRound } from "../../hooks/useRound";
import { useTeacherHeads } from "../../hooks/useTeacherClock";
import { defaultRelease, releasesFor } from "../../lib/releases";
import { hubUrl } from "../../lib/format";
import { rotationOf } from "../../lib/teacher";
import type { Quant } from "../../types/feed";
import { OriginalSchedule } from "../sections/OriginalSection";
import { BenchSection } from "./BenchSection";
import { DistanceSection, QuantSection } from "./DistanceSection";
import { ReleasePicker } from "./ReleasePicker";
import { Hero } from "./Hero";
import { RoundSwitch } from "./RoundSwitch";
import { RunIt } from "./RunIt";

const h = start.hero;

function ModelOverview({ round }: { round: Quant }) {
  const { state, bench, heldout, ladders } = useFeed();
  const { runs, benchKings, spec } = useModel(round);
  const heads = useTeacherHeads(round);
  const [picked, setPicked] = useState<number | null>(null);
  const ladder = ladders.data?.[round];
  const releases = useMemo(
    () => releasesFor(benchKings, runs, spec, heldout.data, ladder),
    [benchKings, runs, spec, heldout.data, ladder],
  );
  const selected = releases.find((r) => r.king.id === picked) ?? defaultRelease(releases);
  const king = selected?.king ?? null;
  // the original in force when the release was crowned, or now while there is none
  const head = heads?.filter((v) => v.from <= (king ? Date.parse(king.crowned_at) : Date.now())).at(-1);
  const teacher = hubUrl(model.rounds[round].teacher);
  const original = head ? `${teacher}/tree/${head.revision}` : teacher;
  // Until the schedule identifies this release's original, leave its reference scores pending.
  const matched = spec?.teacherPrefix
    ? { ...spec, teacherRun: head ? spec.teacherPrefix + head.run : "" }
    : spec;
  const latest = releases[0];
  // Before the first king the starting file stands in for it.
  const starting = state.data && !latest ? spec?.genesisRun : null;
  const rows = useBenchRows(runs, king?.name ?? starting ?? null, matched, king?.crowned_at ?? null);
  return (
    <>
      <Hero round={round} king={latest?.king ?? null} />
      {(state.error && state.data || bench.error && bench.data) && <p role="status">{h.stale}</p>}
      {king && selected && (
        <Fragment key={king.id}>
          <BenchSection
            rows={rows} king={king} original={original} head={head?.name} waitingForHead={!!spec?.teacherPrefix && !head}
            picker={<ReleasePicker releases={releases} selected={selected} onPick={setPicked} />}
          />
          <DistanceSection round={round} releases={releases} selected={latest} />
          <QuantSection round={round} king={latest.king} />
          <RunIt round={round} king={latest.king} />
        </Fragment>
      )}
      {starting && rows.some((r) => r.teacher != null || r.king != null) && (
        <BenchSection rows={rows} king={{ name: starting, hf_repo: model.rounds[round].versusRepo, starting: true }} original={original} head={head?.name} />
      )}
      {state.data && !latest && <QuantSection round={round} king={null} />}
      {state.data && rotationOf(round) && (
        <section className="comparison" id="original" aria-labelledby="original-title">
          <div className="comparison-head">
            <h2 id="original-title">{page.original.title}</h2>
          </div>
          <OriginalSchedule round={round} />
        </section>
      )}
    </>
  );
}

export function StartPage() {
  const { round } = useRound();
  const { state, bench } = useFeed();
  useHashScroll(state.data != null && bench.data != null);
  return (
    <main id="main" className="start">
      <RoundSwitch />
      <ModelOverview key={round} round={round} />
    </main>
  );
}
