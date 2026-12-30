import { useState } from "react";
import model from "../../content/model.json";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { kl } from "../../lib/format";
import { resultOf, workOf } from "../../lib/heldout";
import { numeral, roundOf } from "../../lib/kings";
import type { Release } from "../../lib/releases";
import type { King, Quant } from "../../types/feed";
import { DistanceLine } from "../charts/DistanceLine";
import { QuantChart } from "../charts/QuantChart";
import { ReleaseChart } from "../charts/ReleaseChart";
import { Seg, type SegOption } from "../ui/Seg";

type View = "progress" | "held" | "formats";

export function DistanceSection({ round, releases, selected }: {
  round: Quant;
  releases: Release[];
  selected: Release;
}) {
  const { ladders, heldout, state } = useFeed();
  const [picked, setPicked] = useState<View | null>(null);
  const r = model.rounds[round];
  if (!("originalGb" in r)) return null;
  const { king, heldKL, duelKL } = selected;
  const ladder = ladders.data?.[round];
  const options: SegOption<View>[] = [];
  // held-out KL is the measure where a round has it; the chained duel margins stand in where it has none
  const held = releases.some((release) => release.heldKL != null);
  if (held) options.push({ value: "held", label: "Held-out KL" });
  else if (releases.length > 1) options.push({ value: "progress", label: "Progress" });
  // a round with the chart of other quantizations shows it in its own section (QuantSection)
  if (ladder && !ladder.quants) options.push({ value: "formats", label: "Other formats" });
  // the progress across releases opens first, where there is more than one release to show
  const opening = options.find((o) => o.value === "progress") ?? options[0];
  const view = options.find((o) => o.value === picked)?.value ?? opening?.value;
  const first = numeral(releases[releases.length - 1].king.name);
  // the file the round began with, as the chart's first point: on the held-out steps where the round is
  // measured there, else at the KL it had in the duel its first king won (a lone king's own duel)
  const genesis = state.data?.kings.filter((k) => roundOf(k) === round && k.submission_id == null).at(-1);
  const opener = releases[releases.length - 1].king;
  const startKL = held
    ? (genesis && heldout.data ? resultOf(heldout.data, genesis)?.kl : null)
    : releases.length === 1 ? opener.duel_king : null;
  const start = genesis?.hf_repo && startKL != null ? { label: "Start", repo: genesis.hf_repo, value: startKL } : null;
  return (
    <section className="comparison distance" id="distance" aria-labelledby="distance-title">
      <div className="comparison-head">
        <h2 id="distance-title">Distance to the original</h2>
        {options.length > 1 && <Seg label="KL comparison" options={options} value={view} onChange={setPicked} />}
      </div>
      {view === "progress" ? (
        <p>Lower KL means closer predictions. Cumulative drop on eval samples since Ingot {first}.</p>
      ) : view ? (
        <p>Lower KL means closer predictions. Measured on held-out tasks.</p>
      ) : (
        <p>Lower KL means closer predictions. Measured on eval samples.</p>
      )}
      <div className="distance-panel">
        <div className="distance-reading">
          <span>{king.name.replaceAll("-", " ")}</span>
          {view === "progress" || !view ? (
            <a className="num" href={king.eval_id != null ? `${page.links.evalPage}${king.eval_id}` : undefined}>
              Duel KL {kl(duelKL)}{king.eval_id != null && " ↗"}
            </a>
          ) : (
            <span className="num">{heldKL == null ? "Held-out KL pending" : `Held-out KL ${kl(heldKL)}`}</span>
          )}
        </div>
        {view === "formats" && ladder ? (
          <DistanceLine
            ladder={{
              ...ladder,
              models: ladder.models.filter((m) => !/ternary|bonsai/i.test(`${m.label} ${m.repo}`)),
              kings: heldKL == null ? {} : { [king.name]: heldKL },
            }}
            king={king} kingLabel={king.name} gb={r.gb} teacherRepo={r.teacher} originalGb={r.originalGb}
          />
        ) : view ? (
          <ReleaseChart releases={releases} selected={selected} progress={view === "progress"} start={start} />
        ) : start ? (
          <ReleaseChart releases={releases} selected={selected} progress={false} duel start={start} />
        ) : null}
      </div>
    </section>
  );
}

// the public quantizations of the original by size and held-out KL, with the king among them once
// it has a held-out result; before the first king, the file it has to beat
export function QuantSection({ round, king }: { round: Quant; king: King | null }) {
  const { ladders, heldout } = useFeed();
  const quants = ladders.data?.[round]?.quants;
  const r = model.rounds[round];
  if (!quants || !("originalGb" in r)) return null;
  const work = king && heldout.data ? workOf(heldout.data, king) : null;
  return (
    <section className="comparison distance" id="quants" aria-labelledby="quants-title">
      <div className="comparison-head">
        <h2 id="quants-title">Other quantizations</h2>
      </div>
      <div className="distance-panel">
        <QuantChart
          quants={quants} limit={r.gb}
          king={king && work ? { name: king.name, repo: king.hf_repo, ...work } : null}
        />
      </div>
    </section>
  );
}
