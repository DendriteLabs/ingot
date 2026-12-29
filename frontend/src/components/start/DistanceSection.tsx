import { useState } from "react";
import model from "../../content/model.json";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { kl } from "../../lib/format";
import { workOf } from "../../lib/heldout";
import { numeral } from "../../lib/kings";
import type { Release } from "../../lib/releases";
import type { Quant } from "../../types/feed";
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
  const { ladders, heldout } = useFeed();
  const [picked, setPicked] = useState<View | null>(null);
  const r = model.rounds[round];
  if (!("originalGb" in r)) return null;
  const { king, heldKL, duelKL } = selected;
  const ladder = ladders.data?.[round];
  const options: SegOption<View>[] = [];
  if (releases.some((release) => release.heldKL != null)) options.push({ value: "held", label: "Held-out KL" });
  if (releases.length > 1) options.push({ value: "progress", label: "Progress" });
  if (ladder) options.push({ value: "formats", label: "Other formats" });
  // the progress across releases opens first, where there is more than one release to show
  const opening = options.find((o) => o.value === "progress") ?? options[0];
  const view = options.find((o) => o.value === picked)?.value ?? opening?.value;
  const quants = view === "formats" ? ladder?.quants : undefined;
  const work = quants && heldout.data ? workOf(heldout.data, king) : null;
  const first = numeral(releases[releases.length - 1].king.name);
  return (
    <section className="comparison distance" id="distance" aria-labelledby="distance-title">
      <div className="comparison-head">
        <h2 id="distance-title">Distance to the original</h2>
        {options.length > 1 && <Seg label="KL comparison" options={options} value={view} onChange={setPicked} />}
      </div>
      {view === "progress" ? (
        <p>Lower KL means closer predictions. The chart shows the cumulative drop in KL since Ingot {first}, calculated from each winning margin.</p>
      ) : quants ? null : view === "formats" ? (
        <p>Lower KL means closer predictions. These formats were tested on the same SWE-bench and Terminal-Bench examples.</p>
      ) : (
        <p>Lower KL means predictions closer to the original’s.{view && " All scores use the same held-out examples."}</p>
      )}
      <div className="distance-panel">
        {!quants && <div className="distance-reading">
          <span>{king.name.replaceAll("-", " ")}</span>
          {view === "progress" || !view ? (
            <a className="num" href={king.eval_id != null ? `${page.links.evalPage}${king.eval_id}` : undefined}>
              Duel KL {kl(duelKL)}{king.eval_id != null && " ↗"}
            </a>
          ) : (
            <span className="num">{heldKL == null ? "Held-out KL pending" : `Held-out KL ${kl(heldKL)}`}</span>
          )}
        </div>}
        {quants ? (
          <QuantChart quants={quants} limit={r.gb} king={work && { name: king.name, repo: king.hf_repo, ...work }} />
        ) : view === "formats" && ladder ? (
          <DistanceLine
            ladder={{
              ...ladder,
              models: ladder.models.filter((m) => !/ternary|bonsai/i.test(`${m.label} ${m.repo}`)),
              kings: heldKL == null ? {} : { [king.name]: heldKL },
            }}
            king={king} kingLabel={king.name} gb={r.gb} teacherRepo={r.teacher} originalGb={r.originalGb}
          />
        ) : view ? (
          <ReleaseChart releases={releases} selected={selected} progress={view === "progress"} />
        ) : null}
      </div>
    </section>
  );
}

// before a competition has a king: the public files, and the one of them the first king has to beat
export function StartingChart({ round }: { round: Quant }) {
  const quants = useFeed().ladders.data?.[round]?.quants;
  const r = model.rounds[round];
  if (!quants) return null;
  return (
    <section className="comparison distance" id="distance" aria-labelledby="distance-title">
      <div className="comparison-head">
        <h2 id="distance-title">Distance to the original</h2>
      </div>
      <div className="distance-panel">
        <QuantChart quants={quants} limit={(r as { gb: number }).gb} king={null} />
      </div>
    </section>
  );
}
