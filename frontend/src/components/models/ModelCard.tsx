import { useMemo, useRef, useState } from "react";
import model from "../../content/model.json";
import text from "../../content/models.json";
import page from "../../content/page.json";
import { useBenchRows } from "../../hooks/useBenchRows";
import { useFeed } from "../../hooks/useFeed";
import { useTeacherHeads } from "../../hooks/useTeacherClock";
import { benchSpec, errorOf, roundRuns, runOf, teacherRunFor } from "../../lib/bench";
import { hubUrl, kl, pct, signed } from "../../lib/format";
import { resultOf } from "../../lib/heldout";
import { beaten, closerThan } from "../../lib/ladder";
import { fill } from "../../lib/text";
import { Icon } from "../ui/Icon";

export interface ModelSpec {
  name: string;
  round: "q2" | "q2_9b" | "affine_6gb";
  king: string;
  // the file its competition started from, when that was a quant of the same original: the KL it is compared with
  start?: string;
  // shown in place of that comparison: [label, statement]
  first?: string[];
  gb: number;
}

const b = text.bench;

function useScores({ round, king }: ModelSpec, crownedAt: string | null) {
  const { bench, noise } = useFeed();
  const results = bench.data?.results;
  const heads = useTeacherHeads(round);
  const name = king.split("/")[1];
  const { runs, spec } = useMemo(() => {
    const own = benchSpec(round);
    // A rotating original must match the release, even if a newer head has scores.
    const since = crownedAt ? Date.parse(crownedAt) : -Infinity;
    if (!results || !own || (own.teacherPrefix && !heads?.some((h) => h.from <= since))) return { runs: [], spec: null };
    const runs = roundRuns(results, own, since);
    return { runs, spec: { ...own, teacherRun: teacherRunFor(own, runs, heads, crownedAt) } };
  }, [results, round, heads, crownedAt]);

  const rows = useBenchRows(runs, name, spec, crownedAt).filter((r) => r.teacher != null);
  const tests = rows.map((r) => r.king == null ? null : { name: r.name, king: r.king, original: r.teacher!, spread: r.spread });
  const done = tests.filter((test) => test != null);
  if (!spec || !done.length) return null;
  const average = (scores: number[]) => scores.reduce((sum, score) => sum + score, 0) / done.length;
  const original = average(done.map((r) => r.original));
  const ingot = average(done.map((r) => r.king));
  // Independent runs contribute their variances to the uncertainty of the mean difference.
  const errors = done.flatMap((r) =>
    [spec.teacherRun, name].map((m) => errorOf(noise.data ?? {}, r.name, runOf(runs, m, r.name))),
  );
  const error = errors.every((n) => n != null) ? Math.hypot(...errors) / done.length : null;
  // A partial suite can be inspected before it supports a headline average.
  const points = done.length * 2 < rows.length ? null : ingot - original;
  const count = fill(done.length < rows.length ? b.some : b.count, { n: done.length, total: rows.length });
  return { tests, done, original, ingot, points, error, count };
}

type Scores = NonNullable<ReturnType<typeof useScores>>;

function Score({ value }: { value: number }) {
  return (
    <td>
      {value.toFixed(1)}%
      <span className="test-track" aria-hidden="true"><i style={{ width: `${value}%` }} /></span>
    </td>
  );
}

function TestResults({ name, scores }: { name: string; scores: Scores }) {
  const { done, original, ingot, points, error } = scores;
  return (
    <section className="model-tests">
      <h3>{b.details} <small>{scores.count}</small></h3>
      <table>
        <caption className="sr-only">{name} benchmark scores</caption>
        <thead>
          <tr>
            <th scope="col">Benchmark</th>
            <th scope="col">{b.original}</th>
            <th scope="col">{b.king}</th>
            <th scope="col">Change</th>
          </tr>
        </thead>
        <tbody>
          {done.map((s) => (
            <tr key={s.name}>
              <th scope="row">
                {s.name}
                {s.spread != null && <small>{fill(b.error, { points: s.spread.toFixed(1) })} pts</small>}
              </th>
              <Score value={s.original} />
              <Score value={s.king} />
              <td>{signed(s.king - s.original)}</td>
            </tr>
          ))}
        </tbody>
        {points != null && (
          <tfoot>
            <tr>
              <th scope="row">Average{error != null && <small>{fill(b.error, { points: error.toFixed(1) })} pts</small>}</th>
              <td>{original.toFixed(1)}%</td>
              <td>{ingot.toFixed(1)}%</td>
              <td>{signed(points)}</td>
            </tr>
          </tfoot>
        )}
      </table>
      <p>{b.explanation}</p>
    </section>
  );
}

function BenchmarkPlot({ scores, open }: { scores: Scores; open: () => void }) {
  const [picked, setPicked] = useState<string | null>(null);
  const selected = scores.done.find((test) => test.name === picked);
  const test = selected ?? (scores.points == null ? scores.done[0] : null);
  const original = test?.original ?? scores.original;
  const ingot = test?.king ?? scores.ingot;
  return (
    <section className="model-plot" aria-label={b.label}>
      <button type="button" className="plot-title" aria-haspopup="dialog" onClick={open}>
        <span className="sr-only">View results for </span>
        {test ? test.name : `Benchmark avg · ${scores.count}`}
        <span aria-hidden="true">+</span>
      </button>
      <div
        className="plot-pairs"
        onPointerLeave={(event) => { if (event.pointerType === "mouse") setPicked(null); }}
        onBlur={() => setPicked(null)}
        onKeyDown={(event) => { if (event.key === "Escape") setPicked(null); }}
      >
        {scores.tests.map((row, i) => row == null ? (
          <span key={i} title="Pending" onPointerEnter={() => setPicked(null)} />
        ) : (
          <button
            key={row.name}
            type="button"
            aria-label={`${row.name}, original ${pct(row.original)}, Ingot ${pct(row.king)}`}
            aria-pressed={test === row}
            onPointerEnter={(event) => { if (event.pointerType === "mouse") setPicked(row.name); }}
            onFocus={(event) => { if (event.currentTarget.matches(":focus-visible")) setPicked(row.name); }}
            onClick={() => setPicked(picked === row.name && !matchMedia("(hover: hover)").matches ? null : row.name)}
          >
            <i style={{ height: pct(row.original) }} />
            <i style={{ height: pct(row.king) }} />
          </button>
        ))}
      </div>
      <div className="plot-key">
        <span>{b.original} <strong>{pct(original)}</strong></span>
        <span>{b.king} <strong>{pct(ingot)}</strong></span>
      </div>
    </section>
  );
}

// Offset a fixed pattern per file so feed refreshes never make the pixels flicker.
const shades = [1, .55, .8, .4, .95, .65, .5, .85, .7, .45, .9, .6, .75];

function SizeBar({ label, gb, original }: { label: string; gb: number; original: number }) {
  const length = 254 * gb / original;
  const offset = Math.round(gb * 100);
  return (
    <div className="model-weight">
      <span className="sr-only">{label}</span>
      <svg viewBox="0 0 254 6" fill="currentColor" aria-hidden="true">
        {Array.from({ length: Math.ceil(length / 8) }, (_, i) => (
          <rect key={i} x={i * 8} width={Math.min(6, length - i * 8)} height={6} opacity={shades[(i + offset) % shades.length]} />
        ))}
      </svg>
      <span className="num">{gb} GB</span>
    </div>
  );
}

export function ModelCard({ spec }: { spec: ModelSpec }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { state, heldout, ladders, bench } = useFeed();
  const { originalGb } = model.rounds[spec.round];
  const king = state.data?.kings.find((k) => k.hf_repo === spec.king);
  const scores = useScores(spec, king?.crowned_at ?? null);
  const held = heldout.data;
  const measured = held && (king ? resultOf(held, king) : held.models[spec.king]);
  const initial = spec.start ? held?.models[spec.start]?.kl : undefined;
  const ladder = ladders.data?.[spec.round];
  const other = measured && beaten(ladder, spec.gb, measured.kl);
  const reduction = ladder && measured && other && closerThan(ladder, other.label, measured.kl);
  const duel = king?.duel_challenger ?? king?.score;
  const withinNoise = scores?.points != null && scores.error != null && Math.abs(scores.points) <= scores.error;
  const finding = other && reduction != null
    ? fill(text.finding, { reduction: pct(reduction, 0), gb: other.gb, other: other.label })
    : withinNoise ? b.same : null;
  const current = measured?.kl ?? duel;
  const distance = kl(current);
  // Only the two scores from the same duel share its samples.
  const baseline = measured ? initial : king?.duel_challenger != null ? king.duel_king : null;
  const change = baseline != null && baseline > 0 && current != null ? 100 * (1 - current / baseline) : null;
  const reference = measured ? "first release" : "last winner";
  const source = measured ? text.kl.held : duel != null ? text.kl.duel : "KL";
  const url = hubUrl(spec.king);
  const open = () => dialog.current?.showModal();
  return (
    <article className="model-release" aria-label={spec.name}>
      <h2>
        <a href={url} target="_blank" rel="noopener" aria-label={`${spec.name} on Hugging Face`} title="View on Hugging Face">
          {spec.name} <Icon name="external" size={15} />
        </a>
      </h2>
      <p className="model-size">{(originalGb / spec.gb).toFixed(1)}× <span>smaller</span></p>
      <div className="model-weights">
        <SizeBar label={b.original} original={originalGb} gb={originalGb} />
        <SizeBar label={b.king} original={originalGb} gb={spec.gb} />
      </div>
      <div className="model-kl">
        <div>
          {source}
          <strong>{change != null && <span>{kl(baseline)} → </span>}{distance}</strong>
        </div>
        {change != null && (
          <div>
            vs {reference}
            <strong>{change === 0 ? "Unchanged" : `${pct(Math.abs(change))} ${change > 0 ? "lower" : "higher"}`}</strong>
          </div>
        )}
        {change == null && spec.first && (
          <div>
            {spec.first[0]}
            <strong>{spec.first[1]}</strong>
          </div>
        )}
      </div>
      {scores ? (
        <BenchmarkPlot scores={scores} open={open} />
      ) : (
        <button className="plot-title" type="button" aria-haspopup="dialog" onClick={open}>
          {bench.error ? "Benchmarks unavailable" : "Awaiting benchmarks"} <span aria-hidden="true">+</span>
        </button>
      )}
      <dialog
        className="model-details"
        ref={dialog}
        aria-label={`${spec.name} results`}
        onClick={(event) => { if (event.target === event.currentTarget) dialog.current?.close(); }}
      >
        <div>
          <header>
            <h2>{spec.name}</h2>
            <button type="button" className="icon-btn" aria-label="Close results" onClick={() => dialog.current?.close()}>
              <Icon name="close" size={20} />
            </button>
          </header>
          <a className="link num" href={url} target="_blank" rel="noopener">{spec.king.split("/")[1]} ↗</a>
          <h3>
            {source} {distance}
            {change != null && <small>vs {reference} at {kl(baseline)}</small>}
            {!measured && duel != null && king?.eval_id != null && (
              <small><a className="link" href={page.links.evalPage + king.eval_id}>View duel ↗</a></small>
            )}
          </h3>
          {finding && <p className="model-finding">{finding}</p>}
          <p>{text.kl.explanation}</p>
          {scores ? (
            <TestResults name={spec.name} scores={scores} />
          ) : (
            <p>{bench.error ? "Benchmarks unavailable" : "Awaiting benchmark results"}</p>
          )}
        </div>
      </dialog>
    </article>
  );
}
