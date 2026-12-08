import { useEffect, useMemo } from "react";
import page from "../../content/page.json";
import { useEvalDoc } from "../../hooks/useEvalDoc";
import { useHashScroll } from "../../hooks/useHashScroll";
import { useFeed } from "../../hooks/useFeed";
import { byDomain, evalLead, hasLayers, leadCurve } from "../../lib/evalDoc";
import { numeral, roundOf } from "../../lib/kings";
import { fill } from "../../lib/text";
import { DomainBars } from "../charts/DomainBars";
import { LayersChart } from "../charts/LayersChart";
import { SpreadChart } from "../charts/SpreadChart";
import { Section, type SectionMeta } from "../shell/Section";
import { SectionIndex } from "../shell/SectionIndex";
import { Figure } from "../ui/Figure";
import { Loading } from "../ui/Loading";
import { EvalHeadline, EvalSummary } from "./EvalResult";
import { EvalSetup } from "./EvalSetup";
import { SamplesTable } from "./SamplesTable";
import { int, pct } from "../../lib/format";
import { EvalMix } from "../charts/EvalMix";

const ALL: SectionMeta[] = page.evalPage.sections;
const meta = (id: string) => ALL.find((s) => s.id === id)!;

export function EvalPage({ id }: { id: number }) {
  const { doc, error } = useEvalDoc(id);
  useHashScroll(doc != null || error != null);
  const { state } = useFeed();
  const running = state.data?.queue.rows.find((r) => r.eval_id === id);
  const curve = useMemo(() => (doc ? leadCurve(doc.samples) : null), [doc]);
  const domains = useMemo(() => (doc ? byDomain(doc.samples) : []), [doc]);
  // the samples this eval drew, by domain, largest first
  const drawn = useMemo(() => {
    const n = new Map<string, number>();
    for (const s of doc?.samples ?? []) n.set(s.domain, (n.get(s.domain) ?? 0) + 1);
    return [...n.entries()].sort((a, b) => b[1] - a[1]);
  }, [doc]);
  const layers = useMemo(() => !!doc && hasLayers(doc.samples), [doc]);
  // the layers section only exists for evals that recorded hidden states
  const SECTIONS = useMemo(() => {
    const kept = ALL.filter((s) => s.id !== "layers" || layers);
    return kept.map((s, i) => ({ ...s, n: String(i + 1).padStart(2, "0") }));
  }, [layers]);
  const metaOf = (id: string) => SECTIONS.find((s) => s.id === id) ?? meta(id);

  useEffect(() => {
    document.title = `Eval ${id} · Ingot`;
  }, [id]);

  const back = (
    <a className="back" href="/dashboard#duels">
      ← {page.evalPage.back}
    </a>
  );

  if (!doc)
    return (
      <div className="shell">
        <SectionIndex items={SECTIONS} top={back} note={`Eval ${id}`} />
        <main id="main">
          <Section
            id="result"
            meta={meta("result")}
            headline={error ? running ? page.evalPage.running : fill(page.evalPage.missing, { id }) : <Loading height={84} />}
          />
        </main>
      </div>
    );

  const { needed } = evalLead(doc.eval);
  const round = roundOf({ quant: doc.quant ?? null, family: doc.family });
  const king = numeral(doc.king, round);
  const won = !!doc.eval.won;

  return (
    <div className="shell">
      <SectionIndex items={SECTIONS} top={back} note={`Eval ${id}${doc.crowned_as ? ` · ${numeral(doc.crowned_as)}` : ""}`} />
      <main id="main">
        <Section id="result" meta={metaOf("result")} headline={<EvalHeadline doc={doc} />}>
          {drawn.length ? (
            <Figure
              className="fig-plain"
              panel={false}
              label={page.evalPage.drew}
              tools={<span className="fig-hint">{fill(page.evalPage.drewTotal, { n: int(doc.samples.length) })}</span>}
            >
              <EvalMix mix={drawn} />
            </Figure>
          ) : null}
          <EvalSummary doc={doc} />
        </Section>

        <Section
          id="spread"
          meta={metaOf("spread")}
          headline={
            curve && curve.y.length ? (
              <>
                The challenger was closer on <b>{Math.round(curve.closer * 100)}%</b> of {curve.y.length} samples; the median sample moved{" "}
                {curve.median != null ? pct(curve.median, 2) : "—"}.
              </>
            ) : (
              page.evalPage.noSamples
            )
          }
        >
          {curve && curve.y.length ? (
            <Figure label={page.evalPage.figSpread} caption={page.evalPage.captionSpread}>
              <SpreadChart x={curve.x} y={curve.y} needed={needed} won={won} />
            </Figure>
          ) : null}
        </Section>

        <Section id="domains" meta={metaOf("domains")}>
          {domains.length ? (
            <Figure label={page.evalPage.figDomains} caption={page.evalPage.captionDomains}>
              <DomainBars
                rows={domains}
                king={king}
                challenger={won && doc.crowned_as ? numeral(doc.crowned_as) : `uid ${doc.uid ?? "?"}`}
                challengerWon={won}
              />
            </Figure>
          ) : (
            <p className="caption">{page.evalPage.noSamples}</p>
          )}
        </Section>

        {layers ? (
          <Section id="layers" meta={metaOf("layers")}>
            <Figure label={page.evalPage.figLayers} caption={page.evalPage.captionLayers}>
              <LayersChart samples={doc.samples} field="one_minus_cos_by_layer" label="1 − cos" />
            </Figure>
            {hasLayers(doc.samples, "dist_by_layer") ? (
              <Figure label={page.evalPage.figDistLayers}>
                <LayersChart samples={doc.samples} field="dist_by_layer" label="Distance" />
              </Figure>
            ) : null}
          </Section>
        ) : null}

        <Section id="samples" meta={metaOf("samples")}>
          {doc.samples.length ? <SamplesTable samples={doc.samples} /> : <p className="caption">{page.evalPage.noSamples}</p>}
        </Section>

        <Section id="setup" meta={metaOf("setup")}>
          <EvalSetup doc={doc} />
        </Section>
      </main>
    </div>
  );
}
