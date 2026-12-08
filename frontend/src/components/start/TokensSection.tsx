import { useState } from "react";
import model from "../../content/model.json";
import start from "../../content/start.json";
import { useFeed } from "../../hooks/useFeed";
import { useKlDemo } from "../../hooks/useKlDemo";
import { useRound } from "../../hooks/useRound";
import { roundModel, roundTitle } from "../../lib/rounds";
import { int } from "../../lib/format";
import { heldoutSummary } from "../../lib/heldout";
import { fill } from "../../lib/text";
import { HEAT, passagesOf, readableContext, readerName, worstAt } from "../../lib/tokens";
import { Section } from "../shell/Section";
import { Figure } from "../ui/Figure";
import { Loading } from "../ui/Loading";
import { Seg } from "../ui/Seg";
import { meta } from "./meta";
import { TokenInspect } from "./TokenInspect";
import { TokenStream } from "./TokenStream";
import { TokenSummary } from "./TokenSummary";

const t = start.tokens;
type Domain = "swe" | "tb";
type RoundSpec = { versus: string; tokenDemo?: boolean };

// the original's answers to held-out agent steps, read token by token by a king and by the genesis. Every
// competition whose kings the held-out watcher scores gets the summary, its newest scored king against genesis; the
// competition whose model the passages were read with also gets them; any other, a line saying so
export function TokensSection() {
  const { round } = useRound();
  const { heldout, state } = useFeed();
  const spec = model.rounds[round] as RoundSpec;
  const held = heldout.data && state.data ? heldoutSummary(heldout.data, state.data, round) : null;
  const tag = roundTitle(round);
  if (spec.tokenDemo) return <TokenFigures key={round} versus={spec.versus} tag={tag} held={held} />;
  return (
    <Section compact id="tokens" meta={meta("tokens")} headline={held ? t.headline : undefined} tag={tag}>
      {held ? (
        <Figure label={t.fig} caption={t.captionSummary} panel={false}>
          <TokenSummary summary={held.summary} models={held.summary_models ?? []} versus={spec.versus} />
        </Figure>
      ) : (
        <p className="sec-none">{fill(t.none, { model: roundModel(round) })}</p>
      )}
    </Section>
  );
}

function TokenFigures({ versus, tag, held }: { versus: string; tag: string; held: ReturnType<typeof heldoutSummary> }) {
  const polled = useKlDemo();
  const demo = polled.data;
  const [domain, setDomain] = useState<Domain>("swe");
  const [step, setStep] = useState(0);
  const [reader, setReader] = useState<string | null>(null);
  const [at, setAt] = useState<number | null>(null);

  if (!demo)
    return (
      <Section compact id="tokens" meta={meta("tokens")} headline={t.headline} tag={tag}>
        <Loading height={260} phone={514} failed={polled.error != null} />
      </Section>
    );

  const steps = passagesOf(demo, domain);
  const p = steps[Math.min(step, steps.length - 1)];
  const shown = reader ?? demo.models[0];
  const kl = p.models[shown].kl;
  const i = at ?? worstAt(kl);
  const last = readableContext(p.last.content);
  const names = Object.fromEntries(demo.models.map((m) => [m, readerName(m, versus)]));
  // another step opens on the chosen model's worst token there
  const pickDomain = (d: Domain) => {
    setDomain(d);
    setStep(0);
    setAt(null);
  };
  const pickStep = (s: string) => {
    setStep(+s);
    setAt(null);
  };

  return (
    <Section compact id="tokens" meta={meta("tokens")} headline={t.headline} tag={tag}>
      <Figure label={t.fig} caption={t.caption} panel={false}>
        {/* the held-out results' newest king when there is one, else the summary the passages file came with */}
        <TokenSummary
          summary={held?.summary ?? demo.summary}
          models={held?.summary_models ?? demo.summary_models ?? demo.models}
          versus={versus}
        />
      </Figure>
      <details className="tok-more">
        <summary>
          <span className="tok-more-title">{t.compare}</span>
          <span className="tok-more-note">
            {fill(t.compareNote, { n: demo.passages.length, models: demo.models.map((m) => names[m]).join(" and ") })}
          </span>
        </summary>
        <Figure
          label={t.viewer}
          caption={t.intro}
          tools={
            <>
              <Seg<Domain>
                label={t.domain}
                value={domain}
                onChange={pickDomain}
                options={[
                  { value: "swe", label: t.domains.swe },
                  { value: "tb", label: t.domains.tb },
                ]}
              />
              <Seg
                label={t.step}
                value={String(step)}
                onChange={pickStep}
                options={steps.map((_, n) => ({ value: String(n), label: String(n + 1) }))}
              />
            </>
          }
        >
          <div className="tok-top">
            <span className="tok-ctx">
              {fill(t.context, {
                domain: p.domain,
                context: int(p.prompt_tokens),
                from: p.window[0] + 1,
                to: p.window[1],
                answer: int(p.answer_tokens),
              })}
            </span>
            <Seg
              label={t.shadeBy}
              value={shown}
              onChange={setReader}
              options={demo.models.map((m) => ({
                value: m,
                label: `${names[m]} · KL ${p.models[m].kl_window.toFixed(3)}`,
              }))}
            />
          </div>
          <details className="tok-last">
            <summary>{p.last.role === "tool" ? t.lastTool : t.lastUser}</summary>
            {last.code != null ? <p className="tok-last-code">{fill(t.exitCode, { code: last.code })}</p> : null}
            <pre>{last.text}</pre>
            {last.decoded ? <p className="tok-last-note">{t.decoded}</p> : null}
          </details>
          <div className="tok-main">
            <TokenStream passage={p} vocab={demo.vocab} kl={kl} at={i} onAt={setAt} label={t.stream} />
            <TokenInspect passage={p} vocab={demo.vocab} models={demo.models} names={names} at={i} />
          </div>
          <div className="tok-legend" aria-hidden="true">
            <span>{t.legend}</span>
            {[`<${HEAT[0]}`, `${HEAT[0]}–${HEAT[1]}`, `${HEAT[1]}–${HEAT[2]}`, `≥${HEAT[2]}`].map((label, n) => (
              <span key={label} className="tok-key">
                <i className={`tok h${n}`} />
                {label}
              </span>
            ))}
          </div>
        </Figure>
      </details>
    </Section>
  );
}
