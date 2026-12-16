import model from "../../content/model.json";
import page from "../../content/page.json";
import { useRound } from "../../hooks/useRound";
import { roundShort } from "../../lib/rounds";
import { Section } from "../shell/Section";
import { CopyButton } from "../ui/CopyButton";

export function MethodSection({ n }: { n: string }) {
  const { round } = useRound();
  const { family, quant } = model.rounds[round];
  const flags = `--family ${family} --quant ${quant} --path ./model.gguf`;
  return (
    <Section compact id="method" n={n} tag={roundShort(round)}>
      <p className="submit-intro">
        <a className="link" href={page.links.github} target="_blank" rel="noopener">Set up your miner ↗</a>
        {" "}and register your hotkey. Check your GGUF before uploading it.
      </p>
      <div className="code submit-commands">
        {["check-model", "submit-private"].map((action) => {
          const command = `uv run ingot ${action} ${flags}`;
          return (
            <div key={action}>
              <code><span className="prompt">$</span>{command}</code>
              <CopyButton text={command} label={`Copy ${action} command`} />
            </div>
          );
        })}
      </div>
      <a className="link submit-rules" href={page.links.llms} target="_blank" rel="noopener">Submission rules ↗</a>
    </Section>
  );
}
