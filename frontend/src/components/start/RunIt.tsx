import model from "../../content/model.json";
import { useCopy } from "../../hooks/useCopy";
import type { King, Quant } from "../../types/feed";
import { Icon } from "../ui/Icon";

export function RunIt({ round, king }: { round: Quant; king: King }) {
  const { copied, copy } = useCopy();
  if (!king.hf_file) return null;
  const spec = model.rounds[round];
  const flags = "serveFlags" in spec ? ` ${spec.serveFlags}` : "";
  const commands = [
    `hf download ${king.hf_repo} ${king.hf_file} --local-dir .`,
    `llama-server -m ${king.hf_file} ${model.serverFlags}${flags}`,
  ];
  return (
    <section className="comparison run" id="run" aria-labelledby="run-title">
      <h2 id="run-title">Run locally with llama.cpp</h2>
      <p>Use the Hugging Face CLI and Ingot’s <a className="link" href={model.fork} target="_blank" rel="noopener">llama.cpp build ↗</a>.</p>
      <div className="code">
        <div className="code-lines">
          {commands.map((c) => <div key={c}><span className="prompt">$</span>{c}</div>)}
        </div>
      </div>
      <button type="button" className="btn small run-copy" onClick={() => void copy(commands.join("\n"))}>
        <Icon name={copied ? "check" : "copy"} /> {copied ? "Copied" : "Copy commands"}
      </button>
    </section>
  );
}
