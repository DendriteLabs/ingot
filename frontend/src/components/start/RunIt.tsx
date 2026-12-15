import model from "../../content/model.json";
import start from "../../content/start.json";
import { useCopy } from "../../hooks/useCopy";
import { useModel } from "../../hooks/useModel";
import { competitionOf } from "../../lib/rounds";
import type { Quant } from "../../types/feed";
import { Loading } from "../ui/Loading";

// what a round's files and run command are, where they differ from the usual: the packing its kings are published
// in, extra llama-server flags, and its genesis's file
type RoundSpec = { packing?: string; serveFlags?: string; genesisFile?: string };

// the two commands that download the competition's reigning king and serve it; the file is named after the king.
// Before the first king they are the genesis's
export function RunIt({ round }: { round: Quant }) {
  const { king, feed } = useModel(round);
  const { copied, copy } = useCopy();
  const t = start.devices.run;
  if (!feed) return <Loading height={177} />;
  const spec = model.rounds[round] as RoundSpec;
  const genesis = competitionOf(feed, round)?.genesis;
  const repo = king ? king.hf_repo : genesis;
  // a king says which file to run; one mirrored before the feed carried that goes by its round's packing
  const file = king
    ? (king.hf_file ?? `${king.name.replace(/-Q\d+$/, "")}${spec.packing ? `-${spec.packing}.gguf` : model.fileSuffix}`)
    : (spec.genesisFile ?? (genesis ? `${genesis.split("/").pop()}.gguf` : null));
  if (!repo || !file) return null;
  const flags = ["-ngl 99 -fa on --jinja", spec.serveFlags ?? ""].join(" ").trim();
  const commands = [`hf download ${repo} ${file} --local-dir .`, `llama-server -m ${file} ${flags}`];
  return (
    <div className="run" id="run">
      {king ? null : <div className="label">{t.genesis}</div>}
      <div className="code">
        <div className="code-lines">
          {commands.map((c) => (
            <div key={c}>
              <span className="prompt">$</span>
              {c}
            </div>
          ))}
        </div>
      </div>
      <button type="button" className="btn small run-copy" onClick={() => void copy(commands.join("\n"))}>
        {copied ? t.copied : t.copy}
      </button>
    </div>
  );
}
