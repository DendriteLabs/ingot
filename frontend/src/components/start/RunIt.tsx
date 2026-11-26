import model from "../../content/model.json";
import start from "../../content/start.json";
import { useCopy } from "../../hooks/useCopy";
import { useModel } from "../../hooks/useModel";
import { Loading } from "../ui/Loading";

// the two commands that download the recommended king and serve it
export function RunIt() {
  const { recommended, runs } = useModel("q2");
  const { copied, copy } = useCopy();
  const t = start.devices.run;
  // the recommended king is known once the benchmarks are in; until then no command names a king
  if (!recommended || !runs.length) return <Loading height={120} />;
  const file = `${recommended.name.replace(/-Q2$/, "")}${model.fileSuffix}`;
  const commands = [`hf download ${recommended.hf_repo} ${file} --local-dir .`, `llama-server -m ${file} -ngl 99 -fa on --jinja`];
  return (
    <div className="run" id="run">
      <div>
        <div className="label">{t.label}</div>
        <p>
          {t.text}{" "}
          <a className="link" href={model.fork} target="_blank" rel="noopener">
            {t.link}
          </a>
          .
        </p>
        <button type="button" className="btn small run-copy" onClick={() => void copy(commands.join("\n"))}>
          {copied ? t.copied : t.copy}
        </button>
      </div>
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
    </div>
  );
}
