import page from "../../content/page.json";
import { useZipDownload } from "../../hooks/useZipDownload";
import type { EvalDoc } from "../../lib/evalDoc";
import { hubUrl, shortKey, stamp } from "../../lib/format";
import { fill } from "../../lib/text";
import { CopyButton } from "../ui/CopyButton";
import { Stats, type Stat } from "../ui/Stats";

const t = page.evalPage.setup;
const HOLDS = t.holds as Record<string, string>;

// start and end; the end without its day when it is the same day
const ran = (a: string, b: string | null) => {
  if (!b) return `${stamp(a)} UTC`;
  const [da, db] = [stamp(a).split(", "), stamp(b).split(", ")];
  return `${stamp(a)} → ${da[0] === db[0] ? db[1] : stamp(b)} UTC`;
};

const span = (a: string | null, b: string | null) => {
  if (!a || !b) return null;
  const m = Math.round((Date.parse(b) - Date.parse(a)) / 60000);
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`;
};

// how the eval was run, then its files
export function EvalSetup({ doc }: { doc: EvalDoc }) {
  const e = doc.eval;
  const { busy, download } = useZipDownload();
  const [repo, ref] = e.teacher.split("@");
  const took = span(e.started_at, e.finished_at);
  const copy = (text: string, label: string) => (
    <>
      {shortKey(text)}
      <CopyButton text={text} label={label} />
    </>
  );
  const items: Stat[] = [
    {
      label: t.original,
      value: (
        <a className="link" href={hubUrl(repo)} target="_blank" rel="noopener">
          {repo}
        </a>
      ),
      note: ref ? `@${ref}` : undefined,
    },
    {
      label: t.samples,
      value: e.samples_done ?? e.sample_count,
      note: e.samples_done != null && e.samples_done !== e.sample_count ? fill(t.samplesOf, { n: e.sample_count }) : t.samplesAll,
    },
    { label: t.time, value: took ?? "—", note: e.started_at ? ran(e.started_at, e.finished_at) : undefined },
    ...(doc.links?.github
      ? [
          {
            label: t.validator,
            value: (
              <a className="link" href={doc.links.github} target="_blank" rel="noopener">
                {doc.links.github.replace("https://github.com/", "")}
              </a>
            ),
            note: t.validatorNote,
          },
        ]
      : []),
    { label: t.dataset, value: copy(e.dataset_hash, "Copy dataset hash"), note: t.datasetNote },
    { label: t.seed, value: copy(e.seed, "Copy seed"), note: t.seedNote },
    { label: t.submission, value: copy(e.submission_id, "Copy submission id"), note: t.submissionNote },
    ...(e.noise_kl != null ? [{ label: t.noise, value: e.noise_kl.toExponential(2), note: t.noiseTitle }] : []),
  ];
  return (
    <>
      <Stats items={items} className="setup-stats" />
      {doc.artifacts.length ? (
        <div className="setup-files">
          <div className="table-scroll">
            <table className="tbl">
              <thead>
                <tr>
                  <th>{t.file}</th>
                  <th>{t.holdsHead}</th>
                  <th aria-label={t.download} />
                </tr>
              </thead>
              <tbody>
                {doc.artifacts.map((a) => (
                  <tr key={a}>
                    <td className="num">{a}</td>
                    <td className="setup-holds">{HOLDS[a] ?? ""}</td>
                    <td className="r">
                      <a className="link" href={`/api/evals/${e.id}/${a}`} download>
                        {t.download} ↓
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="setup-foot">
            <span className="num muted">
              evals/{shortKey(doc.hotkey)}/{e.id}/
            </span>
            <button
              type="button"
              className="btn small"
              disabled={busy}
              onClick={() =>
                void download(
                  `ingot-eval-${e.id}.zip`,
                  doc.artifacts.map((a) => ({ name: a, url: `/api/evals/${e.id}/${a}` })),
                )
              }
            >
              {busy ? t.zipping : t.zip}
            </button>
          </div>
        </div>
      ) : null}
    </>
  );
}
