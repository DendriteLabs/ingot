import { useLayoutEffect, useRef, type CSSProperties } from "react";
import { hubUrl, kl, pct } from "../../lib/format";
import { releaseProgress, type Release } from "../../lib/releases";

// a release on the axis: its numeral alone (the chart's heading names the model), the whole name when it has none
const numeral = (name: string) => name.match(/^Ingot-([IVXLCDM]+)-/)?.[1] ?? name.replaceAll("-", " ");

// `start` is the file the round began with, the first point of a chart of KLs: its name on the axis, its
// repo and its KL on the same measure as the releases'
export function ReleaseChart({ releases, selected, progress, duel, start }: {
  releases: Release[];
  selected: Release;
  progress: boolean;
  duel?: boolean;
  start?: { label: string; repo: string; value: number } | null;
}) {
  const box = useRef<HTMLDivElement>(null);
  const kings = progress
    ? releaseProgress(releases)
    : [...releases].reverse().map(({ king, heldKL, duelKL }) => ({ king, value: duel ? duelKL : heldKL }));
  const rows = [
    ...(start && !progress ? [{ key: "start", name: start.label, repo: start.repo, value: start.value as number | null, current: false }] : []),
    ...kings.map(({ king, value }) => ({
      key: String(king.id), name: numeral(king.name), repo: king.hf_repo, value, current: king.id === selected.king.id,
    })),
  ];
  const top = Math.max(...rows.map((r) => r.value ?? 0), Number.EPSILON);
  const points = rows.map(({ value }, i) => ({
    x: 100 * (i + .5) / rows.length,
    y: value == null ? null : 100 * (1 - value / top),
  }));
  const path = points.map(({ x, y }, i) =>
    y == null ? "" : `${points[i - 1]?.y == null ? "M" : "L"}${x},${y}`
  ).join(" ");

  useLayoutEffect(() => {
    const panel = box.current!;
    const current = panel.querySelector<HTMLElement>('[aria-current="true"]');
    if (current) panel.scrollLeft = current.offsetLeft + (current.offsetWidth - panel.clientWidth) / 2;
  }, [selected.king.id, releases.length]);

  return (
    <div className="release-chart" ref={box}>
      <div className="release-plot" style={{ "--plot-width": `${rows.length * 108}px` } as CSSProperties}>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <path d={path} vectorEffect="non-scaling-stroke" />
        </svg>
        <ol aria-label={progress ? "Cumulative KL reduction by release" : duel ? "Duel KL by release" : "Held-out KL by release"}>
          {rows.map(({ key, name, repo, value, current }, i) => {
            const reading = value == null ? "Pending" : progress ? pct(value) : kl(value);
            return (
              <li key={key}>
                <a
                  href={hubUrl(repo)} target="_blank" rel="noopener"
                  aria-current={current ? "true" : undefined}
                  title={`${repo.split("/").pop()} on Hugging Face`}
                >
                  <span className={value == null ? "pending num" : "num"} style={{ top: `${points[i].y ?? 100}%` }}>
                    {reading}
                  </span>
                  <span className="plot-name">{name} ↗</span>
                  <span className="plot-track" aria-hidden="true">
                    {value != null && <i style={{ width: `${100 * value / top}%` }} />}
                  </span>
                </a>
              </li>
            );
          })}
        </ol>
      </div>
    </div>
  );
}
