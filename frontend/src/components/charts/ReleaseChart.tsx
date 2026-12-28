import { useLayoutEffect, useRef, type CSSProperties } from "react";
import { hubUrl, kl, pct } from "../../lib/format";
import { releaseProgress, type Release } from "../../lib/releases";

// a release on the axis: its numeral alone (the chart's heading names the model), the whole name when it has none
const numeral = (name: string) => name.match(/^Ingot-([IVXLCDM]+)-/)?.[1] ?? name.replaceAll("-", " ");

export function ReleaseChart({ releases, selected, progress }: {
  releases: Release[];
  selected: Release;
  progress: boolean;
}) {
  const box = useRef<HTMLDivElement>(null);
  const rows = progress
    ? releaseProgress(releases)
    : [...releases].reverse().map(({ king, heldKL }) => ({ king, value: heldKL }));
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
        <ol aria-label={progress ? "Cumulative KL reduction by release" : "Held-out KL by release"}>
          {rows.map(({ king, value }, i) => {
            const reading = value == null ? "Pending" : progress ? pct(value) : kl(value);
            return (
              <li key={king.id}>
                <a
                  href={hubUrl(king.hf_repo)} target="_blank" rel="noopener"
                  aria-current={king.id === selected.king.id ? "true" : undefined}
                  title={`${king.name} on Hugging Face`}
                >
                  <span className={value == null ? "pending num" : "num"} style={{ top: `${points[i].y ?? 100}%` }}>
                    {reading}
                  </span>
                  <span className="plot-name">{numeral(king.name)} ↗</span>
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
