import { useId, type ReactNode } from "react";
import page from "../../content/page.json";
import { Icon } from "../ui/Icon";

export interface SectionMeta {
  id: string;
  n: string;
  title: string;
}

// a fixed number in [0, 1) for a cell of a section's mark
const chance = (a: number, b: number, c: number) => {
  let h = (a * 668265263 + b * 1274126177 + c * 374761393) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
const MARK = { cols: 16, rows: 3, cell: 7, pitch: 11 };

// a decoration for a section's empty top right corner: a few rows of blocks that thin out toward the title, a
// different scatter per section. It carries no meaning and takes no room
function SectionMark({ seed }: { seed: number }) {
  const cells = [];
  for (let x = 0; x < MARK.cols; x++)
    for (let y = 0; y < MARK.rows; y++) {
      const r = chance(x, y, seed);
      if (r > ((x + 1) / MARK.cols) ** 1.6) continue;
      cells.push(
        <rect
          key={`${x}.${y}`}
          x={x * MARK.pitch}
          y={y * MARK.pitch}
          width={MARK.cell}
          height={MARK.cell}
          opacity={0.35 + 0.65 * chance(y, x, seed + 7)}
        />,
      );
    }
  const [w, h] = [MARK.cols * MARK.pitch - (MARK.pitch - MARK.cell), MARK.rows * MARK.pitch - (MARK.pitch - MARK.cell)];
  return (
    <svg className="sec-mark" width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true" focusable="false">
      {cells}
    </svg>
  );
}

// a section opens with a dotted rule, its number and name, then the few figures that answer it
// tag: what the section is about when the page can show more than one thing, the picked competition's model
export function Section({
  id,
  meta,
  headline,
  tag,
  compact,
  info,
  tools,
  n,
  children,
}: {
  id: string;
  meta?: SectionMeta;
  // the section's number where the page numbers its sections itself
  n?: string;
  headline?: ReactNode;
  tag?: string;
  // one line under a rule: the number, the name and the competition in small capitals, the mark at the right
  compact?: boolean;
  // compact only: what the section shows, in a tooltip beside its name
  info?: ReactNode;
  // compact only: controls at the head's right end, where the mark would be
  tools?: ReactNode;
  children?: ReactNode;
}) {
  const found = meta ?? page.sections.find((x) => x.id === id)!;
  const s = n ? { ...found, n } : found;
  const tipId = useId();
  if (compact)
    return (
      <section className="sec compact" id={id} aria-labelledby={`${id}-h`}>
        <div className="sec-head">
          <span className="num">{s.n}</span>
          <div className="fig-title sec-title">
            <h2 id={`${id}-h`}>{s.title}</h2>
            {info ? (
              <>
                <button type="button" className="info" aria-describedby={tipId} aria-label={page.info}>
                  <Icon name="info" size={14} />
                </button>
                <div className="tip" id={tipId} role="tooltip">
                  {info}
                </div>
              </>
            ) : null}
          </div>
          {tag ? <span className="sec-tag">{tag}</span> : null}
          {tools ? <div className="sec-tools">{tools}</div> : s.n ? <SectionMark seed={Number(s.n) || 1} /> : null}
        </div>
        {headline ? <div className="headline">{headline}</div> : null}
        {children}
      </section>
    );
  return (
    <section className="sec" id={id} aria-labelledby={`${id}-h`}>
      <div className="sec-rule" aria-hidden="true">
        <span className="num">{s.n}</span>
      </div>
      <div className="sec-label">
        <h2 id={`${id}-h`}>{s.title}</h2>
        {tag ? <p className="sec-tag label">{tag}</p> : null}
        {s.n ? <SectionMark seed={Number(s.n) || 1} /> : null}
      </div>
      {headline ? <div className="headline">{headline}</div> : null}
      {children}
    </section>
  );
}
