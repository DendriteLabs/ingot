import type { ReactNode } from "react";
import page from "../../content/page.json";

export interface SectionMeta {
  id: string;
  n: string;
  title: string;
  subs?: { id: string; title: string }[];
}

// a section opens with a dotted rule, its number and name, then the few figures that answer it
export function Section({ id, meta, headline, children }: { id: string; meta?: SectionMeta; headline?: ReactNode; children?: ReactNode }) {
  const s = meta ?? page.sections.find((x) => x.id === id)!;
  return (
    <section className="sec" id={id} aria-labelledby={`${id}-h`}>
      <div className="sec-rule" aria-hidden="true">
        <span className="num">{s.n}</span>
      </div>
      <div className="sec-label">
        <h2 id={`${id}-h`}>{s.title}</h2>
      </div>
      {headline ? <div className="headline">{headline}</div> : null}
      {children}
    </section>
  );
}
