import type { ReactNode } from "react";

export interface Stat {
  label: string;
  value: ReactNode;
  note?: ReactNode;
  // a layout or tone for this one value
  className?: string;
}

// a section's answer at a glance: a few large values, each with its label and one short note;
// a variant (className) can lay them out differently, e.g. the first one large
export function Stats({ items, className }: { items: Stat[]; className?: string }) {
  return (
    <dl className={className ? `stats ${className}` : "stats"}>
      {items.map((s) => (
        <div key={s.label} className={s.className}>
          <dt>{s.label}</dt>
          <dd>{s.value}</dd>
          {s.note ? <dd className="stat-note">{s.note}</dd> : null}
        </div>
      ))}
    </dl>
  );
}
