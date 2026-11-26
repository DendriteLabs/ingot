import type { ReactNode } from "react";
import type { Dir } from "../../lib/table";

export interface HeadCol {
  key: string;
  label: ReactNode;
  right?: boolean;
  sortable?: boolean;
  title?: string;
  className?: string;
}

// the header row of a sortable table
export function SortHead({ cols, sort, onSort }: { cols: HeadCol[]; sort: { key: string; dir: Dir }; onSort: (key: string) => void }) {
  return (
    <thead>
      <tr>
        {cols.map((c) => {
          const on = sort.key === c.key;
          return (
            <th
              key={c.key}
              className={[c.right ? "r" : "", c.className ?? ""].join(" ").trim() || undefined}
              aria-sort={on ? (sort.dir === "asc" ? "ascending" : "descending") : undefined}
              title={c.title}
            >
              {c.sortable ? (
                <button type="button" className={`sort${on ? " on" : ""}`} onClick={() => onSort(c.key)}>
                  {c.label}
                  <span className="arrow" aria-hidden="true">
                    {on ? (sort.dir === "asc" ? "↑" : "↓") : ""}
                  </span>
                </button>
              ) : (
                c.label
              )}
            </th>
          );
        })}
      </tr>
    </thead>
  );
}
