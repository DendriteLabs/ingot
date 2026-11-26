import { useMemo, useState } from "react";
import { searchRows, sortRows, type Dir, type Value } from "../lib/table";

export interface Column<T> {
  key: string;
  value: (row: T) => Value;
  // the direction a first click sorts in: numbers and times read best high to low
  first?: Dir;
}

export interface TableOptions<T> {
  columns: Column<T>[];
  search: (row: T) => Value[];
  initial: { key: string; dir: Dir };
  pageSize?: number;
}

// search, sort and "show more" over rows; the component only renders what this returns
export function useTable<T>(rows: T[], { columns, search, initial, pageSize = 25 }: TableOptions<T>) {
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState(initial);
  const [limit, setLimit] = useState(pageSize);

  const found = useMemo(() => searchRows(rows, query, search), [rows, query, search]);
  const sorted = useMemo(() => {
    const col = columns.find((c) => c.key === sort.key);
    return col ? sortRows(found, col.value, sort.dir) : found;
  }, [found, columns, sort]);

  const sortBy = (key: string) =>
    setSort((s) => {
      if (s.key === key) return { key, dir: s.dir === "asc" ? "desc" : "asc" };
      return { key, dir: columns.find((c) => c.key === key)?.first ?? "desc" };
    });

  return {
    query,
    setQuery: (q: string) => {
      setQuery(q);
      setLimit(pageSize);
    },
    sort,
    sortBy,
    rows: sorted.slice(0, limit),
    total: rows.length,
    matched: sorted.length,
    more: sorted.length > limit ? () => setLimit((n) => n + pageSize) : null,
  };
}
