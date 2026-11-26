// Sorting and searching rows, independent of React.

export type Dir = "asc" | "desc";
export type Value = string | number | boolean | null | undefined;

// nulls always last, whichever way the column is sorted
export function sortRows<T>(rows: T[], value: (row: T) => Value, dir: Dir) {
  const sign = dir === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const x = value(a);
    const y = value(b);
    if (x == null && y == null) return 0;
    if (x == null) return 1;
    if (y == null) return -1;
    if (typeof x === "number" && typeof y === "number") return sign * (x - y);
    return sign * String(x).localeCompare(String(y), "en", { numeric: true });
  });
}

// every word of the query must appear in one of the row's fields
export function searchRows<T>(rows: T[], query: string, fields: (row: T) => Value[]) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return rows;
  return rows.filter((row) => {
    const text = fields(row)
      .filter((v) => v != null)
      .join(" ")
      .toLowerCase();
    return words.every((w) => text.includes(w));
  });
}
