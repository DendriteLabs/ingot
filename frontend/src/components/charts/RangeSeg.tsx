import { Seg } from "../ui/Seg";
import { DAY } from "./style";

export type Range = "24h" | "7d" | "all";

const SPAN: Record<Range, number | null> = { "24h": DAY, "7d": 7 * DAY, all: null };

// the time window a range shows, in unix seconds; null shows everything
export const windowOf = (range: Range, now: number): [number, number] | null =>
  SPAN[range] == null ? null : [now / 1000 - SPAN[range]!, now / 1000];

// how much time a chart shows
export function RangeSeg({ value, onChange }: { value: Range; onChange: (r: Range) => void }) {
  return (
    <Seg
      label="Range"
      value={value}
      onChange={onChange}
      options={[
        { value: "24h", label: "24h" },
        { value: "7d", label: "7d" },
        { value: "all", label: "All" },
      ]}
    />
  );
}
