import { useCountUp } from "../../hooks/useCountUp";

interface Props {
  value: number | null;
  prefix?: string;
  suffix?: string;
}

// a number that counts up from zero when it comes into view, with a line under its tile that fills as it counts
export function CountUp({ value, prefix = "", suffix = "" }: Props) {
  const { ref, p } = useCountUp<HTMLSpanElement>(value != null);
  return (
    <>
      <span ref={ref} className="count-up">
        {value == null ? "—" : `${prefix}${Math.round(value * p)}${suffix}`}
      </span>
      <i className="count-fill" style={{ transform: `scaleX(${p})` }} aria-hidden="true" />
    </>
  );
}
