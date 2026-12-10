import { useCountUp } from "../../hooks/useCountUp";

interface Props {
  value: number | null;
  prefix?: string;
  suffix?: string;
  // decimal places shown
  digits?: number;
}

// a number that counts up from zero when it comes into view, with a line under its tile that fills as it counts
export function CountUp({ value, prefix = "", suffix = "", digits = 0 }: Props) {
  const { ref, p } = useCountUp<HTMLSpanElement>(value != null);
  return (
    <>
      <span ref={ref} className="count-up">
        {value == null ? "—" : `${prefix}${(value * p).toFixed(digits)}${suffix}`}
      </span>
      <i className="count-fill" style={{ transform: `scaleX(${p})` }} aria-hidden="true" />
    </>
  );
}
