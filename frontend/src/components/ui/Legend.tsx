import type { ReactNode } from "react";

// a chart's legend that holds its height while the pointer moves: what it shows now, laid over hidden copies of
// the widest things it can show, so a longer reading never pushes the chart down
export function Legend({ children, widest = [] }: { children: ReactNode; widest?: ReactNode[] }) {
  return (
    <div className="legend-box">
      {widest.map((w, i) => (
        <div key={i} className="legend sizer" aria-hidden="true">
          {w}
        </div>
      ))}
      <div className="legend">{children}</div>
    </div>
  );
}
