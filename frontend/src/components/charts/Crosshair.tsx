import type { ReactNode } from "react";

// a vertical line under the pointer, at x in % of the chart's width; with a reading when it is not on a mark
export function Crosshair({ x, reading }: { x: number; reading?: ReactNode }) {
  return (
    <>
      <i className="crosshair" style={{ left: `${x}%` }} aria-hidden="true" />
      {reading != null ? (
        <span className={`crosshair-tip${x > 80 ? " left" : ""}`} style={{ left: `${x}%` }} aria-hidden="true">
          {reading}
        </span>
      ) : null}
    </>
  );
}
