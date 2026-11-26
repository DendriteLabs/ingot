import type { CSSProperties } from "react";

export function Loading({ height = 160 }: { height?: number }) {
  return <div className="loading" style={{ "--h": `${height}px` } as CSSProperties} aria-hidden="true" />;
}
