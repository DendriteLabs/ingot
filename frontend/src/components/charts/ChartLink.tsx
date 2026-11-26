import { useEffect, useRef, type ReactNode } from "react";
import { go } from "../../hooks/useRoute";

// how long a click waits to see it is not the first half of a double-click
const DOUBLE_MS = 250;

// a chart whose click opens the page of what its legend reads now; a drag zooms instead, a double-click resets the zoom
export function ChartLink({ href, children }: { href: string | null; children: ReactNode }) {
  const down = useRef<number | null>(null);
  const pending = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(pending.current), []);
  return (
    <div
      className={href ? "chart-link" : undefined}
      onMouseDown={(e) => (down.current = e.clientX)}
      onClick={(e) => {
        window.clearTimeout(pending.current);
        if (!href || e.detail > 1 || down.current == null || Math.abs(e.clientX - down.current) >= 4) return;
        pending.current = window.setTimeout(() => go(href), DOUBLE_MS);
      }}
    >
      {children}
    </div>
  );
}
