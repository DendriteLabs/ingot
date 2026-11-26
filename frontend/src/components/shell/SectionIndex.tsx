import { useMemo, type MouseEvent, type ReactNode } from "react";
import page from "../../content/page.json";
import { useScrollSpy } from "../../hooks/useScrollSpy";
import type { SectionMeta } from "./Section";

// where you are on the page; sticky, the current section marked as you scroll
// a click scrolls to the part and leaves the address as it was, so the history is not a trail of anchors
function go(e: MouseEvent<HTMLAnchorElement>, id: string) {
  const el = document.getElementById(id);
  if (!el || e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
  e.preventDefault();
  el.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  if (window.location.hash) history.replaceState(null, "", window.location.pathname + window.location.search);
}

export function SectionIndex({ items = page.sections, note, top }: { items?: SectionMeta[]; note?: ReactNode; top?: ReactNode }) {
  const ids = useMemo(() => items.map((s) => s.id), [items]);
  const active = useScrollSpy(ids);
  return (
    <nav className="index" aria-label="Sections">
      {top}
      <ol>
        {items.map((s) => (
          <li key={s.id}>
            <a href={`#${s.id}`} aria-current={s.id === active} onClick={(e) => go(e, s.id)}>
              <span className="num">{s.n}</span>
              <span>{s.title}</span>
            </a>
          </li>
        ))}
      </ol>
      {note ? <p className="index-note">{note}</p> : null}
    </nav>
  );
}
