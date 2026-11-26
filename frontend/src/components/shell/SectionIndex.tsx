import { useMemo, type MouseEvent, type ReactNode } from "react";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useRound } from "../../hooks/useRound";
import { useScrollSpy } from "../../hooks/useScrollSpy";
import { roundLabel } from "../../lib/rounds";
import type { SectionMeta } from "./Section";

// where you are on the page; sticky, the current section marked as you scroll, its parts one click away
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
  const { state } = useFeed();
  const { round, open } = useRound();
  // the queue's length next to its link, so a miner sees it without scrolling
  const counts: Record<string, number | undefined> = { queue: state.data?.queue.rows.length };
  // parts that live on another page: the newest finished eval
  const latest = state.data?.history.find((d) => d.finished_at)?.id;
  const pages: Record<string, string | undefined> = { "latest-eval": latest != null ? `${page.links.evalPage}${latest}` : undefined };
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
            {s.subs?.length ? (
              <ul className="index-subs">
                {s.subs.map((x) =>
                  x.id in pages ? (
                    pages[x.id] ? (
                      <li key={x.id}>
                        <a className="to-page" href={pages[x.id]}>
                          {x.title} →
                        </a>
                      </li>
                    ) : null
                  ) : (
                    <li key={x.id}>
                      <a href={`#${x.id}`} onClick={(e) => go(e, x.id)}>
                        {x.title}
                        {counts[x.id] ? <span className="count num">{counts[x.id]}</span> : null}
                      </a>
                    </li>
                  ),
                )}
              </ul>
            ) : null}
          </li>
        ))}
      </ol>
      <p className="index-note">
        {note ?? (
          <>
            Subnet {state.data?.netuid ?? 97}
            <br />
            {roundLabel(round)} round · {open.includes(round) ? "open" : "closed"}
          </>
        )}
      </p>
    </nav>
  );
}
