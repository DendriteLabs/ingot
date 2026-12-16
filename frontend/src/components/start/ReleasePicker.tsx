import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import type { Release } from "../../lib/releases";
import { Icon } from "../ui/Icon";

export function ReleasePicker({ releases, selected, onPick }: {
  releases: Release[];
  selected: Release;
  onPick: (id: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const id = useId();
  useEffect(() => {
    if (!open) return;
    const menu = list.current!;
    const selected = menu.querySelector<HTMLElement>('[aria-selected="true"]');
    if (selected) {
      menu.scrollTop = selected.offsetTop - menu.clientHeight / 2;
      selected.focus({ preventScroll: true });
    }
    const outside = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [open]);

  const close = () => {
    setOpen(false);
    trigger.current?.focus({ preventScroll: true });
  };
  const navigate = (e: KeyboardEvent) => {
    if (e.key === "Escape") return close();
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    if (!open) return setOpen(true);
    const options = Array.from(list.current!.querySelectorAll("button"));
    const at = options.indexOf(document.activeElement as HTMLButtonElement);
    const next = e.key === "Home" ? 0 : e.key === "End" ? options.length - 1 : at + (e.key === "ArrowDown" ? 1 : -1);
    options[next]?.focus();
  };
  return (
    <div
      className="release-picker" ref={root} onKeyDown={navigate}
      onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}
    >
      <button
        type="button" ref={trigger} className="release-toggle" aria-label={`Model release, ${selected.king.name}`}
        aria-expanded={open} aria-haspopup="listbox" aria-controls={open ? id : undefined}
        onClick={() => setOpen(!open)}
      >
        {selected.king.name}
        {selected === releases[0] && <small>Latest</small>}
        <i aria-hidden="true" />
      </button>
      {open && (
        <div className="release-menu" ref={list} id={id} role="listbox" aria-label="Model release">
          <div className="release-columns label" aria-hidden="true">
            <span>Release</span><span>Tests</span><span>KL</span>
          </div>
          {releases.map(({ king, done, total, heldKL, duelKL }, i) => {
            const hasKL = heldKL != null || duelKL != null;
            return (
              <button
                key={king.id} type="button" role="option" tabIndex={-1}
                aria-selected={king.id === selected.king.id}
                aria-label={`${king.name}${i === 0 ? ", latest" : ""}, ${done} of ${total} tests, KL ${hasKL ? "available" : "pending"}`}
                onClick={() => { onPick(king.id); close(); }}
              >
                <span>{king.name}{i === 0 && <small>Latest</small>}</span>
                <span className="num">{done}/{total}</span>
                <span title={heldKL != null ? "Held-out KL" : hasKL ? "Duel KL" : "Pending"}>
                  {hasKL ? <Icon name="check" size={16} /> : "—"}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
