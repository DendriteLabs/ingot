import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import start from "../../content/start.json";

export interface PickOption {
  name: string;
  label: string;
  // the estimated AA Intelligence Index, and a note such as "recommended"
  aa: number | null;
  note?: string;
}

const t = start.bench.picker;
const fmt = (aa: number | null) => (aa == null ? "—" : `≈${Math.round(aa)}`);

// the king to compare, each with its estimated AA index as a bar on the original's scale, as theingot.ai lists them
export function KingPicker({
  options,
  value,
  onChange,
  top,
}: {
  options: PickOption[];
  value: string | null;
  onChange: (name: string) => void;
  // the original's AA index, the bars' full width; null where the round has no AA estimate
  top: number | null;
}) {
  const [open, setOpen] = useState(false);
  const [at, setAt] = useState(0);
  const box = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const btn = useRef<HTMLButtonElement>(null);
  const id = useId();
  const current = options.find((o) => o.name === value) ?? null;

  // a click anywhere else closes it
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => !box.current?.contains(e.target as Node) && setOpen(false);
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, [open]);

  const show = () => {
    setAt(
      Math.max(
        0,
        options.findIndex((o) => o.name === value),
      ),
    );
    setOpen(true);
    requestAnimationFrame(() => list.current?.focus());
  };
  const choose = (i: number) => {
    const o = options[i];
    if (o) onChange(o.name);
    setOpen(false);
    btn.current?.focus();
  };
  const onKey = (e: KeyboardEvent<HTMLUListElement>) => {
    const move = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (move) {
      e.preventDefault();
      setAt((i) => Math.min(options.length - 1, Math.max(0, i + move)));
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      choose(at);
    } else if (e.key === "Escape") {
      setOpen(false);
      btn.current?.focus();
    } else if (e.key === "Tab") setOpen(false);
  };

  return (
    <div className="picker" ref={box}>
      <button
        type="button"
        className="picker-btn"
        ref={btn}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={current ? `${t.label}: ${current.label}` : t.label}
        onClick={() => (open ? setOpen(false) : show())}
      >
        {current ? (
          <>
            {current.label}
            {top != null ? <span className="muted"> · {fmt(current.aa)} AA</span> : null}
          </>
        ) : (
          t.label
        )}
      </button>
      {open ? (
        <div className="picker-pop">
          <div className="picker-head" id={`${id}-head`}>
            {top != null ? t.head : t.label}
          </div>
          <ul
            ref={list}
            role="listbox"
            tabIndex={-1}
            aria-labelledby={`${id}-head`}
            aria-activedescendant={`${id}-${at}`}
            onKeyDown={onKey}
          >
            {options.map((o, i) => (
              <li
                key={o.name}
                id={`${id}-${i}`}
                role="option"
                aria-selected={o.name === value}
                className={i === at ? "on" : undefined}
                onPointerEnter={() => setAt(i)}
                onClick={() => choose(i)}
              >
                <span className="picker-name">
                  {o.label}
                  {o.note ? <small> · {o.note}</small> : null}
                </span>
                {top != null ? (
                  <>
                    <i className="picker-bar" aria-hidden="true">
                      <i style={{ width: `${o.aa == null ? 0 : Math.min(100, (100 * o.aa) / top)}%` }} />
                    </i>
                    <span className="num">{fmt(o.aa)}</span>
                  </>
                ) : null}
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
