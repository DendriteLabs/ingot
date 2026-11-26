import { useEffect, useId, useRef, useState } from "react";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useNow } from "../../hooks/useNow";
import { useRound } from "../../hooks/useRound";
import { ago } from "../../lib/format";
import { roundLabel } from "../../lib/rounds";
import { statusParts } from "../../lib/status";
import { IngotMark } from "../ui/IngotMark";
import { RoundPop } from "./RoundPop";

const m = page.roundMenu;

// the round on now and its king, in a dashed outline like the mould under the hero's bar; its mark turns to the error
// colour when the feed is unreachable. A click opens the live round's numbers and every closed round, links only there
// viewing: the round on screen, so the list marks it: the live one, a closed one by its key, or the newest closed one
export function RoundMenu({ viewing }: { viewing: string }) {
  const { state } = useFeed();
  const now = useNow(5000);
  const feed = state.data;
  // the competition on screen (the dashboard's pick), else the first open one
  const { round: live } = useRound();
  const s = feed ? statusParts(feed, live) : null;
  // a round just opened holds its genesis, not a king: the button says so instead of naming the genesis
  const crowned = s?.crowned ?? false;
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const id = useId();

  // a click anywhere else or Escape closes it
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => !box.current?.contains(e.target as Node) && setOpen(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);

  return (
    <div className="round-menu" ref={box}>
      <button
        type="button"
        className="round-toggle"
        aria-label={m.more}
        aria-expanded={open}
        aria-controls={id}
        title={state.error ?? (feed ? `Feed updated ${ago(feed.updated_at, now)}` : m.connecting)}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="round-live">
          <IngotMark metal={state.error ? "stale" : "brass"} />
          {s ? (
            <span>
              <span className="round-label">{roundLabel(live)} · </span>
              {crowned ? (
                <>
                  King <span className="ink">{s.king}</span>
                </>
              ) : (
                m.noKing
              )}
            </span>
          ) : (
            <span>{state.error ? m.unreachable : m.connecting}</span>
          )}
        </span>
        {/* on a phone the arrow alone with the king; the list opens on a tap, the live round first */}
        <span className="round-more" aria-hidden="true">
          <span className="round-more-king">
            <IngotMark metal={state.error ? "stale" : "brass"} />
            <span className="ink">{s ? (crowned ? s.king : roundLabel(live)) : "…"}</span>
          </span>
        </span>
      </button>
      {open && feed ? <RoundPop id={id} feed={feed} live={live} viewing={viewing} onPick={() => setOpen(false)} /> : null}
    </div>
  );
}
