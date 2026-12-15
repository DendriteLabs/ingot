import { useEffect, useId, useRef, useState } from "react";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useNow } from "../../hooks/useNow";
import { useRound } from "../../hooks/useRound";
import { ago } from "../../lib/format";
import { roundModel, roundTiny } from "../../lib/rounds";
import { statusParts } from "../../lib/status";
import { fill } from "../../lib/text";
import { RoundMark } from "../ui/RoundMark";
import { RoundPop } from "./RoundPop";

const m = page.roundMenu;

// the competition picked and its king, by the model's name as the cards and the sections have it, in a dashed
// outline like the mould under the hero's bar; its mark turns to the error
// colour when the feed is unreachable. A click opens the live round's numbers and every closed round, links only there
// viewing: the round on screen, so the list marks it: the live one, a closed one by its key, or the newest closed one
// here: the page an open competition is picked on, the start page or the dashboard
export function RoundMenu({ viewing, here }: { viewing: string; here: string }) {
  const { state } = useFeed();
  const now = useNow(5000);
  const feed = state.data;
  // the competition on screen (the dashboard's pick), else the first open one
  const { round: live } = useRound();
  const s = feed ? statusParts(feed, live) : null;
  // a round just opened holds its genesis, not a king: the button says so instead of naming the genesis
  const crowned = s?.crowned ?? false;
  const stale =
    state.error && state.at
      ? fill(m.stale, {
          time: `${new Date(state.at).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone: "UTC", hour12: false })} UTC`,
        })
      : null;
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
        title={stale ?? state.error ?? (feed ? `Feed updated ${ago(feed.updated_at, now)}` : m.connecting)}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="round-live">
          <RoundMark state={state.error ? "stale" : "live"} />
          {s ? (
            <span>
              <span className="round-label">{roundModel(live)} · </span>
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
          {/* the feed is down but the page still shows what it last had: how old that is, beside the name */}
          {s && stale ? <span className="round-stale">{stale}</span> : null}
        </span>
        {/* on a phone the model's size and the king's numeral with the arrow; the list opens on a tap */}
        <span className="round-more" aria-hidden="true">
          <span className={state.error ? "round-more-king stale" : "round-more-king"}>
            <RoundMark state={state.error ? "stale" : "live"} />
            <span>
              <span className={crowned ? "round-more-size" : undefined}>
                {s ? `${roundTiny(live)}${crowned ? " · " : ""}` : ""}
              </span>
              <span className="ink">{s ? (crowned ? s.king : "") : state.error ? m.offline : "…"}</span>
            </span>
          </span>
        </span>
      </button>
      {feed ? (
        <RoundPop
          id={id}
          open={open}
          feed={feed}
          live={live}
          viewing={viewing}
          here={here}
          onPick={() => setOpen(false)}
        />
      ) : null}
    </div>
  );
}
