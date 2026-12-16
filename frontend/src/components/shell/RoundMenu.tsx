import { useEffect, useId, useRef, useState } from "react";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { useRound } from "../../hooks/useRound";
import { roundModel, roundTiny } from "../../lib/rounds";
import { currentCrowns, numeral } from "../../lib/kings";
import { fill } from "../../lib/text";
import { RoundMark } from "../ui/RoundMark";
import { RoundPop } from "./RoundPop";

const m = page.roundMenu;

export function RoundMenu({ viewing, here }: { viewing: string; here: string }) {
  const { state } = useFeed();
  const feed = state.data;
  // the competition on screen (the dashboard's pick), else the first open one
  const { round: live } = useRound();
  const king = feed && currentCrowns(feed.kings, live).at(-1);
  const number = king && numeral(king.name, live);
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
        title={stale ?? state.error ?? (feed ? m.more : m.connecting)}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="round-live">
          <RoundMark state={state.error ? "stale" : "live"} />
          {feed ? (
            <span>
              <span className="round-label">{roundModel(live)} · </span>
              {king ? (
                <>
                  King <span className="ink">{number}</span>
                </>
              ) : (
                m.noKing
              )}
            </span>
          ) : (
            <span>{state.error ? m.unreachable : m.connecting}</span>
          )}
          {/* the feed is down but the page still shows what it last had: how old that is, beside the name */}
          {feed && stale ? <span className="round-stale">{stale}</span> : null}
        </span>
        {/* on a phone the model's size and the king's numeral with the arrow; the list opens on a tap */}
        <span className="round-more" aria-hidden="true">
          <span className={state.error ? "round-more-king stale" : "round-more-king"}>
            <RoundMark state={state.error ? "stale" : "live"} />
            <span>
              <span className={king ? "round-more-size" : undefined}>
                {feed ? `${roundTiny(live)}${king ? " · " : ""}` : ""}
              </span>
              <span className="ink">{feed ? (king ? number : "") : state.error ? m.offline : "…"}</span>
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
