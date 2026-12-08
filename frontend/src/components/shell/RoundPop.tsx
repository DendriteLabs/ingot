import { openRounds, roundFormat, roundModel, roundSlug } from "../../lib/rounds";
import { RoundMark } from "../ui/RoundMark";
import type { FeedState, Quant } from "../../types/feed";

// under the round button: the open competitions, each as its model in its weight format. One that ends drops out on its own,
// from the feed. Always in the page, so it can fade in and out; hidden from sight and reach while closed
export function RoundPop({
  id,
  open,
  feed,
  live,
  viewing,
  here,
  onPick,
}: {
  id: string;
  open: boolean;
  feed: FeedState;
  live: Quant;
  viewing: string;
  // the page an open competition's link picks it on
  here: string;
  onPick: () => void;
}) {
  const rounds = openRounds(feed);
  return (
    <div className={open ? "round-pop open" : "round-pop"} id={id} aria-hidden={!open}>
      <ul>
        {rounds.map((q) => (
          <li key={q}>
            {/* named in full, the first one too: an address without a round means the one last picked */}
            <a
              href={`${here}?round=${roundSlug(q)}`}
              onClick={onPick}
              aria-current={viewing === "live" && q === live ? "page" : undefined}
            >
              <RoundMark state="live" />
              <span className="round-pop-model">
                {roundModel(q)} <span className="round-pop-format">in {roundFormat(q).toLowerCase()}</span>
              </span>
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}
