// the logo's three bars as a small mark: brass for the live round, silver for a closed one (the colours of the bar
// under the hero and in the archive), and the error colour when the feed is unreachable
export function IngotMark({ metal }: { metal: "brass" | "silver" | "stale" }) {
  return (
    <span className={`ingot-mark ${metal}`} aria-hidden="true">
      <i />
      <i />
      <i />
    </span>
  );
}
