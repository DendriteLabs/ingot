// a round's state as a small square, like the squares that number the sections: solid brass for a live round, an
// outline in silver for a closed one, and the error colour while the feed cannot be reached
export function RoundMark({ state }: { state: "live" | "closed" | "stale" }) {
  return <i className={`round-mark ${state}`} aria-hidden="true" />;
}
