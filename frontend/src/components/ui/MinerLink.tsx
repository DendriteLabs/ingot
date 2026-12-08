// a uid in the duels and the queue, its hotkey on hover
export function MinerLink({ uid, hotkey }: { uid: number | null; hotkey?: string | null }) {
  if (uid == null) return <span className="muted">—</span>;
  return (
    <span className="miner-link num" title={hotkey ?? `uid ${uid}`}>
      {uid}
    </span>
  );
}
