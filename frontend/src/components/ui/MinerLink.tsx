import page from "../../content/page.json";
import { minerUrl } from "../../lib/format";
import { fill } from "../../lib/text";

// a uid in the duels and the queue: a link to its hotkey's miner page on taomarketcap, like the hotkey beside it
export function MinerLink({ uid, hotkey, netuid }: { uid: number | null; hotkey?: string | null; netuid: number }) {
  if (uid == null) return <span className="muted">—</span>;
  if (!hotkey) return <span className="num">{uid}</span>;
  return (
    <a
      className="miner-link num"
      href={minerUrl(netuid, hotkey)}
      target="_blank"
      rel="noopener"
      title={fill(page.duels.minerTitle, { hotkey })}
    >
      {uid}
    </a>
  );
}
