import { minerUrl, shortKey } from "../../lib/format";
import { CopyButton } from "./CopyButton";

// a short hotkey linking to the miner on taomarketcap; the full key copies
export function Hotkey({ hotkey, netuid }: { hotkey: string | null; netuid: number }) {
  if (!hotkey) return <span className="muted">—</span>;
  return (
    <span className="num">
      <a href={minerUrl(netuid, hotkey)} target="_blank" rel="noopener" title={hotkey} className="soft">
        {shortKey(hotkey)}
      </a>
      <CopyButton text={hotkey} label="Copy hotkey" />
    </span>
  );
}
