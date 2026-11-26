import type { MouseEvent } from "react";
import page from "../../content/page.json";
import { setQueryParam } from "../../hooks/useQueryParam";

// on the dashboard itself the miner opens in place, without reloading the page; elsewhere the link loads it
function openHere(e: MouseEvent<HTMLAnchorElement>, uid: number) {
  if (window.location.pathname !== page.links.dashboard || e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
  e.preventDefault();
  setQueryParam("miner", String(uid));
  document.getElementById("miner")?.scrollIntoView({ block: "start" });
}

// a uid that opens the miner's timeline on the dashboard; the hotkey shows on hover
export function MinerLink({ uid, hotkey }: { uid: number | null; hotkey?: string | null }) {
  if (uid == null) return <span className="muted">—</span>;
  return (
    <a
      className="miner-link num"
      href={`${page.links.dashboard}?miner=${uid}#miner`}
      title={hotkey ?? `uid ${uid}`}
      onClick={(e) => openHere(e, uid)}
    >
      {uid}
    </a>
  );
}
