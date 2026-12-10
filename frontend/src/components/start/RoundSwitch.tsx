import start from "../../content/start.json";
import { useRound } from "../../hooks/useRound";
import { roundModel } from "../../lib/rounds";
import { Seg } from "../ui/Seg";

// the hero's switch on a phone: the open competitions by their models' names in one row, one picked. The same pick
// as the cards and the header's menu
export function RoundSwitch({ className = "" }: { className?: string }) {
  const { round, open, pick } = useRound();
  return (
    <div className={`round-switch ${className}`}>
      <Seg
        label={start.switch.label}
        value={round}
        onChange={pick}
        options={open.map((q) => ({ value: q, label: roundModel(q) }))}
      />
    </div>
  );
}
