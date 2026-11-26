import { useCopy } from "../../hooks/useCopy";
import { Icon } from "./Icon";

export function CopyButton({ text, label, className = "copy-inline" }: { text: string; label: string; className?: string }) {
  const { copied, copy } = useCopy();
  return (
    <button
      type="button"
      className={className}
      onClick={() => void copy(text)}
      aria-label={copied ? "Copied" : label}
      title={copied ? "Copied" : label}
    >
      <Icon name={copied ? "check" : "copy"} size={13} />
    </button>
  );
}
