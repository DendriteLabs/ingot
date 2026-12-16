import { useRound } from "../../hooks/useRound";
import { roundFormat, roundModel, roundShort, roundSlug } from "../../lib/rounds";
import model from "../../content/model.json";

export function RoundSwitch({ dashboard = false }: { dashboard?: boolean }) {
  const { round, open, pick } = useRound();
  return (
    <nav className="model-switch" aria-label={dashboard ? "Competitions" : "Models"}>
      {open.map((q, i) => {
        const spec = model.rounds[q];
        const source = "originalGb" in spec ? spec.originalGb : "BF16";
        return (
          <a
            key={q}
            aria-current={round === q ? "true" : undefined}
            href={`${dashboard ? "/dashboard" : "/"}?round=${roundSlug(q)}`}
            onClick={(e) => {
              if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey || e.button !== 0) return;
              e.preventDefault();
              pick(q);
            }}
          >
            <svg width="26" height="28" viewBox="0 0 26 28" aria-hidden="true">
              {Array.from({ length: i + 2 }, (_, layer) => (
                <path key={layer} d={`M1 ${11 - i * 2 + layer * 4}l12 -6 12 6 -12 6Z`} />
              ))}
            </svg>
            <span className="model-long">{roundModel(q)}</span>
            <span className="model-short">{roundShort(q)}</span>
            <small>{!dashboard && "gb" in spec ? `${source} → ${spec.gb} GB` : roundFormat(q)}</small>
          </a>
        );
      })}
    </nav>
  );
}
