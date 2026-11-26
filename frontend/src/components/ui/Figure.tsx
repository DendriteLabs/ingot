import { useId, type ReactNode } from "react";
import page from "../../content/page.json";
import { Icon } from "./Icon";

// a numbered figure: its label with what it shows in a tooltip, controls, then the content on a dotted panel
export function Figure({
  id,
  label,
  tools,
  caption,
  children,
  className = "",
  panel = true,
}: {
  id?: string;
  label: string;
  tools?: ReactNode;
  caption?: ReactNode;
  children: ReactNode;
  className?: string;
  panel?: boolean;
}) {
  const tipId = useId();
  return (
    <figure className={`fig ${className}`} id={id}>
      <div className="fig-head">
        <div className="fig-title">
          <div className="label">{label}</div>
          {caption ? (
            <>
              <button type="button" className="info" aria-describedby={tipId} aria-label={page.info}>
                <Icon name="info" size={14} />
              </button>
              <div className="tip" id={tipId} role="tooltip">
                {caption}
              </div>
            </>
          ) : null}
        </div>
        {tools ? <div className="fig-tools">{tools}</div> : null}
      </div>
      {panel ? <div className="fig-body">{children}</div> : children}
    </figure>
  );
}
