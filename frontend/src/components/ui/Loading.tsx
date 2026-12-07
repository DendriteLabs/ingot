import { useContext, useEffect, useState, type CSSProperties } from "react";
import page from "../../content/page.json";
import { FeedContext } from "../../lib/feedContext";

// how long a placeholder shimmers before it says what it is waiting for
const QUIET_MS = 4000;

// a placeholder the size of what will stand there. One that lasts turns into a quiet line in the same frame: still
// loading, or, when the request failed and is being asked again, that. failed: the caller's own request failed;
// without it the feed's state decides
// phone: the height on a phone, where the same content stacks taller
export function Loading({ height = 160, phone, failed }: { height?: number; phone?: number; failed?: boolean }) {
  const feed = useContext(FeedContext);
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = window.setTimeout(() => setSlow(true), QUIET_MS);
    return () => window.clearTimeout(timer);
  }, []);
  const down = failed ?? (feed ? feed.state.error != null || feed.bench.error != null : false);
  const style = { "--h": `${height}px`, "--h-phone": `${phone ?? height}px` } as CSSProperties;
  if (!slow && !down) return <div className="loading" style={style} aria-hidden="true" />;
  return (
    <div className="loading said" style={style} role="status">
      {down ? page.loading.failed : page.loading.slow}
    </div>
  );
}
