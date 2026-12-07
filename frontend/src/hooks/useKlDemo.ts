import { loadKlDemo } from "../lib/feed";
import { usePoll } from "./usePoll";

// the token by token passages: a fixed file, fetched once (and again until it arrives), kept for the next visit
export function useKlDemo() {
  return usePoll(loadKlDemo, null, "kl-demo");
}
