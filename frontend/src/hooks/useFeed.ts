import { useContext } from "react";
import { FeedContext } from "../lib/feedContext";

export function useFeed() {
  const feed = useContext(FeedContext);
  if (!feed) throw new Error("useFeed outside FeedProvider");
  return feed;
}
