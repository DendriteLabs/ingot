import { useEffect, useState } from "react";
import { PREVIEW_PARAM } from "../lib/datasets";
import { isPage, routeOf, type Route } from "../lib/route";

// open an address from code (a chart, a table row): one of the site's pages in place, anything else as usual
export function go(href: string) {
  const url = new URL(href, window.location.href);
  if (url.origin !== window.location.origin || !isPage(url.pathname)) return void (window.location.href = href);
  // a preview asked for in the address stays on while moving between the site's pages
  const preview = new URLSearchParams(window.location.search).get(PREVIEW_PARAM);
  if (preview && !url.searchParams.has(PREVIEW_PARAM)) url.searchParams.set(PREVIEW_PARAM, preview);
  window.history.pushState(null, "", url.pathname + url.search + url.hash);
  if (!url.hash) window.scrollTo(0, 0);
  window.dispatchEvent(new PopStateEvent("popstate"));
}

// a link to one of the site's own pages is followed in place, without loading the site again: the feed, fonts and
// styles stay, and nothing flashes between pages. Back and forward work as before; files and other sites load as usual
export function useRoute(): { route: Route; path: string } {
  const [path, setPath] = useState(window.location.pathname);
  useEffect(() => {
    const sync = () => setPath(window.location.pathname);
    const follow = (e: MouseEvent) => {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      const a = e.target instanceof Element ? e.target.closest("a[href]") : null;
      if (!(a instanceof HTMLAnchorElement) || (a.target && a.target !== "_self") || a.hasAttribute("download")) return;
      const url = new URL(a.href);
      if (url.origin !== window.location.origin || !isPage(url.pathname)) return;
      const here = url.pathname === window.location.pathname && url.search === window.location.search;
      // a part of this page: the browser scrolls to it
      if (here && url.hash) return;
      e.preventDefault();
      if (here) window.scrollTo(0, 0);
      // a #part is found by the page once it has drawn it
      else go(url.href);
    };
    window.addEventListener("popstate", sync);
    document.addEventListener("click", follow);
    return () => {
      window.removeEventListener("popstate", sync);
      document.removeEventListener("click", follow);
    };
  }, []);
  return { route: routeOf(path), path };
}
