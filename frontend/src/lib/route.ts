// Which page an address shows: the start page, the finished models, the dashboard, one eval, or the archive of closed rounds.

export type Route =
  | { page: "start" }
  | { page: "models" }
  | { page: "dashboard" }
  | { page: "eval"; id: number }
  // a closed round by its quant (/archive/fp8); none picks the newest
  | { page: "archive"; round: string | null };

export const DASHBOARD = "/dashboard";
const MODELS = "/models";
const ARCHIVE = /^\/archive(?:\/([a-z0-9-]+))?$/;
const EVAL = /^\/eval\/(\d+)$/;
const clean = (pathname: string) => pathname.replace(/\/+$/, "") || "/";

// an address one of these pages answers, so a link to it can be followed in place
export function isPage(pathname: string): boolean {
  const path = clean(pathname);
  return path === "/" || path === DASHBOARD || path === MODELS || ARCHIVE.test(path) || EVAL.test(path);
}

export function routeOf(pathname: string): Route {
  const path = clean(pathname);
  if (path === DASHBOARD) return { page: "dashboard" };
  if (path === MODELS) return { page: "models" };
  const a = path.match(ARCHIVE);
  if (a) return { page: "archive", round: a[1] ?? null };
  const m = path.match(EVAL);
  return m ? { page: "eval", id: Number(m[1]) } : { page: "start" };
}
