import page from "../../content/page.json";
import { Icon } from "../ui/Icon";
import { RoundMenu } from "./RoundMenu";
import { ThemeToggle } from "./ThemeToggle";

// an eval and a closed round belong to the dashboard
const current = (page: string) => (page === "eval" || page === "archive" ? "dashboard" : page);

// the logo, the pages, the community and the theme; on the dashboard's pages also the round on now with its king and
// every closed round under it (the start page tells its own story). llms.txt is in the footer, and a phone leaves the
// community links to the footer too
export function Header({ page: at, round }: { page: string; round: string | null }) {
  return (
    <header className="header">
      <div className="header-row">
        <a href="/" aria-label="Ingot, the start page">
          <img className="logo on-light" src="/brand/ingot-black.svg" alt="Ingot" width="100" height="18" />
          <img className="logo on-dark" src="/brand/ingot-white.svg" alt="" width="100" height="18" />
        </a>
        <nav className="pages" aria-label="Pages">
          {page.nav.map((n) => (
            <a key={n.page} href={n.href} aria-current={current(at) === n.page ? "page" : undefined}>
              {n.label}
            </a>
          ))}
        </nav>
        <div className="header-end">
          {at === "start" ? null : <RoundMenu viewing={at === "archive" ? (round ?? "closed") : "live"} />}
          <nav className="elsewhere" aria-label="Elsewhere">
            <a className="icon-btn" href={page.links.github} target="_blank" rel="noopener" aria-label="GitHub" title="GitHub">
              <Icon name="github" size={16} />
            </a>
            <a className="icon-btn" href={page.links.discord} target="_blank" rel="noopener" aria-label="Discord" title="Bittensor Discord">
              <Icon name="discord" size={16} />
            </a>
            <a className="icon-btn" href={page.links.x} target="_blank" rel="noopener" aria-label="X" title="@IngotSubnet on X">
              <Icon name="x" size={14} />
            </a>
          </nav>
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
