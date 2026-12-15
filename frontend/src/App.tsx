import { useEffect } from "react";
import { DuelsSection } from "./components/sections/DuelsSection";
import { KingsSection } from "./components/sections/KingsSection";
import { MethodSection } from "./components/sections/MethodSection";
import { OriginalSection } from "./components/sections/OriginalSection";
import { EvalPage } from "./components/eval/EvalPage";
import { FeedProvider } from "./components/shell/FeedProvider";
import { Footer } from "./components/shell/Footer";
import { Header } from "./components/shell/Header";
import { RoundHead } from "./components/shell/RoundHead";
import { ArchivePage } from "./components/archive/ArchivePage";
import { StartPage } from "./components/start/StartPage";
import page from "./content/page.json";
import { useFeed } from "./hooks/useFeed";
import { useHashScroll } from "./hooks/useHashScroll";
import { useRound } from "./hooks/useRound";
import { useRoute } from "./hooks/useRoute";
import { rotationOf } from "./lib/teacher";

// four pages: the start page, the dashboard, one eval at /eval/<id>, and a closed round at /archive/<round>;
// the start page takes its title from its hero (the live round), an eval from the eval
const TITLES: Record<string, string> = { dashboard: page.titles.dashboard, archive: page.titles.archive };

function Dashboard() {
  const { state } = useFeed();
  const { round } = useRound();
  useHashScroll(state.data != null);
  // a competition whose original moves on opens with it, and the sections after it count on from there
  const first = rotationOf(round) ? 1 : 0;
  const n = (i: number) => String(i + first).padStart(2, "0");
  return (
    <div className="shell wide">
      <main id="main">
        <RoundHead />
        {first ? <OriginalSection round={round} n={n(0)} /> : null}
        <KingsSection n={n(1)} />
        <DuelsSection n={n(2)} />
        <MethodSection n={n(3)} />
      </main>
    </div>
  );
}

export function App() {
  const { route, path } = useRoute();
  useEffect(() => {
    // the start page and an eval set their own titles
    if (TITLES[route.page]) document.title = TITLES[route.page];
  }, [route.page]);
  return (
    <FeedProvider>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Header page={route.page} round={route.page === "archive" ? route.round : null} />
      {route.page === "eval" ? (
        <EvalPage key={path} id={route.id} />
      ) : route.page === "dashboard" ? (
        <Dashboard />
      ) : route.page === "archive" ? (
        <ArchivePage key={path} round={route.round} />
      ) : (
        <StartPage />
      )}
      <Footer />
    </FeedProvider>
  );
}
