import { useEffect } from "react";
import { DuelsSection } from "./components/sections/DuelsSection";
import { RewardsSection } from "./components/sections/RewardsSection";
import { MethodSection } from "./components/sections/MethodSection";
import { OriginalSection } from "./components/sections/OriginalSection";
import { EvalPage } from "./components/eval/EvalPage";
import { FeedProvider } from "./components/shell/FeedProvider";
import { Footer } from "./components/shell/Footer";
import { Header } from "./components/shell/Header";
import { RoundHead } from "./components/shell/RoundHead";
import { ArchivePage } from "./components/archive/ArchivePage";
import { ModelsPage } from "./components/models/ModelsPage";
import { StartPage } from "./components/start/StartPage";
import page from "./content/page.json";
import { useFeed } from "./hooks/useFeed";
import { useHashScroll } from "./hooks/useHashScroll";
import { useRound } from "./hooks/useRound";
import { useRoute } from "./hooks/useRoute";
import { rotationOf } from "./lib/teacher";

// five pages: the start page, the finished models, the dashboard, one eval at /eval/<id>, and a closed round at /archive/<round>;
// the start page takes its title from its hero (the live round), an eval from the eval
const TITLES: Record<string, string> = { dashboard: page.titles.dashboard, models: page.titles.models, archive: page.titles.archive };

function Dashboard() {
  const { state } = useFeed();
  const { round } = useRound();
  useHashScroll(state.data != null);
  return (
    <div className="shell wide">
      <main id="main">
        <RoundHead />
        <DuelsSection n="01" />
        <RewardsSection n="02" />
        {rotationOf(round) && <OriginalSection round={round} n="03" />}
        <MethodSection n={rotationOf(round) ? "04" : "03"} />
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
      ) : route.page === "models" ? (
        <ModelsPage />
      ) : route.page === "archive" ? (
        <ArchivePage key={path} round={route.round} />
      ) : (
        <StartPage />
      )}
      <Footer />
    </FeedProvider>
  );
}
