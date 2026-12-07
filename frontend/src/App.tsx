import { useEffect } from "react";
import { DuelsSection } from "./components/sections/DuelsSection";
import { KingsSection } from "./components/sections/KingsSection";
import { MethodSection } from "./components/sections/MethodSection";
import { MinerSection } from "./components/sections/MinerSection";
import { EvalPage } from "./components/eval/EvalPage";
import { DatasetNotice } from "./components/shell/DatasetNotice";
import { FeedProvider } from "./components/shell/FeedProvider";
import { Footer } from "./components/shell/Footer";
import { Header } from "./components/shell/Header";
import { RoundHead } from "./components/shell/RoundHead";
import { SectionIndex } from "./components/shell/SectionIndex";
import { ArchivePage } from "./components/archive/ArchivePage";
import { StartPage } from "./components/start/StartPage";
import page from "./content/page.json";
import { useFeed } from "./hooks/useFeed";
import { useHashScroll } from "./hooks/useHashScroll";
import { useRoute } from "./hooks/useRoute";

// four pages: the start page, the dashboard, one eval at /eval/<id>, and a closed round at /archive/<round>;
// the start page takes its title from its hero (the live round), an eval from the eval
const TITLES: Record<string, string> = { dashboard: page.titles.dashboard, archive: page.titles.archive };

function Dashboard() {
  const { state } = useFeed();
  useHashScroll(state.data != null);
  return (
    <div className="shell">
      <SectionIndex />
      <main id="main">
        <DatasetNotice />
        <RoundHead />
        <KingsSection />
        <DuelsSection />
        <MinerSection />
        <MethodSection />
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
