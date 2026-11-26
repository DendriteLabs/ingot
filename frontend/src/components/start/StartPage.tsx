import { useFeed } from "../../hooks/useFeed";
import { useHashScroll } from "../../hooks/useHashScroll";
import { BenchSection } from "./BenchSection";
import { CastSection } from "./CastSection";
import { DevicesSection } from "./DevicesSection";
import { Hero } from "./Hero";
import { ResultsSection } from "./ResultsSection";
import { RoundsSection } from "./RoundsSection";
import { TokensSection } from "./TokensSection";

// the subnet for the Bittensor crowd: what it does, what it has done, where it goes; the live detail is on the dashboard
export function StartPage() {
  const { state, bench } = useFeed();
  useHashScroll(state.data != null && bench.data != null);
  return (
    <main id="main" className="start">
      <Hero />
      <ResultsSection />
      <BenchSection />
      <TokensSection />
      <CastSection />
      <DevicesSection />
      <RoundsSection />
    </main>
  );
}
