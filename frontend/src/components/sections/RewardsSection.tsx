import { useFeed } from "../../hooks/useFeed";
import { useNow } from "../../hooks/useNow";
import { useRound } from "../../hooks/useRound";
import { RegistrationChart } from "../charts/RegistrationChart";
import { Section } from "../shell/Section";
import { Loading } from "../ui/Loading";
import { EarningSlots } from "./EarningSlots";

export function RewardsSection({ n }: { n: string }) {
  const now = useNow();
  const { round } = useRound();
  const { state } = useFeed();
  const feed = state.data;
  return (
    <Section compact id="rewards" meta={{ id: "rewards", n, title: "Rewards & registration" }}>
      {feed ? (
        <div className="earn-row">
          <EarningSlots feed={feed} round={round} now={now} />
          <RegistrationChart points={feed.registration} />
        </div>
      ) : <Loading height={200} failed={!!state.error} />}
    </Section>
  );
}
