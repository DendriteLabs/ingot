from datetime import UTC, datetime, timedelta

from eval_rental import config
from eval_rental.observe import Rental


def test_demand_interrupts_cooldown_without_renting_twice():
    box = Rental()
    now = datetime.now(UTC)
    for seconds, demand, action in [
        (0, True, "rent"),
        (1, False, "cooldown"),
        (config.COOLDOWN_S, True, "retain"),
        (1, False, "cooldown"),
        (config.COOLDOWN_S - 1, False, "cooldown"),
        (1, False, "release"),
        (1, False, "off"),
    ]:
        now += timedelta(seconds=seconds)
        assert box.decide(now, demand) == action
