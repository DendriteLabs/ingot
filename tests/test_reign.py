"""The incentive rule: newest five kings, 20% each, for five days; the rest burns."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

from common.reign import King, name, weights

NOW = datetime(2026, 10, 14, tzinfo=UTC)


def king(uid: int, days_ago: float, share: float = 0.5) -> King:
    return King(uid=uid, hotkey=f"hk-{uid}", crowned_at=NOW - timedelta(days=days_ago), share=share)


def registered(*uids: int) -> dict[int, str]:
    return {uid: f"hk-{uid}" for uid in uids}


def pay(kings: Sequence[King], hotkeys: dict[int, str]) -> dict[int, float]:
    return weights(kings, NOW, hotkeys, reign_days=5.0, burn_uid=0)


def test_each_competitions_king_gets_its_share():
    assert pay([king(7, 1), king(8, 2)], registered(7, 8)) == {7: 0.5, 8: 0.5}


def test_one_king_gets_its_half_and_the_rest_burns():
    assert pay([king(7, 1)], registered(7)) == {7: 0.5, 0: 0.5}


def test_a_reign_ends_after_five_days():
    assert pay([king(1, days_ago=5.5), king(2, days_ago=1)], registered(1, 2)) == {2: 0.5, 0: 0.5}


def test_genesis_is_never_paid():
    genesis = King(uid=None, hotkey=None, crowned_at=NOW - timedelta(days=1), share=0.5)
    assert pay([genesis, king(3, 1)], registered(3)) == {3: 0.5, 0: 0.5}


def test_a_deregistered_king_burns_its_share():
    assert pay([king(1, 1), king(2, 1)], {1: "hk-1", 2: "someone-else"}) == {1: 0.5, 0: 0.5}


def test_unequal_shares_are_paid_as_set():
    assert pay([king(1, 1, share=0.7), king(2, 1, share=0.2)], registered(1, 2)) == {
        1: 0.7,
        2: 0.2,
        0: 0.1,
    }


def test_shares_beyond_the_emission_are_refused():
    with pytest.raises(ValueError):
        pay([king(1, 1, share=0.6), king(2, 1, share=0.6)], registered(1, 2))


THIRD = 0.3333333333


def test_three_competitions_pay_a_third_each_and_burn_nothing():
    kings = [king(1, 1, THIRD), king(2, 1, THIRD), king(3, 1, THIRD)]
    assert pay(kings, registered(1, 2, 3)) == {1: THIRD, 2: THIRD, 3: THIRD}


def test_a_competition_still_on_genesis_burns_its_third():
    genesis = King(uid=None, hotkey=None, crowned_at=NOW - timedelta(days=1), share=THIRD)
    kings = [king(1, 1, THIRD), king(2, 1, THIRD), genesis]
    assert pay(kings, registered(1, 2)) == {1: THIRD, 2: THIRD, 0: 0.333333333}


def test_king_names():
    assert [name(n, "27B-FP8") for n in (None, 1, 4, 9, 14, 129)] == [
        "GENESIS",
        "Ingot-I-27B-FP8",
        "Ingot-IV-27B-FP8",
        "Ingot-IX-27B-FP8",
        "Ingot-XIV-27B-FP8",
        "Ingot-CXXIX-27B-FP8",
    ]
    assert name(2, "35B-FP4") == "Ingot-II-35B-FP4"
    assert name(1, "9B-Q2") == "Ingot-I-9B-Q2"
