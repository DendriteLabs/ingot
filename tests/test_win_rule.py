"""The win rule: the challenger must beat the king on KL by the margin, a share of the king's KL."""

from __future__ import annotations

import pytest

from eval_service.run import Score, won

KING = Score(kl=0.1)


@pytest.mark.parametrize("margin", [0.015, 0.04])
@pytest.mark.parametrize(
    ("needed_leads", "expected"),
    [
        (2.0, True),
        (1.5, True),
        (0.5, False),
        (0.0, False),
        (-10.0, False),
    ],
)
def test_win_rule(margin: float, needed_leads: float, expected: bool):
    challenger = Score(KING.kl - needed_leads * margin * KING.kl)
    assert won(challenger, KING, margin) is expected


@pytest.mark.parametrize("margin", [0.015, 0.04])
def test_a_perfect_challenger_wins(margin: float):
    assert won(Score(0.0), KING, margin)


def test_the_same_lead_wins_one_competition_and_loses_the_other():
    three_percent = Score(KING.kl * 0.97)
    assert won(three_percent, KING, 0.015) and not won(three_percent, KING, 0.04)
