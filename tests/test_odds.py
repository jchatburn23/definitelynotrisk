"""The bots' battle odds (bots/odds.py): exact below 256 troops, big stacks
rounded by under 1%."""

import pytest

from bots.odds import BIG_STACK, blitz_stats, odds_size, win_chance
from engine import battle

# blitz_stats as it was before big stacks were rounded: straight from the exact table.
from bots.odds import _exact_stats as exact_stats


def test_small_stacks_are_not_rounded():
    assert [odds_size(n) for n in range(BIG_STACK)] == list(range(BIG_STACK))


def test_big_stacks_are_rounded_by_under_one_percent():
    previous = 0
    for n in range(BIG_STACK, 20_000):
        r = odds_size(n)
        assert abs(r - n) <= n / 128
        assert r >= previous  # bigger stacks never look up smaller ones
        previous = r


def test_the_grid_grows_with_the_stack():
    assert {odds_size(n) for n in range(256, 512)} <= set(range(256, 513, 4))
    assert {odds_size(n) for n in range(512, 1024)} <= set(range(512, 1025, 8))
    assert {odds_size(n) for n in range(2048, 4096)} <= set(range(2048, 4097, 32))
    assert odds_size(257) == 256 and odds_size(258) == 260  # ties round up
    assert odds_size(3871) == 3872 and odds_size(5000) == 4992


def test_numpy_integers_work():
    import numpy as np

    assert odds_size(np.int64(3871)) == 3872


@pytest.mark.parametrize("mode", ["balanced", "true_random"])
def test_below_256_the_odds_are_exact(mode):
    for a, d in [(1, 1), (3, 2), (9, 4), (48, 50), (255, 255), (200, 3), (2, 250)]:
        assert win_chance(a, d, mode) == battle.attacker_win_chance(a, d, mode)
        assert blitz_stats(a, d, mode) == exact_stats(a, d, mode)


@pytest.mark.parametrize("a, d", [(3871, 3500), (3700, 5), (5, 3700), (300, 290), (1000, 1030)])
def test_big_stacks_are_close_to_exact(a, d):
    win, lost, killed, survivors = blitz_stats(a, d, "balanced")
    exact = exact_stats(a, d, "balanced")
    assert win == win_chance(a, d, "balanced")
    assert win == pytest.approx(exact[0], abs=0.03)
    # Troop counts are within 1% of the bigger stack. (In a close battle the
    # survivors, a small difference of two big numbers, can move by more
    # than 1% of themselves: 52 instead of 54 for 300 against 290.)
    within = max(a, d) / 100
    assert lost == pytest.approx(exact[1], abs=within)
    assert killed == pytest.approx(exact[2], abs=within)
    assert survivors == pytest.approx(exact[3], abs=within)
    assert 0 <= lost <= a and 0 <= killed <= d and 0 <= survivors <= a


def test_lopsided_battles_keep_the_real_stack():
    # 3,700 against 5 is looked up as 3,712 against 5, but the survivors are
    # scaled back to the real 3,700 troops.
    win, lost, killed, survivors = blitz_stats(3700, 5, "balanced")
    assert win == 1.0 and killed == 5.0
    assert survivors == pytest.approx(3700 - lost, abs=0.5)
