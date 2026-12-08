"""Tests for the dice (CLAUDE.md sections 4.2, 4.5 and 4.7, milestone M2).

The expected numbers are typed in from CLAUDE.md, not worked out by the code
under test, so they are an independent check. The simulations play battles
one roll at a time with ``roll_dice``, which checks the blitz tables against
the real dice rule rather than against themselves.
"""

from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from engine import battle as b

# Section 4.5: (attacker dice, defender dice) ->
# {(attacker losses, defender losses): exact chance}
ONE_ROUND = {
    (1, 1): {(0, 1): Fraction(15, 36), (1, 0): Fraction(21, 36)},
    (2, 1): {(0, 1): Fraction(125, 216), (1, 0): Fraction(91, 216)},
    (3, 1): {(0, 1): Fraction(855, 1296), (1, 0): Fraction(441, 1296)},
    (1, 2): {(0, 1): Fraction(55, 216), (1, 0): Fraction(161, 216)},
    (2, 2): {
        (0, 2): Fraction(295, 1296),
        (1, 1): Fraction(420, 1296),
        (2, 0): Fraction(581, 1296),
    },
    (3, 2): {
        (0, 2): Fraction(2890, 7776),
        (1, 1): Fraction(2611, 7776),
        (2, 0): Fraction(2275, 7776),
    },
}


def results(attackers, defenders, mode):
    """A blitz table as {(attacker losses, defender losses): chance}."""
    att, dfn = b.blitz_table(attackers, defenders, mode)
    table = {(i, defenders): float(p) for i, p in enumerate(att)}
    table.update({(attackers, j): float(p) for j, p in enumerate(dfn)})
    return table


def simulate_battle(attackers, defenders, rng):
    """Fight a battle one roll at a time.

    Returns (attacker losses, defender losses, attacker dice in the last roll).
    """
    a, d = attackers, defenders
    while a and d:
        roll = b.roll_dice(min(3, a), min(2, d), rng)
        a -= roll.attacker_losses
        d -= roll.defender_losses
    return attackers - a, defenders - d, len(roll.attacker_dice)


# --- Section 4.5: one round -------------------------------------------------


@pytest.mark.parametrize("dice", ONE_ROUND)
def test_one_round_odds_are_exact(dice):
    assert b.round_odds(*dice) == ONE_ROUND[dice]


@pytest.mark.parametrize("dice", ONE_ROUND)
def test_single_rolls_match_the_exact_odds_within_1_percent(dice):
    rng = np.random.default_rng(12345)
    n = 30_000
    counts = Counter()
    for _ in range(n):
        roll = b.roll_dice(*dice, rng)
        counts[roll.attacker_losses, roll.defender_losses] += 1
    assert set(counts) <= set(ONE_ROUND[dice])
    for result, p in ONE_ROUND[dice].items():
        assert abs(counts[result] / n - p) < 0.01, result


class FixedDice:
    """Stands in for the rng and hands out chosen dice."""

    def __init__(self, values):
        self.values = np.array(values)

    def integers(self, low, high, size):
        assert (low, high, size) == (1, 7, len(self.values))
        return self.values


@pytest.mark.parametrize(
    "attacker, defender, losses",
    [
        ([6, 3, 3], [6, 2], (1, 1)),  # 6 v 6 is a tie, so the defender wins it
        ([4], [4, 4], (1, 0)),  # a tie with one die each
        ([2, 6, 1], [5, 1], (0, 2)),  # sorted first: 6 v 5 and 2 v 1
        ([5, 5], [5], (1, 0)),  # only as many pairs as the fewer dice
        ([1, 1, 1], [1, 1], (2, 0)),
        ([6, 6, 6], [5, 5], (0, 2)),
    ],
)
def test_dice_are_sorted_and_ties_go_to_the_defender(attacker, defender, losses):
    roll = b.roll_dice(len(attacker), len(defender), FixedDice(attacker + defender))
    assert (roll.attacker_losses, roll.defender_losses) == losses
    assert roll.attacker_dice == tuple(sorted(attacker, reverse=True))
    assert roll.defender_dice == tuple(sorted(defender, reverse=True))


@pytest.mark.parametrize("dice", [(0, 1), (4, 1), (1, 0), (1, 3)])
def test_impossible_numbers_of_dice_are_rejected(dice):
    with pytest.raises(ValueError):
        b.roll_dice(*dice, np.random.default_rng(0))
    with pytest.raises(ValueError):
        b.round_odds(*dice)


# --- Section 4.7: blitz tables ----------------------------------------------


def test_one_round_3_v_2_attacker_loses_2():
    assert float(b.round_odds(3, 2)[2, 0]) == pytest.approx(0.2925668724279835, abs=1e-16)


@pytest.mark.parametrize(
    "attackers, defenders, true_random, balanced",
    [
        (1, 1, 0.416667, 0.365447),
        (2, 1, 0.754244, 0.888993),
        (3, 1, 0.916375, 1.0),
        (5, 5, 0.506203, 0.510079),
        (10, 10, 0.567593, 0.609377),
    ],
)
def test_win_chances_match_section_4_7(attackers, defenders, true_random, balanced):
    assert b.attacker_win_chance(attackers, defenders, "true_random") == pytest.approx(true_random, abs=1e-6)
    assert b.attacker_win_chance(attackers, defenders, "balanced") == pytest.approx(balanced, abs=1e-6)


def test_balanced_3_v_1_losses_match_section_4_7():
    att, dfn = b.blitz_table(3, 1, "balanced")
    assert att == pytest.approx([0.869079, 0.130758, 0.000163], abs=1e-6)
    assert dfn.tolist() == [0.0]


def test_balanced_10_v_1_attacker_never_loses_more_than_2():
    att, dfn = b.blitz_table(10, 1, "balanced")
    assert att[:3] == pytest.approx([0.837015, 0.161632, 0.001353], abs=1e-6)
    assert (att[3:] == 0).all()
    assert (dfn == 0).all()


def test_49_attackers_is_the_fewest_for_an_80_percent_balanced_win_against_50():
    assert b.attacker_win_chance(48, 50, "balanced") == pytest.approx(0.770980, abs=1e-6)
    assert b.attacker_win_chance(49, 50, "balanced") == pytest.approx(0.821470, abs=1e-6)
    assert b.attacker_win_chance(48, 50, "balanced") < 0.8 <= b.attacker_win_chance(49, 50, "balanced")


def test_small_true_random_tables_worked_out_by_hand():
    # 2 v 1: win the first roll (2 dice v 1), or lose it and win 1 v 1.
    att, dfn = b.blitz_table(2, 1, "true_random")
    assert att == pytest.approx([125 / 216, 91 / 216 * 15 / 36], abs=1e-15)
    assert dfn == pytest.approx([91 / 216 * 21 / 36], abs=1e-15)
    # 1 v 2: the attacker must win 1 v 2 and then 1 v 1.
    att, dfn = b.blitz_table(1, 2, "true_random")
    assert att == pytest.approx([55 / 216 * 15 / 36], abs=1e-15)
    assert dfn == pytest.approx([161 / 216, 55 / 216 * 21 / 36], abs=1e-15)


@pytest.mark.parametrize(
    "attackers, defenders",
    [(1, 1), (3, 2), (17, 16), (16, 17), (48, 50), (255, 3), (300, 300), (1000, 7), (7, 1000), (3700, 5), (5, 3700), (4096, 200), (150, 4000)],
)
def test_stopping_early_gives_exactly_the_same_table(attackers, defenders):
    # Once every line is empty the loop stops; the table must not change at
    # all, not even in its last binary digit, so games stay the same.
    early = b._true_random_table(attackers, defenders)
    full = b._true_random_table(attackers, defenders, stop_early=False)
    for x, y in zip(early, full):
        assert np.array_equal(x, y)


SIZES = [(a, d) for a in range(1, 41) for d in range(1, 41)] + [(200, 3), (3, 200), (300, 300)]


@pytest.mark.parametrize("mode", b.DICE_MODES)
def test_every_table_sums_to_1_with_no_negative_entries(mode):
    for attackers, defenders in SIZES:
        att, dfn = b.blitz_table(attackers, defenders, mode)
        assert len(att) == attackers and len(dfn) == defenders
        assert (att >= 0).all() and (dfn >= 0).all(), (attackers, defenders)
        assert att.sum() + dfn.sum() == pytest.approx(1.0, abs=1e-12), (attackers, defenders)


def test_a_side_with_5_percent_or_less_never_wins_a_balanced_blitz():
    checked = 0
    for attackers in range(1, 21):
        for defenders in range(1, 21):
            w = b.attacker_win_chance(attackers, defenders, "true_random")
            att, dfn = b.blitz_table(attackers, defenders, "balanced")
            if w <= 0.05:
                assert (att == 0).all(), (attackers, defenders)
                checked += 1
            if 1 - w <= 0.05:
                assert (dfn == 0).all(), (attackers, defenders)
                checked += 1
    assert checked > 50  # the rule really was exercised


@pytest.mark.parametrize("attackers, defenders", [(3, 2), (5, 5), (8, 4)])
def test_true_random_tables_match_a_simulation_within_1_percent(attackers, defenders):
    rng = np.random.default_rng(2026)
    n = 20_000
    counts = Counter(simulate_battle(attackers, defenders, rng)[:2] for _ in range(n))
    expected = results(attackers, defenders, "true_random")
    assert set(counts) <= set(expected)
    for result, p in expected.items():
        assert abs(counts[result] / n - p) < 0.01, result


def test_the_capturing_roll_never_costs_the_attacker_a_troop():
    # So after a blitz capture, the last roll used min(3, attackers left) dice.
    rng = np.random.default_rng(3)
    captures = 0
    for _ in range(3_000):
        attackers, defenders = int(rng.integers(1, 12)), int(rng.integers(1, 12))
        att_lost, def_lost, last_dice = simulate_battle(attackers, defenders, rng)
        if def_lost == defenders:
            captures += 1
            assert last_dice == min(3, attackers - att_lost)
    assert captures > 500


# --- blitz(): one random draw per battle ------------------------------------


@pytest.mark.parametrize("mode", b.DICE_MODES)
@pytest.mark.parametrize("attackers, defenders", [(3, 1), (5, 5), (12, 7)])
def test_blitz_draws_match_the_table_within_1_percent(attackers, defenders, mode):
    rng = np.random.default_rng(7)
    n = 50_000
    counts = Counter(b.blitz(attackers, defenders, rng, mode) for _ in range(n))
    expected = results(attackers, defenders, mode)
    for result in counts:
        assert expected[result] > 0, f"{result} has no chance but happened"
    for result, p in expected.items():
        assert abs(counts[result] / n - p) < 0.01, result


def test_a_blitz_ends_with_exactly_one_side_wiped_out():
    rng = np.random.default_rng(11)
    for _ in range(2_000):
        attackers, defenders = int(rng.integers(1, 30)), int(rng.integers(1, 30))
        for mode in b.DICE_MODES:
            att_lost, def_lost = b.blitz(attackers, defenders, rng, mode)
            attacker_won = def_lost == defenders and 0 <= att_lost < attackers
            defender_won = att_lost == attackers and 0 <= def_lost < defenders
            assert attacker_won != defender_won


def test_a_blitz_uses_exactly_one_random_draw():
    rng = np.random.default_rng(99)
    reference = np.random.default_rng(99)
    b.blitz(25, 18, rng, "balanced")
    b.blitz(25, 18, rng, "true_random")
    reference.random()
    reference.random()
    assert rng.random() == reference.random()


def test_same_seed_gives_same_battles():
    def play(seed):
        rng = np.random.default_rng(seed)
        blitzes = [b.blitz(a, d, rng, m) for a in range(1, 15) for d in range(1, 15) for m in b.DICE_MODES]
        rolls = [b.roll_dice(3, 2, rng) for _ in range(50)]
        return blitzes, rolls

    assert play(42) == play(42)
    assert play(42) != play(43)



def test_win_chances_are_rounded_so_sure_results_are_exact():
    """Rounded to 12 decimal places, so a sure win or loss is exactly 1.0 or
    0.0 on every computer, whatever the last binary digit of the table's sum
    (Balanced Blitz 9 v 2 to 9 v 5 are sure wins, section 4.7)."""
    for defenders in (2, 3, 4, 5):
        assert b.attacker_win_chance(9, defenders, "balanced") == 1.0
    assert b.attacker_win_chance(3, 1, "balanced") == 1.0
    assert b.attacker_win_chance(1, 10, "balanced") == 0.0
    for attackers, defenders in [(1, 1), (5, 5), (10, 10), (48, 50)]:
        for mode in b.DICE_MODES:
            w = b.attacker_win_chance(attackers, defenders, mode)
            assert w == round(w, 12)
            assert w == pytest.approx(float(b.blitz_table(attackers, defenders, mode)[0].sum()), abs=1e-12)


def test_tables_cannot_be_changed_by_accident():
    att, dfn = b.blitz_table(5, 5)
    with pytest.raises(ValueError):
        att[0] = 0.5
    with pytest.raises(ValueError):
        dfn[0] = 0.5


@pytest.mark.parametrize("args", [(0, 5, "balanced"), (5, 0, "true_random"), (5, 5, "loaded")])
def test_impossible_battles_are_rejected(args):
    with pytest.raises(ValueError):
        b.blitz_table(*args)
    with pytest.raises(ValueError):
        b.blitz(args[0], args[1], np.random.default_rng(0), args[2])
