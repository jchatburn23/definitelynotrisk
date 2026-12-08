"""The knockout planner (bots/knockout.py), the kill_* features it feeds
(bots/features.py), the bot using them, and missed kills in eval/style.py."""

import numpy as np
import pytest
from positions import T, board

from bots.features import Context, as_dict, dense
from bots.heuristic_bot import DEFAULT, DEFAULT_M4, HeuristicBot
from bots.knockout import KO_MAX, Planner
from bots.odds import blitz_stats, win_chance
from engine.actions import Attack, EndAttack
from engine.game import step
from engine.rules import RuleSet
from eval.style import KILL_ON, StyleStats

TRUE_RANDOM = RuleSet(dice_mode="true_random")


def planner(state, me=0):
    return Planner(state.owners.tolist(), state.armies.tolist(), me, state.rules.dice_mode)


def held_firmly(state, armies=6):
    """Share the rest of the board (player 1's) between players 1 and 3, by
    turns, each territory with ``armies``: two equal players, so nobody runs
    away with the game, and attacking them isn't tempting."""
    rest = np.flatnonzero(state.owners == 1)
    state.owners[rest[1::2]] = 3
    state.armies[rest] = armies
    return state


def two_stacks(venezuela, middle_east, rules=TRUE_RANDOM):
    """Player 2 holds Brazil (3) and Egypt (2), which don't touch, and 3
    cards. I hold Venezuela (next to Brazil) and the Middle East (next to
    Egypt); player 1 holds everything else, firmly."""
    state = board({"venezuela": venezuela, "middle_east": middle_east}, {"brazil": (2, 3), "egypt": (2, 2)}, rules=rules)
    state.hands = ((), (), (20, 23, 26), (), (), ())
    return held_firmly(state)


# ---- The planner --------------------------------------------------------------------------


def test_a_two_territory_knockout_from_two_stacks():
    state = two_stacks(12, 9)
    plan = planner(state).best(2)
    assert {(s.source, s.target) for s in plan.steps} == {(T["venezuela"], T["brazil"]), (T["middle_east"], T["egypt"])}
    expected = win_chance(11, 3, "true_random") * win_chance(8, 2, "true_random")
    assert plan.chance == pytest.approx(expected) and plan.chance >= KILL_ON
    lost = [blitz_stats(11, 3, "true_random")[1], blitz_stats(8, 2, "true_random")[1]]
    assert lost[0] + lost[1] * 0.9 < plan.cost < lost[0] + lost[1] + 1e-9  # only steps it gets to


def test_a_knockout_below_the_odds_is_found_but_turned_down():
    state = two_stacks(5, 3)
    plan = planner(state).best(2)
    assert plan is not None and 0 < plan.chance < 0.5
    # DEFAULT doesn't start it (it would at 90%+, below), and it isn't a missed kill.
    bot = HeuristicBot(DEFAULT, np.random.default_rng(0))
    assert bot.choose_action(state) == EndAttack()
    assert missed_kills(state) == 0


def test_with_good_odds_default_starts_the_knockout():
    state = two_stacks(12, 9)
    state.captured_this_turn = True  # no card to earn: only the knockout pulls
    action = HeuristicBot(DEFAULT, np.random.default_rng(0)).choose_action(state)
    assert isinstance(action, Attack) and state.owners[action.target] == 2
    f = as_dict(dense(Context(state, 0).attack_terms(action.target, action.commit, action.source)))
    assert f["kill_chance"] == pytest.approx(planner(state).best(2).chance)
    assert f["kill_cards"] == pytest.approx(f["kill_chance"] * 3 / 5)  # 0 + 3 cards: not a trade straight away


def test_one_stack_can_take_two_territories_in_a_chain():
    # Brazil and North Africa touch: Venezuela takes Brazil, moves in, takes North Africa.
    state = board({"venezuela": 20}, {"brazil": (2, 3), "north_africa": (2, 2)}, rules=TRUE_RANDOM)
    plan = planner(state).best(2)
    assert [(s.source, s.target) for s in plan.steps] == [(T["venezuela"], T["brazil"]), (T["brazil"], T["north_africa"])]
    assert plan.steps[0].source_after == 1  # all in, to attack on
    survivors = blitz_stats(19, 3, "true_random")[3]
    assert plan.chance == pytest.approx(win_chance(19, 3, "true_random") * win_chance(round(survivors) - 1, 2, "true_random"))


def test_one_stack_can_fan_out_keeping_troops_back():
    # Scandinavia and the Ural don't touch, but both border Ukraine: take one,
    # move in the fewest, take the other from Ukraine.
    state = board({"ukraine": 20}, {"scandinavia": (2, 2), "ural": (2, 2)}, rules=TRUE_RANDOM)
    plan = planner(state).best(2)
    assert [s.source for s in plan.steps] == [T["ukraine"], T["ukraine"]]
    assert plan.steps[0].target_after == 3 and plan.chance > 0.9


def test_the_opening_is_the_best_plan_that_starts_with_that_attack():
    state = two_stacks(12, 9)
    p = planner(state)
    best = p.best(2)
    first = best.steps[0]
    assert p.opening(2, first.source, first.target, state.armies[first.source] - 1)[0] == pytest.approx(best.chance)
    # On their last territory, the opening is just the attack's own chance.
    last = board({"venezuela": 6}, {"brazil": (2, 3)}, rules=TRUE_RANDOM)
    assert planner(last).opening(2, T["venezuela"], T["brazil"], 5)[0] == pytest.approx(win_chance(5, 3, "true_random"))


def test_extra_armies_go_where_they_help_and_big_players_are_not_planned_for():
    state = board({"venezuela": 3, "middle_east": 3}, {"brazil": (2, 6)}, rules=TRUE_RANDOM)
    p = planner(state)
    plan = p.best(2, extra=20)
    assert plan.chance > 0.95 > 0.2 > p.best(2).chance
    assert plan.steps[0].source == T["venezuela"]  # the only stack next to Brazil
    assert 1 not in p.victims()  # player 1 holds dozens of territories
    assert p.best(1) is None and KO_MAX == 4


def test_the_board_after_a_plan_and_the_next_knockout():
    # Player 2 holds Brazil, player 3 holds North Africa: knock out 2, then 3 from Brazil.
    state = board({"venezuela": 30}, {"brazil": (2, 2), "north_africa": (3, 2)}, rules=TRUE_RANDOM)
    p = planner(state)
    plan = p.best(2)
    owners, armies = p.after(plan)
    assert owners[T["brazil"]] == 0 and armies[T["venezuela"]] == 1 and armies[T["brazil"]] > 20
    assert p.next_knockout(plan) == pytest.approx(Planner(owners, armies, 0, "true_random").best(3).chance)
    assert p.next_knockout(plan) > 0.9


# ---- The kill features -------------------------------------------------------------------------


def test_a_knockout_that_brings_a_forced_trade_pays_armies_and_can_chain():
    # I hold 3 cards; player 2 (Brazil) holds 2: a trade straight away, and its
    # armies help knock out player 3 (North Africa, 9 armies) next.
    state = board({"venezuela": 12}, {"brazil": (2, 2), "north_africa": (3, 9)}, rules=TRUE_RANDOM)
    state.hands = ((0, 1, 4), (), (20, 23), (11,), (), ())
    ctx = Context(state, 0)
    f = as_dict(dense(ctx.attack_terms(T["brazil"], 11, T["venezuela"])))
    assert f["kill_chance"] == pytest.approx(win_chance(11, 2, "true_random"))
    assert f["kill_cards"] == pytest.approx(f["kill_chance"])  # 3 + 2 cards: a trade straight away
    assert f["kill_armies"] == pytest.approx(f["kill_chance"] * ctx.kill_armies(2) / 10) and ctx.kill_armies(2) >= 4
    plan = ctx.planner.best(2)
    assert f["kill_chain"] == pytest.approx(f["kill_chance"] * ctx.planner.next_knockout(plan, round(ctx.kill_armies(2))))
    assert ctx.planner.next_knockout(plan, round(ctx.kill_armies(2))) > ctx.planner.next_knockout(plan, 0)


def test_bots_without_kill_weights_dont_work_them_out():
    state = two_stacks(12, 9)
    bot = HeuristicBot(DEFAULT_M4, np.random.default_rng(0))
    assert {"kill_chance", "kill_cards", "kill_armies", "kill_chain", "wait_for_ten"} <= {
        name for name, w in bot.weights.items() if w == 0
    }
    ctx = Context(state, 0, skip=bot.skip)
    assert ctx.kill_terms(T["venezuela"], T["brazil"], 11) == [] and ctx._planner is None


def test_placing_armies_sets_up_a_knockout():
    # Armies to place: a stack next to the weak player's territory makes the kill.
    state = board({"venezuela": 2, "ural": 2}, {"brazil": (2, 4)}, phase="reinforce", armies_to_place=10)
    state.hands = ((), (), (20, 23, 26), (), (), ())
    state.captured_this_turn = True
    held_firmly(state)
    action = HeuristicBot(DEFAULT, np.random.default_rng(0)).choose_action(state)
    assert action.territory == T["venezuela"] and action.armies == 10


# ---- Missed kills -------------------------------------------------------------------------------


def missed_kills(state):
    """Missed kills StyleStats counts if player 0 ends attacks here."""
    style = StyleStats(state.num_players)
    style.observe(state, EndAttack(), step(state, EndAttack(), np.random.default_rng(0)))
    return style.result()[0]["missed_kills"]


def test_ending_attacks_with_a_likely_knockout_on_is_a_missed_kill():
    state = two_stacks(12, 9)
    assert planner(state).best(2).chance >= KILL_ON
    assert missed_kills(state) == 1
    style = StyleStats(6)
    style.observe(state, EndAttack(), step(state, EndAttack(), np.random.default_rng(0)))
    assert style.result()[0]["missed_kills_3_cards"] == 1  # they held 3
    state.hands = ((), (), (), (), (), ())  # no cards: nothing missed
    assert missed_kills(state) == 0
