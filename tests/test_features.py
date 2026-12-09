"""bots/features.py: each feature moves the right way in a hand-made position,
win chances and expected losses come from the exact blitz tables, and the
bot's fast scores equal weights · features."""

import numpy as np
import pytest
from positions import T, board, share_out

from bots.features import (
    CONTINENT_VALUE,
    FEATURE_GROUPS,
    INCOME_VALUE,
    RESPECT_FULL,
    FEATURE_NAMES,
    FEATURES,
    GROUPS,
    TRUCE_FULL,
    Context,
    as_dict,
    blitz_stats,
    board_stats,
    continent_progress,
    dense,
)
from bots.heuristic_bot import DEFAULT, DEFAULT_M5S2, HeuristicBot
from bots.memory import Memory
from engine import battle
from engine.game import new_game, step, trade_value
from engine.map_classic import CONTINENT_INDEX
from engine.rules import RuleSet

# ---- Helpers ---------------------------------------------------------------------------


def attack(state, source, target, memory=None, attackers=None, **ctx_args):
    """The features of a blitz from ``source`` on ``target`` (territory ids)
    by player 0, with every troop that can go unless ``attackers`` says."""
    ctx = Context(state, 0, memory, **ctx_args)
    a = int(state.armies[T[source]]) - 1 if attackers is None else attackers
    return as_dict(dense(ctx.attack_terms(T[target], a)))


def place(state, *placements):
    """The features of placing (territory id, armies) pairs, not counting
    the attacks they make possible."""
    ctx = Context(state, 0)
    return as_dict(dense(ctx.place_terms([(T[t], k) for t, k in placements])))


def win(state, source, target):
    return battle.attacker_win_chance(int(state.armies[T[source]]) - 1, int(state.armies[T[target]]), state.rules.dice_mode)


SOUTH_AMERICA = ("venezuela", "peru", "brazil", "argentina")
AUSTRALIA = ("indonesia", "new_guinea", "western_australia", "eastern_australia")


# ---- The list --------------------------------------------------------------------------


def test_every_feature_has_a_unique_name_a_group_and_a_meaning():
    assert 20 <= len(FEATURES) <= 70
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert set(FEATURE_GROUPS.values()) == set(GROUPS) == {
        "decision", "board", "cards", "threats", "knockout", "greed", "relations", "balance"
    }
    assert all(description for _, _, description in FEATURES)
    assert set(DEFAULT) == set(FEATURE_NAMES)


# ---- Board -----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["balanced", "true_random"])
def test_win_chance_and_expected_losses_come_from_the_exact_tables(mode):
    state = board({"brazil": 8, "peru": 4}, {"north_africa": (2, 5), "egypt": (2, 3)}, rules=RuleSet(dice_mode=mode))
    f = attack(state, "brazil", "north_africa")
    att, dfn = battle.blitz_table(7, 5, mode)
    assert f["win_chance"] == pytest.approx(float(att.sum()))
    lost = sum(i * p for i, p in enumerate(att)) + 7 * dfn.sum()
    killed = 5 * att.sum() + sum(j * p for j, p in enumerate(dfn))
    assert f["expected_losses"] == pytest.approx(lost / (8 + 4))  # of all my troops
    assert f["expected_kills"] == pytest.approx(killed / (5 + 3))  # of all the defender's



def test_blitz_results_are_rounded_so_sure_wins_are_exact():
    # Balanced Blitz 9 v 4 is a sure win (section 4.7): exactly 1.0 everywhere.
    assert blitz_stats(9, 4, "balanced")[0] == 1.0
    for a, d in [(7, 5), (12, 3), (4, 6)]:
        for value in blitz_stats(a, d, "balanced"):
            assert value == round(value, 12)


def test_expected_results_match_a_simulation():
    """The expectations follow the table exactly; a fixed-seed simulation of
    the same blitz lands close to them."""
    rng = np.random.default_rng(5)
    for a, d in [(7, 5), (12, 3), (4, 6)]:
        w, lost, killed, survivors = blitz_stats(a, d, "balanced")
        draws = [battle.blitz(a, d, rng, "balanced") for _ in range(20_000)]
        assert np.mean([dl == d for _, dl in draws]) == pytest.approx(w, abs=0.01)
        assert np.mean([al for al, _ in draws]) == pytest.approx(lost, abs=0.05 * a)
        assert np.mean([dl for _, dl in draws]) == pytest.approx(killed, abs=0.05 * d)
        wins = [a - al for al, dl in draws if dl == d]
        if wins:
            assert np.mean(wins) == pytest.approx(survivors, abs=0.05 * a)


def test_continent_progress_goes_up_after_taking_a_territory_there():
    # Player 0 owns 3 of South America's 4 and 1 of Africa's 6.
    state = board({"venezuela": 1, "peru": 1, "brazil": 9, "congo": 1}, {"argentina": (2, 2), "north_africa": (2, 2)})
    taken = state.owners.copy()
    taken[T["argentina"]] = 0
    f = attack(state, "brazil", "argentina")
    for name, value in (("continent_holdable", CONTINENT_VALUE), ("continent_income", INCOME_VALUE)):
        before = continent_progress(state.owners, 0, value)
        assert continent_progress(taken, 0, value) > before
        assert f[name] == pytest.approx(f["win_chance"] * (continent_progress(taken, 0, value) - before)), name
        # Same odds, but Africa is far from done: less progress.
        assert 0 < attack(state, "brazil", "north_africa")[name] < f[name], name
    assert max(CONTINENT_VALUE) == CONTINENT_VALUE[CONTINENT_INDEX["australia"]] == 1.0  # most per border
    assert max(INCOME_VALUE) == INCOME_VALUE[CONTINENT_INDEX["asia"]] == 1.0  # the biggest bonus


def test_continent_income_favours_big_bonuses_and_holdable_easy_ones():
    # From Siam: Indonesia starts Australia (bonus 2, one way in); China is
    # the second of Asia's 12 (bonus 7, many ways in). Same odds.
    state = board({"siam": 10}, {"indonesia": (2, 2), "china": (2, 2)})
    australia, asia = attack(state, "siam", "indonesia"), attack(state, "siam", "china")
    assert australia["win_chance"] == asia["win_chance"]
    w = asia["win_chance"]
    assert australia["continent_holdable"] == pytest.approx(w * 1.0 / 16)
    assert australia["continent_income"] == pytest.approx(w * 2 / 7 / 16)
    assert asia["continent_holdable"] == pytest.approx(w * CONTINENT_VALUE[CONTINENT_INDEX["asia"]] * 3 / 144)
    assert asia["continent_income"] == pytest.approx(w * 3 / 144)
    assert australia["continent_holdable"] > asia["continent_holdable"]
    assert asia["continent_income"] > australia["continent_income"]


def test_takes_continent_only_for_its_last_territory_and_breaks_continent_only_when_whole():
    state = board({"venezuela": 1, "peru": 1, "brazil": 9}, {"argentina": (2, 2), "north_africa": (2, 2)})
    f = attack(state, "brazil", "argentina")
    assert f["takes_continent"] == pytest.approx(f["win_chance"] * 2 / 7)
    assert attack(state, "brazil", "north_africa")["takes_continent"] == 0
    # Player 2 owns all of Africa: taking North Africa breaks its bonus.
    africa = {t: (2, 1) for t in ("north_africa", "egypt", "east_africa", "congo", "south_africa", "madagascar")}
    state = board({"brazil": 9}, africa)
    f = attack(state, "brazil", "north_africa")
    assert f["breaks_continent"] == pytest.approx(f["win_chance"] * 3 / 7)
    assert attack(state, "brazil", "peru")["breaks_continent"] == 0


def test_earns_card_only_before_the_first_capture_of_the_turn():
    state = board({"brazil": 9}, {"north_africa": (2, 2)})
    f = attack(state, "brazil", "north_africa")
    assert f["earns_card"] == pytest.approx(f["win_chance"])
    assert f["earns_card"] > 0
    state.captured_this_turn = True
    assert attack(state, "brazil", "north_africa")["earns_card"] == 0
    assert attack(state, "brazil", "north_africa", next_turn=True)["earns_card"] > 0  # fortify looks at next turn
    no_cards = board({"brazil": 9}, {"north_africa": (2, 2)}, rules=RuleSet(card_mode="none"))
    assert attack(no_cards, "brazil", "north_africa")["earns_card"] == 0


def test_border_exposure_falls_when_armies_go_to_the_front():
    # Brazil faces North Africa's 9; Argentina only borders my own territories.
    state = board({"brazil": 2, "argentina": 5, "peru": 1, "venezuela": 1}, {"north_africa": (2, 9)}, phase="reinforce")
    ctx = Context(state, 0)
    assert ctx.exposure(T["brazil"], 2) == pytest.approx(9 / 11)
    assert ctx.exposure(T["brazil"], 10) < ctx.exposure(T["brazil"], 2)
    assert ctx.exposure(T["argentina"], 5) == 0
    assert place(state, ("brazil", 4))["border_exposure"] < 0
    assert place(state, ("argentina", 4))["border_exposure"] == 0
    fortify = as_dict(dense(ctx.fortify_terms(T["argentina"], T["brazil"], 4)))
    assert fortify["border_exposure"] < 0
    # More enemy armies next door: more exposed.
    state.armies[T["north_africa"]] = 20
    assert Context(state, 0).exposure(T["brazil"], 2) > ctx.exposure(T["brazil"], 2)


def test_stack_favours_big_front_line_stacks():
    state = board({"brazil": 10, "venezuela": 2, "peru": 1, "argentina": 6}, phase="reinforce", armies_to_place=3)
    total = 10 + 2 + 1 + 6 + 3
    assert place(state, ("brazil", 3))["stack"] == pytest.approx(13 / total)
    assert place(state, ("venezuela", 3))["stack"] == pytest.approx(5 / total)
    assert place(state, ("argentina", 3))["stack"] == 0  # not on the front line
    ctx = Context(state, 0)
    # Fortify: the interior stack moves to the front, growing it by 5.
    assert as_dict(dense(ctx.fortify_terms(T["argentina"], T["venezuela"], 5)))["stack"] == pytest.approx(5 / total)
    # Moving 1 onto the big stack hardly grows it.
    assert as_dict(dense(ctx.fortify_terms(T["venezuela"], T["brazil"], 1)))["stack"] == pytest.approx(1 / total)
    assert as_dict(dense(ctx.fortify_terms(T["brazil"], T["argentina"], 9)))["stack"] == 0


def test_trade_features_match_what_the_set_pays():
    # Alaska (infantry), Northwest Territory (cavalry), Greenland (artillery),
    # Alberta (infantry) and a wild; player 0 owns Alaska.
    hand = (0, 1, 2, 3, 42)
    state = board({"alaska": 1, "peru": 1}, phase="trade", armies_to_place=3)
    state.hands = (hand,) + ((),) * 5
    ctx = Context(state, 0)
    f = as_dict(dense(ctx.trade_terms((0, 1, 2))))
    gain = trade_value(state, 0, (0, 1, 2))
    assert f["trade_armies"] == pytest.approx((gain.armies + gain.bonus_armies) / 10) == pytest.approx(1.2)
    assert f["cards_held"] == pytest.approx(2 / 5) and f["spends_wild"] == 0 and f["trade"] == 1
    assert as_dict(dense(ctx.trade_terms((1, 2, 42))))["spends_wild"] == pytest.approx(0.5)
    assert as_dict(dense(ctx.skip_trade_terms()))["cards_held"] == pytest.approx(5 / 5)


# ---- Threats and the leader ------------------------------------------------------------


def test_a_stronger_defender_scores_higher_on_strength_income_and_closeness():
    # Player 1 holds everything but Brazil and North Africa; player 2 only North Africa.
    state = board({"brazil": 10}, {"north_africa": (2, 3)})
    state.armies[T["peru"]] = 3
    strong, weak = attack(state, "brazil", "peru"), attack(state, "brazil", "north_africa")
    assert strong["win_chance"] == weak["win_chance"]
    for name in ("target_strength", "target_income", "target_closeness"):
        assert strong[name] > weak[name] > 0, name
    stats = board_stats(state.owners.tolist(), state.armies.tolist(), 6)
    assert strong["target_strength"] == pytest.approx(strong["win_chance"] * stats.strength[1])
    assert strong["target_closeness"] == pytest.approx(strong["win_chance"] * (40 / 42) ** 2)


def leader_board(leader_share):
    """Player 1 holds ``leader_share`` territories and players 2 to 5 share
    all but player 0's five; every territory has 3 armies. Player 0 holds
    Ukraine (20) and can attack Afghanistan (player 1) or Middle East
    (player 2)."""
    ids = list(T)
    mine = ["ukraine", "scandinavia", "northern_europe", "southern_europe", "ural"]
    rest = [t for t in ids if t not in mine and t not in ("afghanistan", "middle_east")]
    shares = {0: mine, 1: ["afghanistan"] + rest[: leader_share - 1], 2: ["middle_east"], 3: [], 4: [], 5: []}
    for i, t in enumerate(rest[leader_share - 1 :]):
        shares[2 + i % 4].append(t)
    state = share_out(shares)
    state.armies[T["ukraine"]] = 20
    return state


def test_leader_gap_is_only_for_the_leader_and_grows_with_their_lead():
    state = leader_board(12)
    stats = board_stats(state.owners.tolist(), state.armies.tolist(), 6)
    assert stats.leader == 1 and 0 < stats.dominance < 1
    on_leader, on_other = attack(state, "ukraine", "afghanistan"), attack(state, "ukraine", "middle_east")
    assert on_leader["leader_gap"] == pytest.approx(on_leader["win_chance"] * stats.dominance)
    assert on_other["leader_gap"] == 0
    bigger = leader_board(20)
    assert attack(bigger, "ukraine", "afghanistan")["leader_gap"] > on_leader["leader_gap"]


def test_press_win_grows_with_my_share_of_the_board():
    small = board({"brazil": 10}, {"north_africa": (2, 3)})
    big = small.copy()
    big.owners[:22] = 0
    big.owners[T["north_africa"]] = 2
    assert attack(big, "brazil", "north_africa")["press_win"] > attack(small, "brazil", "north_africa")["press_win"] > 0


def south_america_owned(**fields):
    """Player 0 owns South America, with Brazil (2) facing North Africa (10),
    and big stacks in Western and Southern Europe."""
    mine = {"venezuela": 1, "peru": 1, "brazil": 2, "argentina": 1, "western_europe": 30, "southern_europe": 30}
    return board(mine, {"north_africa": (1, 10), "egypt": (1, 10)}, **fields)


def test_removes_threat_for_a_stack_next_to_a_continent_i_own():
    state = south_america_owned()
    f = attack(state, "western_europe", "north_africa")  # North Africa's 10 threaten Brazil (2)
    threat = 2 / 7 * battle.attacker_win_chance(9, 2)
    assert f["removes_threat"] == pytest.approx(f["win_chance"] * threat)
    assert f["removes_threat"] > 0
    assert attack(state, "southern_europe", "egypt")["removes_threat"] == 0  # Egypt borders none of it
    state.armies[T["north_africa"]] = 1  # a single army can't attack
    assert attack(state, "western_europe", "north_africa")["removes_threat"] == 0


def test_defend_continent_rewards_guarding_a_threatened_border():
    state = south_america_owned(phase="reinforce", armies_to_place=6)
    assert place(state, ("brazil", 6))["defend_continent"] > place(state, ("brazil", 4))["defend_continent"] > 0
    # Under Balanced Blitz, North Africa's 9 attackers take Brazil for sure
    # with 2 or 4 there (9 v 4 is exactly 1.0, section 4.7), so 2 more
    # changes nothing.
    assert place(state, ("brazil", 2))["defend_continent"] == 0
    assert place(state, ("argentina", 6))["defend_continent"] == 0  # nothing threatens it
    assert place(state, ("western_europe", 6))["defend_continent"] == 0  # not in a continent I own


def test_feeds_leader_is_my_losses_fighting_anyone_but_the_runaway_leader():
    state = leader_board(12)
    stats = board_stats(state.owners.tolist(), state.armies.tolist(), 6)
    other = attack(state, "ukraine", "middle_east")
    assert other["feeds_leader"] == pytest.approx(stats.dominance * other["expected_losses"])
    assert other["feeds_leader"] > 0
    assert attack(state, "ukraine", "afghanistan")["feeds_leader"] == 0  # that's the leader
    # A bigger lead: fighting someone else feeds the leader more.
    bigger = leader_board(20)
    assert attack(bigger, "ukraine", "middle_east")["feeds_leader"] > other["feeds_leader"]
    # Nothing when I'm the leader.
    me_ahead = leader_board(12)
    me_ahead.owners[me_ahead.owners == 1] = 0
    me_ahead.owners[T["afghanistan"]] = 1
    assert board_stats(me_ahead.owners.tolist(), me_ahead.armies.tolist(), 6).leader == 0
    assert attack(me_ahead, "ukraine", "middle_east")["feeds_leader"] == 0


def contain_board():
    """leader_board(12) with the leader's biggest stack, 15, on Afghanistan,
    next to my Ukraine (3) and Ural (3). Player 0 is placing 20 armies."""
    state = leader_board(12)
    state.armies[T["afghanistan"]] = 15
    state.armies[T["ukraine"]] = 3
    state.phase, state.armies_to_place = "reinforce", 20
    return state


def test_contain_leader_rewards_armies_facing_the_leaders_biggest_stack():
    state = contain_board()
    stats = board_stats(state.owners.tolist(), state.armies.tolist(), 6)
    assert stats.leader == 1 and stats.dominance > 0
    dom = stats.dominance
    # 6 of mine face it now; 4 more make 10 of 15.
    assert place(state, ("ukraine", 4))["contain_leader"] == pytest.approx(dom * 4 / 15)
    assert place(state, ("ural", 4))["contain_leader"] == pytest.approx(dom * 4 / 15)
    # It stops counting once they match the stack.
    assert place(state, ("ukraine", 20))["contain_leader"] == pytest.approx(dom * 9 / 15)
    assert place(state, ("scandinavia", 4))["contain_leader"] == 0  # doesn't face it
    # Fortifying away from it lowers it; towards it raises it.
    ctx = Context(state, 0)
    assert as_dict(dense(ctx.fortify_terms(T["ukraine"], T["scandinavia"], 2)))["contain_leader"] == pytest.approx(-dom * 2 / 15)
    assert as_dict(dense(ctx.fortify_terms(T["scandinavia"], T["ukraine"], 2)))["contain_leader"] == pytest.approx(dom * 2 / 15)
    assert as_dict(dense(ctx.fortify_terms(T["ukraine"], T["ural"], 2)))["contain_leader"] == 0  # both face it


# ---- Knockout chains -------------------------------------------------------------------


def test_knockout_and_the_cards_it_pays():
    state = board({"brazil": 10}, {"north_africa": (2, 3)})
    state.hands = ((), (), (5, 8), (), (), ())
    f = attack(state, "brazil", "north_africa")
    assert f["knockout"] == pytest.approx(f["win_chance"])
    assert f["knockout_cards"] == pytest.approx(f["win_chance"] * 2 / 5)
    state.hands = ((1, 2, 4), (), (5, 8), (), (), ())  # 3 + 2 = 5: a trade straight away
    assert attack(state, "brazil", "north_africa")["knockout_cards"] == pytest.approx(f["win_chance"])
    assert attack(state, "brazil", "peru")["knockout"] == 0  # player 1 has many territories


def test_prey_is_a_weak_player_holding_cards():
    state = board({"brazil": 20}, {"north_africa": (2, 3), "egypt": (2, 2)})
    state.hands = ((), (), (5, 8, 11, 14), (), (), ())
    f = attack(state, "brazil", "north_africa")
    assert f["prey"] > 0
    stronger = state.copy()
    stronger.armies[T["egypt"]] = 15
    assert attack(stronger, "brazil", "north_africa")["prey"] < f["prey"]
    state.hands = ((),) * 6
    assert attack(state, "brazil", "north_africa")["prey"] == 0


def test_leaves_prey_is_weakening_a_card_holder_the_leader_can_finish():
    # Player 1, the leader, holds 39 territories; player 2 holds North Africa
    # (3) and Egypt (2), both next to player 1, and 3 cards.
    state = board({"brazil": 20}, {"north_africa": (2, 3), "egypt": (2, 2)})
    state.hands = ((), (), (5, 8, 11), (), (), ())
    ctx = Context(state, 0)
    now = ctx.prey_now(2)
    assert now == pytest.approx(ctx.prey_for_leader(2, 5, 2)) and now > 0
    # Taking North Africa leaves them weaker, with one territory: better prey.
    weaken = attack(state, "brazil", "north_africa")
    assert weaken["leaves_prey"] > 0
    w = weaken["win_chance"]
    assert w == 1.0  # Balanced Blitz 19 v 3
    assert weaken["leaves_prey"] == pytest.approx(ctx.prey_for_leader(2, 2, 1) - now)
    # Knocking them out takes the prey off the table.
    alone = board({"brazil": 20}, {"north_africa": (2, 3)})
    alone.hands = state.hands
    finish = attack(alone, "brazil", "north_africa")
    assert finish["leaves_prey"] == pytest.approx(-Context(alone, 0).prey_now(2))
    assert finish["leaves_prey"] < 0
    # No cards, or attacking the leader: nothing.
    state.hands = ((),) * 6
    assert attack(state, "brazil", "north_africa")["leaves_prey"] == 0
    state.hands = ((), (5, 8, 11), (), (), (), ())
    assert attack(state, "brazil", "venezuela")["leaves_prey"] == 0
    # A leader holding cards too: their two hands make a trade, so the prey is worth more.
    both = board({"brazil": 20}, {"north_africa": (2, 3), "egypt": (2, 2)})
    both.hands = ((), (1, 2), (5, 8, 11), (), (), ())
    assert Context(both, 0).prey_now(2) > now


def test_my_knockout_risk_rises_with_cards_and_weakness():
    # Player 0 is small and holds 4 cards; player 1 is much stronger.
    state = board({"brazil": 6, "peru": 1}, {"north_africa": (2, 2)}, phase="trade", armies_to_place=3)
    state.hands = ((0, 1, 2, 3),) + ((),) * 5
    ctx = Context(state, 0)
    assert ctx.risk(4, 10) > ctx.risk(2, 10) > 0
    assert ctx.risk(4, 30) < ctx.risk(4, 10)
    assert as_dict(dense(ctx.trade_terms((0, 1, 2))))["my_knockout_risk"] < 0  # fewer cards, more troops
    state.phase = "attack"
    assert attack(state, "brazil", "north_africa")["my_knockout_risk"] > 0  # losses weaken me
    state.hands = ((),) * 6
    assert attack(state, "brazil", "north_africa")["my_knockout_risk"] == 0


# ---- Greed limits ----------------------------------------------------------------------


def test_thin_after_is_the_chance_of_losing_the_territory_again():
    calm = board({"brazil": 8}, {"north_africa": (2, 2), "egypt": (3, 1)})
    angry = board({"brazil": 8}, {"north_africa": (2, 2), "egypt": (3, 20)})
    f_calm, f_angry = attack(calm, "brazil", "north_africa"), attack(angry, "brazil", "north_africa")
    assert f_angry["thin_after"] > f_calm["thin_after"]
    _, _, _, survivors = blitz_stats(7, 2, "balanced")
    retake = Context(angry, 0).take_chance(T["north_africa"], round(survivors))
    assert f_angry["thin_after"] == pytest.approx(f_angry["win_chance"] * retake)


def test_bonus_breaks_only_after_breaking_another_players_bonus_this_turn():
    africa = {t: (2, 1) for t in ("north_africa", "egypt", "east_africa", "congo", "south_africa", "madagascar")}
    state = board({"brazil": 9}, africa)
    memory = Memory(6)
    assert attack(state, "brazil", "north_africa", memory)["bonus_breaks"] == 0
    memory.broken_this_turn = {3}
    f = attack(state, "brazil", "north_africa", memory)
    assert f["bonus_breaks"] == pytest.approx(f["win_chance"])
    memory.broken_this_turn = {2}  # the same player again
    assert attack(state, "brazil", "north_africa", memory)["bonus_breaks"] == 0


AFRICA = ("north_africa", "egypt", "east_africa", "congo", "south_africa", "madagascar")


def test_bonus_retaliation_grows_with_how_hard_the_bonus_holder_can_hit_back():
    # Player 2 owns Africa. I hold Brazil (9) and Southern Europe (1);
    # theirs next to mine are North Africa and Egypt.
    weak = board({"brazil": 9, "southern_europe": 1}, {t: (2, 1) for t in AFRICA})
    strong = board({"brazil": 9, "southern_europe": 1}, {t: (2, 1) for t in AFRICA})
    strong.armies[T["egypt"]] = 8
    f_weak, f_strong = attack(weak, "brazil", "north_africa"), attack(strong, "brazil", "north_africa")
    assert f_weak["win_chance"] == f_strong["win_chance"]
    w = f_weak["win_chance"]
    assert f_weak["bonus_retaliation"] == pytest.approx(w * 2 / (2 + 10))
    assert f_strong["bonus_retaliation"] == pytest.approx(w * 9 / (9 + 10))
    # Not breaking a bonus: nothing.
    split = board({"brazil": 9, "southern_europe": 1}, {t: (2, 1) for t in AFRICA[:-1]})
    assert attack(split, "brazil", "north_africa")["bonus_retaliation"] == 0


def test_bonus_truce_is_breaking_the_bonus_of_a_player_who_left_mine_alone():
    state = board({"brazil": 9}, {t: (2, 1) for t in AFRICA})
    memory = Memory(6)
    f = attack(state, "brazil", "north_africa", memory)
    assert f["bonus_truce"] == 0
    memory.bonus_respect[2][0] = 2  # player 2 left my bonus alone twice
    assert attack(state, "brazil", "north_africa", memory)["bonus_truce"] == pytest.approx(f["win_chance"] * 2 / RESPECT_FULL)
    memory.bonus_respect[2][0] = 9
    assert attack(state, "brazil", "north_africa", memory)["bonus_truce"] == pytest.approx(f["win_chance"])  # at most 1
    memory.bonus_respect[3][0] = 9  # someone else's respect doesn't count
    memory.bonus_respect[2][0] = 0
    assert attack(state, "brazil", "north_africa", memory)["bonus_truce"] == 0
    # Not breaking a bonus: nothing.
    memory.bonus_respect[2][0] = 4
    split = board({"brazil": 9}, {t: (2, 1) for t in AFRICA[:-1]})
    assert attack(split, "brazil", "north_africa", memory)["bonus_truce"] == 0


def test_becomes_leader_when_a_capture_puts_me_ahead_early():
    behind = board({"brazil": 9}, {"north_africa": (2, 2)})
    assert attack(behind, "brazil", "north_africa")["becomes_leader"] == 0  # player 1 holds 40
    ids = list(T)
    mine = [t for t in ids[:21] if t != "venezuela"]  # 20 territories
    ahead = share_out({0: mine, 1: ["venezuela"] + ids[21:30], 2: ids[30:]}, rules=RuleSet(num_players=3))
    ahead.armies[T["central_america"]] = 10
    f = attack(ahead, "central_america", "venezuela")  # 20 + 1 against 12 at most
    assert f["becomes_leader"] == pytest.approx(f["win_chance"] * min(1, (21 - 12) / 7) * (1 - 21 / 42))


# ---- Relationships ---------------------------------------------------------------------


def test_relationship_features_follow_memory():
    state = board({"brazil": 12}, {"north_africa": (2, 2), "egypt": (3, 2)})
    memory = Memory(6)
    quiet = attack(state, "brazil", "north_africa", memory)
    for name in ("truce_partner", "hit_back", "grudge", "ongoing_war", "join_in"):
        assert quiet[name] == 0, name
    w = quiet["win_chance"]
    memory.quiet[0][2] = memory.quiet[2][0] = 4
    memory.attacks[2][0] = 1.5  # player 2 has attacked me
    memory.taken[2][0] = 2.0  # and taken 2 territories
    memory.attacks[0][2] = 3.0  # I've been fighting player 2
    f = attack(state, "brazil", "north_africa", memory)
    assert f["truce_partner"] == pytest.approx(4 / TRUCE_FULL)
    assert f["hit_back"] == pytest.approx(w * 0.5)
    assert f["grudge"] == pytest.approx(w * 0.5)
    assert f["ongoing_war"] == pytest.approx(w)
    memory.bonuses_broken[2][0] = 1.0
    assert attack(state, "brazil", "north_africa", memory)["grudge"] == pytest.approx(w)  # capped at 1
    # Joining in: only against the leader (player 1), and others must be at it.
    state.armies[T["peru"]] = 2
    memory.attacks[3][1] = 2.0
    assert attack(state, "brazil", "peru", memory)["join_in"] == pytest.approx(w * 0.5)
    assert attack(state, "brazil", "north_africa", memory)["join_in"] == 0


def test_kingmaking_is_knocking_out_a_minor_player_while_the_leader_runs_away():
    state = board({"brazil": 10}, {"north_africa": (2, 3)})  # player 1, the leader, holds 40
    stats = board_stats(state.owners.tolist(), state.armies.tolist(), 6)
    f = attack(state, "brazil", "north_africa")
    assert f["kingmaking"] == pytest.approx(f["win_chance"] * stats.dominance)
    assert f["kingmaking"] > 0
    state.hands = ((1, 2, 4), (), (5, 8), (), (), ())  # the knockout pays a trade: not kingmaking
    assert attack(state, "brazil", "north_africa")["kingmaking"] == 0
    state.hands = ((),) * 6
    state.armies[T["peru"]] = 3
    assert attack(state, "brazil", "peru")["kingmaking"] == 0  # that's the leader itself


# ---- Against real games ------------------------------------------------------------------


# Features that can stay 0 through these three games (the champion's weights
# and the hand-set M5 step 2 weights, three seats each): a knockout whose forced trade sets up a second knockout, a trade
# whose armies make a knockout possible, and knocking out a minor player
# while the leader runs away. Hand-made boards test them (test_knockout.py,
# test_trade_or_wait.py and
# test_kingmaking_is_knocking_out_a_minor_player_while_the_leader_runs_away).
RARE = {"kill_chain", "trade_knockout", "kingmaking"}


def test_scores_equal_weights_dot_features_and_every_feature_gets_used():
    """In real games, every candidate's score is exactly weights · features,
    and every feature, bar a few rare ones, is non-zero somewhere. The
    champion alternates with the hand-set M5 step 2 weights: six evolved
    champions can sit out all 200 rounds with nobody weak enough to knock
    out, so the knockout features would never come up."""
    seen = set()
    checked = 0
    for seed, rules in [(1, RuleSet()), (2, RuleSet()), (4, RuleSet(fortify_mode="adjacent"))]:
        children = np.random.SeedSequence(seed).spawn(6)
        bots = [HeuristicBot((DEFAULT, DEFAULT_M5S2)[p % 2], np.random.default_rng(s)) for p, s in enumerate(children)]
        rng = np.random.default_rng(seed)
        state = new_game(rules, rng)
        decisions = 0
        while state.phase != "game_over":
            bot = bots[state.current_player]
            if decisions % 3 == 0:
                for score, action, features, _ in bot.options(state):
                    f = features()
                    assert score == pytest.approx(sum(w * x for w, x in zip(bot.w, f)), abs=1e-9), action
                    seen |= {name for name, x in zip(FEATURE_NAMES, f) if x}
                    checked += 1
            action = bot.choose_action(state)
            after = step(state, action, rng)
            for b in bots:
                b.observe(state, action, after)
            state, decisions = after, decisions + 1
    assert checked > 10_000
    assert seen >= set(FEATURE_NAMES) - RARE, set(FEATURE_NAMES) - RARE - seen
