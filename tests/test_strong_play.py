"""M5 step 2: how strong players play (CLAUDE.md section 6), as features and
candidate moves. Each feature moves the right way in a hand-made position,
the new candidates (card grabs, move-in amounts) are offered only to bots
that weigh the new features, and the champion makes the calls the notes
describe: it grinds a weak player with a partner instead of betraying the
partner, times its knockouts, and leaves one bonus each alone at a big
table but breaks a player clearly out-earning a small one."""

import numpy as np
import pytest
from positions import T, board, share_out

from bots.features import (
    ARMIES_LOST_MOST,
    ENTRY_TERRITORIES,
    GRAB_CHANCE,
    HOLD_VALUE,
    M5S2,
    SKIPPABLE,
    Context,
    as_dict,
    blitz_stats,
    dense,
    min_attackers,
    runaway_excess,
    runaway_threshold,
)
from bots.heuristic_bot import DEFAULT, DEFAULT_M4, DEFAULT_M5S1, DEFAULT_M5S2, GRAB, HeuristicBot
from bots.memory import Memory
from engine.actions import Attack, EndAttack, MoveIn, TradeCards, move_in_choices
from engine.game import step
from engine.map_classic import CONTINENT_INDEX, CONTINENT_TERRITORIES, TERRITORY_IDS
from engine.rules import RuleSet

AMERICAS = [t for c in ("north_america", "south_america") for t in (TERRITORY_IDS[i] for i in CONTINENT_TERRITORIES[CONTINENT_INDEX[c]])]


def ids(continent):
    return [TERRITORY_IDS[i] for i in CONTINENT_TERRITORIES[CONTINENT_INDEX[continent]]]


def attack(state, source, target, memory=None, attackers=None, me=0):
    """The features of a blitz by ``me`` from ``source`` on ``target``."""
    ctx = Context(state, me, memory)
    a = int(state.armies[T[source]]) - 1 if attackers is None else attackers
    return as_dict(dense(ctx.attack_terms(T[target], a, T[source])))


def bot(weights=DEFAULT, memory=None, seed=0):
    b = HeuristicBot(weights, np.random.default_rng(seed))
    b.memory = memory
    return b


def scores(state, b):
    """Every candidate's score by action."""
    return {action: score for score, action, _, _ in b.options(state)}


# ---- The list and the old weights -------------------------------------------------------


def test_the_new_features_are_skipped_by_older_weights():
    assert M5S2 <= SKIPPABLE
    for weights in (DEFAULT_M4, DEFAULT_M5S1):
        b = bot(weights)
        assert not b.m5s2 and M5S2 <= b.skip
    assert bot(DEFAULT).m5s2


def test_older_weights_get_no_new_candidates():
    state = board({"brazil": 30}, round=5)
    for weights, grabs in ((DEFAULT_M5S1, False), (DEFAULT, True)):
        options = bot(weights).options(state)
        assert any(plan == GRAB for _, _, _, plan in options) == grabs
    moving = board({"brazil": 40, "venezuela": 2}, {"north_africa": (0, 0)}, phase="move_in", pending_move_in=(T["brazil"], T["north_africa"], 3))
    old = bot(DEFAULT_M5S1)
    assert [a.armies for _, a, _, _ in old.options(moving)] == move_in_choices(moving)
    new = bot(DEFAULT)
    assert set(move_in_choices(moving)) < {a.armies for _, a, _, _ in new.options(moving)}


# ---- Continents ---------------------------------------------------------------------------


def test_hold_value_counts_what_a_bonus_brings_and_asia_is_hardest():
    value = dict(zip(("north_america", "south_america", "europe", "africa", "asia", "australia"), HOLD_VALUE))
    assert value["australia"] == 1.0
    assert value["asia"] == min(HOLD_VALUE)
    assert value["australia"] > value["south_america"] > value["north_america"] > value["africa"] > value["europe"] > value["asia"]
    assert [len(e) for e in ENTRY_TERRITORIES] == [3, 2, 4, 3, 5, 1]


def test_continent_hold_favours_easy_continents_over_asia():
    state = board({"siam": 10, "indonesia": 10}, round=20)
    australia = attack(state, "indonesia", "new_guinea")["continent_hold"]
    asia = attack(state, "siam", "china")["continent_hold"]
    assert australia > asia > 0


# ---- Cards --------------------------------------------------------------------------------


def test_armies_lost_counts_expected_losses_in_armies_up_to_ten():
    state = board({"brazil": 8}, {"north_africa": (1, 5)}, round=20)
    lost = blitz_stats(7, 5, "balanced")[1]
    assert attack(state, "brazil", "north_africa")["armies_lost"] == pytest.approx(min(lost, ARMIES_LOST_MOST) / 10)
    big = board({"brazil": 200}, {"north_africa": (1, 150)}, round=20)
    assert attack(big, "brazil", "north_africa")["armies_lost"] == 1.0  # at most 10 armies count


def test_a_card_grab_takes_the_fewest_troops_for_90_percent_and_moves_in_the_fewest():
    # The hand-set M5 step 2 weights, which lean towards grabbing a card.
    # Evolution took card_grab to about 0 (M5 step 3): the champion sends
    # all 39 here instead.
    state = board({"brazil": 40}, round=20)
    b = bot(DEFAULT_M5S2)
    grabs = [(score, a) for score, a, _, plan in b.options(state) if plan == GRAB]
    k = min_attackers(1, GRAB_CHANCE, "balanced")
    assert grabs and all(a.commit == k for _, a in grabs)
    assert blitz_stats(k, 1, "balanced")[0] >= GRAB_CHANCE > blitz_stats(k - 1, 1, "balanced")[0]
    action = b.choose_action(state)
    assert isinstance(action, Attack) and action.commit == k  # a grab beats sending all 39
    for seed in range(20):
        after = step(state, action, np.random.default_rng(seed))
        if after.phase == "move_in":
            break
    assert after.phase == "move_in"
    assert b.choose_action(after) == MoveIn(after.pending_move_in[2])  # the fewest
    # Once something has been captured this turn there's nothing to grab.
    done = board({"brazil": 40}, round=20, captured_this_turn=True)
    assert not any(plan == GRAB for _, _, _, plan in b.options(done))


def test_a_card_grab_scores_its_win_chance_on_top_of_the_attack():
    state = board({"brazil": 40}, round=20)
    b = bot()
    for score, action, features, plan in b.options(state):
        if plan == GRAB:
            f = as_dict(features())
            assert f["card_grab"] == pytest.approx(blitz_stats(action.commit, 1, "balanced")[0])
            assert f["earns_card"] == f["card_grab"]


def test_trade_below_ten_only_when_the_trade_is_optional():
    infantry = [c for c in range(42) if c % 3 == 0]
    cavalry = [c for c in range(42) if c % 3 == 1]
    artillery = [c for c in range(42) if c % 3 == 2]
    three = (infantry[0], infantry[1], infantry[2])  # pays 4
    ten = (infantry[0], cavalry[0], artillery[0])
    for hand, cards, expected in (
        (three, three, 0.6),
        (ten, ten, 0.0),
        (three + (cavalry[1], cavalry[2]), three, 0.0),  # 5 cards: forced
    ):
        state = board({"brazil": 5}, phase="trade", hands=(hand,) + ((),) * 5, armies_to_place=3)
        f = as_dict(dense(Context(state, 0).trade_terms(cards)))
        assert f["trade_below_ten"] == pytest.approx(expected)


# ---- Moving in ------------------------------------------------------------------------------


def moving(source_armies=40, **others):
    """Player 0 has just taken North Africa from Brazil, and holds the rest
    of South America except any territory given in ``others``."""
    mine = {"brazil": source_armies, "venezuela": 2, "peru": 2, "argentina": 2}
    return board(
        {t: k for t, k in mine.items() if t not in others},
        {"north_africa": (0, 0), **others},
        phase="move_in",
        pending_move_in=(T["brazil"], T["north_africa"], 3),
        round=20,
    )


def move_in(state, k, memory=None):
    ctx = Context(state, 0, memory)
    source, target, _ = state.pending_move_in
    return as_dict(dense(ctx.move_in_terms(source, target, k)))


def test_moved_share_runs_from_the_fewest_to_all_but_one():
    state = moving()
    assert move_in(state, 3)["moved_share"] == 0.0
    assert move_in(state, 39)["moved_share"] == 1.0
    assert move_in(state, 21)["moved_share"] == pytest.approx(0.5)


def test_the_champion_moves_most_troops_in_when_the_front_moves_on():
    state = moving()
    action = bot().choose_action(state)
    assert action.armies >= 0.75 * 39


def test_move_in_amounts_include_a_guard_and_follow_up_pushes():
    # An enemy stack in Venezuela, next to Brazil, makes a guard worth sizing,
    # and 8 in Egypt, next to North Africa, a follow-up push.
    state = moving(venezuela=(1, 12), egypt=(2, 8))
    b = bot()
    amounts = b.move_in_amounts(state, Context(state, 0, None))
    fewest, most = 3, 39
    assert all(fewest <= k <= most for k in amounts)
    assert set(move_in_choices(state)) < set(amounts)
    assert min_attackers(8, 0.8, "balanced") + 1 in amounts  # enough for the push on Egypt
    assert 39 - min_attackers(12, 0.8, "balanced") in amounts  # enough left for a push on Venezuela
    guard = [k for k in amounts if k not in move_in_choices(state)]
    assert len(guard) >= 2


def test_with_two_troops_there_is_only_one_way_to_move_in():
    # The fewest is all but one: no pushes or guard to size (this once asked
    # for the odds of a battle with no attackers).
    state = moving(source_armies=2, egypt=(2, 66))
    state.pending_move_in = (T["brazil"], T["north_africa"], 1)
    b = bot()
    assert b.move_in_amounts(state, Context(state, 0, None)) == [1]
    assert b.choose_action(state) == MoveIn(1)


def test_guard_left_counts_what_the_guard_does_in_a_continent_i_hold():
    state = moving(venezuela=(1, 12))  # most of South America is mine: Brazil guards it
    small, big = move_in(state, 36)["guard_left"], move_in(state, 10)["guard_left"]
    assert big > small >= 0
    assert move_in(state, 39)["guard_left"] == 0.0  # nothing left behind


def test_second_push_needs_an_attack_from_both_territories():
    state = moving(venezuela=(1, 3))
    assert move_in(state, 39)["second_push"] == 0  # Brazil keeps 1: no attack from there
    assert move_in(state, 20)["second_push"] > 0  # both can still attack


# ---- Stacks --------------------------------------------------------------------------------


def south_america_mine(phase="reinforce", **fields):
    return board(
        {"venezuela": 3, "peru": 3, "brazil": 3, "argentina": 3},
        {"central_america": (1, 5), "north_africa": (2, 5)},
        phase=phase,
        armies_to_place=10 if phase == "reinforce" else 0,
        round=20,
        **fields,
    )


def place(state, territory, k, memory=None):
    return as_dict(dense(Context(state, 0, memory).place_terms([(T[territory], k)])))


def test_chokepoint_is_armies_on_the_ways_into_a_continent_i_hold():
    state = south_america_mine()
    assert place(state, "venezuela", 6)["chokepoint"] == pytest.approx(6 / (12 + 10))
    assert place(state, "brazil", 6)["chokepoint"] > 0
    assert place(state, "peru", 6)["chokepoint"] == 0  # not a way in


def test_trusted_border_is_armies_facing_only_truce_partners():
    memory = Memory(6)
    memory.quiet[0][1] = memory.quiet[1][0] = 8  # a long truce with the Central America player
    state = south_america_mine()
    assert place(state, "venezuela", 6, memory)["trusted_border"] == pytest.approx(6 / 22)
    assert place(state, "brazil", 6, memory)["trusted_border"] == 0  # faces player 2 too
    assert place(state, "venezuela", 6)["trusted_border"] == 0  # no truce without memory


def test_small_stacks_counts_front_line_stacks_that_bleed():
    state = board({"brazil": 1, "venezuela": 1, "peru": 20}, phase="reinforce", armies_to_place=10, round=20)
    assert place(state, "brazil", 2)["small_stacks"] == pytest.approx(0.25)  # 1 -> 3: a small stack
    grown = board({"brazil": 4, "venezuela": 1, "peru": 20}, phase="reinforce", armies_to_place=10, round=20)
    assert place(grown, "brazil", 10)["small_stacks"] == pytest.approx(-0.25)  # 4 -> 14: big now


# ---- Balance of power ----------------------------------------------------------------------


def test_the_slack_before_a_runaway_grows_with_the_players_left():
    assert [round(runaway_threshold(n), 2) for n in (6, 5, 4, 3, 2)] == [1.75, 1.6, 1.45, 1.3, 1.15]
    assert runaway_excess(1.4, 6) == 0 < runaway_excess(1.4, 3)
    assert runaway_excess(2 * runaway_threshold(4), 4) == 1.0


def five_players_one_bonus_each():
    """Five players: I hold South America, player 1 North America, the
    others the rest, none of it whole."""
    rules = RuleSet(num_players=5)
    others = {t: (1, 3) for t in ids("north_america")}
    others.update({t: (3, 2) for t in ids("africa")})
    others.update({t: (4, 2) for t in ids("asia")[:6]})
    others["egypt"] = (2, 2)
    return board(
        {"venezuela": 20, "peru": 3, "brazil": 3, "argentina": 3},
        others,
        rules=rules,
        rest=2,
        round=20,
        captured_this_turn=True,
    )


def three_players_one_out_earning():
    """Three players: player 1 holds North America and Europe and most of
    Africa, out-earning me (South America) and player 2 (the rest)."""
    rules = RuleSet(num_players=3)
    others = {t: (1, 3) for t in ids("north_america") + ids("europe") + ids("africa")[:5]}
    return board({"venezuela": 20, "peru": 3, "brazil": 3, "argentina": 3}, others, rules=rules, rest=2, round=20, captured_this_turn=True)


def test_one_bonus_each_at_a_big_table_is_not_a_runaway():
    state = five_players_one_bonus_each()
    ctx = Context(state, 0)
    assert ctx.balance[4][1] == 0  # North America at a 5-player table is fine
    f = attack(state, "venezuela", "central_america")
    assert f["runaway_target"] == f["cuts_runaway"] == 0


def test_a_player_clearly_out_earning_a_small_table_is_a_runaway():
    state = three_players_one_out_earning()
    ctx = Context(state, 0)
    assert ctx.balance[4][1] > 0.2
    f = attack(state, "venezuela", "central_america")
    assert f["runaway_target"] > 0.2 and f["cuts_runaway"] > 0
    memory = Memory(3)
    memory.quiet[0][1] = memory.quiet[1][0] = 8
    assert attack(state, "venezuela", "central_america", memory)["truce_runaway"] == pytest.approx(ctx.balance[4][1])


def test_outearns_table_is_taking_asia_not_australia():
    asia = [t for t in ids("asia") if t != "siam"]
    # Four players left: I hold Asia but Siam and Australia but one; player
    # 2 holds North America and Europe, player 3 South America and Africa.
    state = share_out(
        {
            0: asia + ["indonesia", "new_guinea", "western_australia"],
            1: ["siam", "eastern_australia"],
            2: ids("north_america") + ids("europe"),
            3: ids("south_america") + ids("africa"),
        }
    )
    state.armies[T["china"]] = 20
    state.armies[T["new_guinea"]] = 20
    last_of_asia = attack(state, "china", "siam")["outearns_table"]
    last_of_australia = attack(state, "new_guinea", "eastern_australia")["outearns_table"]
    assert last_of_asia > last_of_australia >= 0


def test_early_fight_is_early_and_away_from_home():
    early = south_america_mine(phase="attack")
    early.round = 1
    assert attack(early, "venezuela", "central_america")["early_fight"] == 1.0
    assert attack(early, "brazil", "north_africa")["early_fight"] == 1.0
    building = board({"brazil": 10, "argentina": 3}, {"peru": (1, 1), "venezuela": (1, 1)}, round=1)
    assert attack(building, "brazil", "peru")["early_fight"] == 0  # South America is home
    late = south_america_mine(phase="attack")
    late.round = 11
    assert attack(late, "venezuela", "central_america")["early_fight"] == 0


def test_death_risk_rises_when_an_outnumbered_player_loses_troops():
    weak = board({"brazil": 30, "argentina": 10}, {"north_africa": (1, 3), "peru": (2, 20)}, round=20)
    assert attack(weak, "brazil", "north_africa")["death_risk"] > 0
    strong = board({"brazil": 100, "argentina": 50}, {"north_africa": (1, 3), "peru": (2, 20)}, round=20)
    assert attack(strong, "brazil", "north_africa")["death_risk"] == 0


# ---- The trap and kill timing --------------------------------------------------------------


def trap():
    """Three players left. I (0) hold the Americas, Kamchatka and Iceland;
    player 1, my partner, most of Asia, Australia and Egypt; player 2, the
    weak one, the rest of Europe and Africa, between us. Our shared border
    has been quiet for 8 turns and player 1 has been attacking player 2."""
    rules = RuleSet(num_players=3)
    mine = AMERICAS + ["kamchatka", "iceland"]
    partner = [t for t in ids("asia") if t != "kamchatka"] + ids("australia") + ["egypt"]
    weak = [t for t in TERRITORY_IDS if t not in mine + partner]
    state = share_out({0: mine, 1: partner, 2: weak}, rules=rules)
    for t in mine:
        state.armies[T[t]] = 2
    for t in partner:
        state.armies[T[t]] = 4
    for t in weak:
        state.armies[T[t]] = 1
    state.armies[T["brazil"]] = state.armies[T["kamchatka"]] = 20
    state.armies[T["north_africa"]] = state.armies[T["yakutsk"]] = 3
    state.round = 20
    memory = Memory(3)
    memory.quiet[0][1] = memory.quiet[1][0] = 8
    memory.attacks[1][2] = 2.0
    return state, memory


def test_trap_features_find_the_partner_and_the_weak_player():
    state, memory = trap()
    ctx = Context(state, 0, memory)
    assert ctx.parity(1) > 0.5 and ctx.weakness(2) > 0.4
    on_weak = attack(state, "brazil", "north_africa", memory)
    on_partner = attack(state, "kamchatka", "yakutsk", memory)
    assert on_weak["trap_grind"] > 0 and on_weak["trap_betray"] == 0
    assert on_partner["trap_betray"] > 0 and on_partner["trap_grind"] == 0
    # Without a quiet border, or if the partner hasn't been hitting the weak player, no trap.
    memory.attacks[1][2] = 0.0
    assert attack(state, "brazil", "north_africa", memory)["trap_grind"] == 0


def test_in_the_trap_the_champion_hits_the_weak_player_not_its_partner():
    state, memory = trap()
    b = bot(DEFAULT, memory)
    action = b.choose_action(state)
    assert isinstance(action, Attack) and state.owners[action.target] == 2
    s = scores(state, bot(DEFAULT, memory))
    best_weak = max(v for a, v in s.items() if isinstance(a, Attack) and state.owners[a.target] == 2)
    best_partner = max(v for a, v in s.items() if isinstance(a, Attack) and state.owners[a.target] == 1)
    no_trap = {**DEFAULT, "trap_grind": 0.0, "trap_betray": 0.0}
    s0 = scores(state, bot(no_trap, memory))
    weak0 = max(v for a, v in s0.items() if isinstance(a, Attack) and state.owners[a.target] == 2)
    partner0 = max(v for a, v in s0.items() if isinstance(a, Attack) and state.owners[a.target] == 1)
    assert best_weak - best_partner > weak0 - partner0  # the trap features widen the gap


def kill_position(my_reserve, rival_troops):
    """Three players: player 2 holds only Argentina (2 cards), next to my
    stack on Brazil; player 1 is the rival."""
    rules = RuleSet(num_players=3)
    state = board(
        {"brazil": 12, "peru": my_reserve},
        {"argentina": (2, 2)},
        rules=rules,
        rest=1,
        round=20,
        hands=((), (), (40, 41)),
    )
    rest = [t for t in range(42) if state.owners[t] == 1]
    for i, t in enumerate(rest):
        state.armies[t] = rival_troops // len(rest) + (i < rival_troops % len(rest))
    return state


def test_kill_strength_is_how_strong_a_knockout_leaves_me():
    strong = attack(kill_position(100, 40), "brazil", "argentina")
    weak = attack(kill_position(1, 400), "brazil", "argentina")
    assert strong["kill_chance"] > 0.9 and weak["kill_chance"] > 0.9
    assert strong["kill_strength"] > 0 > weak["kill_strength"]
    assert weak["kill_strength"] >= -1


def test_a_knockout_that_leaves_me_strong_scores_higher():
    def kill_score(state):
        s = scores(state, bot())
        return s[Attack(T["brazil"], T["argentina"], blitz=True, commit=11)]

    assert kill_score(kill_position(100, 40)) > kill_score(kill_position(1, 400))


# ---- One bonus each, or a runaway -----------------------------------------------------------


def test_one_bonus_each_is_left_alone_at_a_five_player_table():
    state = five_players_one_bonus_each()
    memory = Memory(5)
    memory.quiet[0][1] = memory.quiet[1][0] = 8
    action = bot(DEFAULT, memory).choose_action(state)
    assert not (isinstance(action, Attack) and state.owners[action.target] == 1)


def test_a_runaway_at_a_three_player_table_is_broken():
    state = three_players_one_out_earning()
    memory = Memory(3)
    memory.quiet[0][1] = memory.quiet[1][0] = 8
    action = bot(DEFAULT, memory).choose_action(state)
    assert action == Attack(T["venezuela"], T["central_america"], blitz=True, commit=19)
