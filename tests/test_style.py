"""eval/style.py: each style number, counted from hand-made moves, and the
sums the tournament makes of them."""

import numpy as np
import pytest
from positions import T, board, watched_step

from bots.memory import TRUCE_TURNS
from bots.odds import win_chance
from engine.actions import Attack, EndAttack, MoveIn, Place, SkipFortify, SkipTrade, TradeCards
from engine.rules import RuleSet
from eval.style import COUNTS, StyleStats, style_summary, style_table
from eval.tournament import run_tournament

THREE = RuleSet(num_players=3)
AUSTRALIA = ("indonesia", "new_guinea", "western_australia", "eastern_australia")


def pass_turn(state, rng, *watchers):
    """A whole turn without attacking: every army on the player's first territory."""
    first = int(np.flatnonzero(state.owners == state.current_player)[0])
    for action in (Place(first, state.armies_to_place), EndAttack(), SkipFortify()):
        state = watched_step(state, action, rng, *watchers)
    return state


def end_turn(state, rng, *watchers):
    for action in (EndAttack(), SkipFortify()):
        state = watched_step(state, action, rng, *watchers)
    return state


def place_all(state, tid, rng, *watchers):
    return watched_step(state, Place(T[tid], state.armies_to_place), rng, *watchers)


def test_an_attack_counts_once_per_territory_per_turn_with_its_win_chance_and_losses():
    rng, style = np.random.default_rng(3), StyleStats(3)
    state = board({"siam": 12}, {"indonesia": (2, 6)}, rules=THREE)
    chance = win_chance(11, 6, state.rules.dice_mode)  # a single roll counts as blitzing with all but one
    state = watched_step(state, Attack(T["siam"], T["indonesia"], blitz=False), rng, style)
    while state.owners[T["indonesia"]] != 0:
        state = watched_step(state, Attack(T["siam"], T["indonesia"], blitz=False), rng, style)
    lost = 12 - int(state.armies[T["siam"]])  # what's left before the move-in
    c = style.counts[0]
    assert c["attacks"] == 1 and c["win_chance"] == pytest.approx(chance)
    assert c["armies_lost"] == lost and c["captures"] == 1
    assert c["bonus_breaks"] == 0 and c["knockouts"] == 1  # Indonesia was player 2's only territory


def test_a_blitz_counts_the_troops_committed_and_a_new_territory_is_a_new_attack():
    rng, style = np.random.default_rng(0), StyleStats(3)
    state = board({"siam": 30}, {"indonesia": (2, 1), "new_guinea": (2, 1)}, rules=THREE)
    state = watched_step(state, Attack(T["siam"], T["indonesia"], commit=5), rng, style)
    assert style.counts[0]["win_chance"] == pytest.approx(win_chance(5, 1, state.rules.dice_mode))
    state = watched_step(state, MoveIn(state.pending_move_in[2]), rng, style)
    state = watched_step(state, Attack(T["indonesia"], T["new_guinea"]), rng, style)
    assert style.counts[0]["attacks"] == 2 and style.counts[0]["captures"] == 2
    assert style.counts[0]["knockouts"] == 1  # only the second took player 2's last territory


def test_breaking_a_continent_bonus():
    rng, style = np.random.default_rng(0), StyleStats(3)
    state = board({"siam": 30}, {t: (2, 1) for t in AUSTRALIA}, rules=THREE)
    state = watched_step(state, Attack(T["siam"], T["indonesia"]), rng, style)
    assert style.counts[0]["bonus_breaks"] == 1 and style.counts[0]["knockouts"] == 0


def test_rounds_holding_a_continent_count_the_turns_that_begin_with_one():
    rng, style = np.random.default_rng(0), StyleStats(3)
    # Player 0 holds Australia; player 2 holds nothing whole.
    state = board({t: 3 for t in AUSTRALIA}, {"siam": (2, 3), "india": (2, 3)}, rules=THREE)
    state = end_turn(state, rng, style)  # player 0's first turn began holding it
    state = pass_turn(state, rng, style)  # player 1 (holds the rest of the map, so several continents)
    state = pass_turn(state, rng, style)  # player 2
    state = pass_turn(state, rng, style)  # player 0 again, then player 1's second turn begins
    assert style.counts[0]["turns"] == 2 and style.counts[0]["continent_turns"] == 2
    assert style.counts[1]["turns"] == 2 and style.counts[1]["continent_turns"] == 2
    assert style.counts[2]["turns"] == 1 and style.counts[2]["continent_turns"] == 0


@pytest.mark.parametrize("hits_back", [True, False])
def test_hitting_back_within_a_round(hits_back):
    rng, style = np.random.default_rng(0), StyleStats(3)
    state = board({"siam": 3, "china": 3}, {"india": (1, 20), "indonesia": (2, 2)}, rules=THREE)
    state = end_turn(state, rng, style)
    # Player 1 attacks player 0 from India and fails to take China (blitz with 2).
    state = place_all(state, "india", rng, style)
    state = watched_step(state, Attack(T["india"], T["siam"], commit=1), rng, style)
    state = end_turn(state, rng, style)
    state = pass_turn(state, rng, style)  # player 2
    assert state.current_player == 0 and style._chances == {1}
    state = place_all(state, "china", rng, style)
    if hits_back:
        state = watched_step(state, Attack(T["china"], T["india"], commit=1), rng, style)
    state = end_turn(state, rng, style)
    c = style.counts[0]
    assert (c["hit_back_chances"], c["hit_backs"]) == (1, 1 if hits_back else 0)
    # Player 1's turn has begun: a chance to hit back at player 0 if player 0 attacked.
    assert state.current_player == 1 and style._chances == ({0} if hits_back else set())


def test_no_chance_to_hit_back_at_a_player_who_no_longer_borders_you():
    rng, style = np.random.default_rng(1), StyleStats(3)
    # Player 1 holds India (next to player 0's Siam) and Argentina; player 2 holds the rest.
    state = board({"siam": 3}, {"india": (1, 5), "argentina": (1, 1)}, rules=THREE, rest=2)
    state = end_turn(state, rng, style)
    state = place_all(state, "india", rng, style)
    state = watched_step(state, Attack(T["india"], T["siam"], commit=1), rng, style)  # player 1 attacks player 0
    state = end_turn(state, rng, style)
    state = place_all(state, "middle_east", rng, style)
    state = watched_step(state, Attack(T["middle_east"], T["india"]), rng, style)  # player 2 takes India
    assert state.owners[T["india"]] == 2
    state = watched_step(state, MoveIn(state.pending_move_in[2]), rng, style)
    state = end_turn(state, rng, style)
    assert state.current_player == 0 and style._chances == set()  # player 1 is out of reach
    state = end_turn(place_all(state, "siam", rng, style), rng, style)
    assert style.counts[0]["hit_back_chances"] == 0


def test_attacks_on_truce_partners():
    rng, style = np.random.default_rng(0), StyleStats(3)
    state = board({"siam": 3, "china": 3}, {"india": (1, 3), "indonesia": (2, 3)}, rules=THREE)
    state = end_turn(state, rng, style)
    while style.memory.quiet[0][1] < TRUCE_TURNS or state.current_player != 0:
        state = pass_turn(state, rng, style)
    assert 1 in style._truce
    state = place_all(state, "china", rng, style)
    state = watched_step(state, Attack(T["china"], T["india"], commit=1), rng, style)
    assert style.counts[0]["attacks"] == 1 and style.counts[0]["truce_attacks"] == 1
    assert style.memory.quiet[0][1] == 0  # the truce is over...
    # ...but it was judged at the start of the turn, so another attack on player 1 this turn
    # is on a truce partner too.
    state = watched_step(state, Attack(T["china"], T["mongolia"], commit=1), rng, style)
    assert style.counts[0]["attacks"] == 2 and style.counts[0]["truce_attacks"] == 2


def test_the_leader_ratio_compares_attacks_on_the_leader_with_the_leaders_share_of_targets():
    rng, style = np.random.default_rng(0), StyleStats(3)
    # Player 1 owns most of the map (the leader); player 2 holds Indonesia. Player 0 in Siam can
    # attack India and China (player 1's) or Indonesia (player 2's): the leader's share is 2/3.
    state = board({"siam": 10}, {"indonesia": (2, 1)}, rules=THREE)
    state = watched_step(state, Attack(T["siam"], T["indonesia"], commit=1), rng, style)
    c = style.counts[0]
    assert c["leader_attacks"] == 1 and c["on_leader"] == 0 and c["leader_by_chance"] == pytest.approx(2 / 3)
    assert c["runaway_attacks"] == 1  # player 1 is far ahead
    state = watched_step(state, Attack(T["siam"], T["india"], commit=1), rng, style)
    assert c["leader_attacks"] == 2 and c["on_leader"] == 1
    s = style_summary([{"style": style.result()[0], "position": 2, "rounds": 1, "draw": True}])
    assert s["leader_ratio"] == pytest.approx(1 / (2 / 3 + c["leader_by_chance"] - 2 / 3))
    assert s["leader_attack_share"] == 0.5


def test_no_leader_ratio_when_you_are_the_leader():
    rng, style = np.random.default_rng(0), StyleStats(3)
    state = board({}, {"indonesia": (2, 1)}, rules=THREE, rest=0)  # player 0 owns nearly everything
    state.owners[T["india"]] = 1
    state.armies[T["siam"]] = 10
    state = watched_step(state, Attack(T["siam"], T["indonesia"], commit=1), rng, style)
    assert style.counts[0]["attacks"] == 1 and style.counts[0]["leader_attacks"] == 0


def test_summary_and_table():
    games = [
        {"style": dict.fromkeys(COUNTS, 0) | {"turns": 10, "attacks": 20, "win_chance": 18.0, "armies_lost": 30, "captures": 15,
                                               "hit_back_chances": 4, "hit_backs": 3, "bonus_breaks": 2, "knockouts": 1},
         "position": 1, "rounds": 30, "draw": False},
        {"style": dict.fromkeys(COUNTS, 0) | {"turns": 10, "attacks": 10, "win_chance": 9.0, "armies_lost": 10, "captures": 5,
                                               "continent_turns": 6},
         "position": 4, "rounds": 200, "draw": True},
    ]
    s = style_summary(games)
    assert s["games"] == 2 and s["attacks_per_turn"] == 1.5 and s["attack_win_chance"] == pytest.approx(0.9)
    assert s["armies_lost_per_capture"] == 2.0 and s["hit_back_rate"] == 0.75 and s["leader_ratio"] is None
    assert s["bonus_breaks_per_game"] == 1.0 and s["continent_rounds_per_game"] == 3.0 and s["knockouts_per_game"] == 0.5
    assert s["average_position"] == 2.5 and s["rounds_per_game"] == 115 and s["draws"] == 1 and s["draw_rate"] == 0.5
    table = style_table([("Some bot", s)])
    assert table.count("\n") == 2 and "| Some bot | 1.50 | 90% |" in table and "–" in table  # no leader ratio
    assert style_summary([]) is None


def test_the_tournament_keeps_the_candidates_style_in_every_game():
    s = run_tournament("heuristic_aggressive", "greedy", seeds=[0], rules=RuleSet(max_rounds=8), workers=1)
    assert all(set(g["style"]) == set(COUNTS) for g in s["results"])
    assert s["style"]["games"] == 6
    assert s["style"]["totals"]["attacks"] == sum(g["style"]["attacks"] for g in s["results"])
    assert sum(g["style"]["turns"] for g in s["results"]) > 0


def test_optional_trades_waits_and_trades_paying_10():
    rng = np.random.default_rng(0)
    state = board({"peru": 3}, phase="trade", armies_to_place=3)
    style = StyleStats(6)
    # 4 cards, a set of three cavalry: optional. Waiting counts.
    state.hands = ((0, 1, 4, 7),) + ((),) * 5
    watched_step(state, SkipTrade(), rng, style)
    # 3 cards, one of each: optional, traded, pays 10.
    state.hands = ((0, 1, 2),) + ((),) * 5
    watched_step(state, TradeCards((0, 1, 2)), rng, style)
    # 5 cards: forced, so not optional; three cavalry pays 6.
    state.hands = ((0, 3, 1, 4, 7),) + ((),) * 5
    watched_step(state, TradeCards((1, 4, 7)), rng, style)
    c = style.result()[0]
    assert (c["optional_trades"], c["waited"], c["trades"], c["trades_paying_10"]) == (2, 1, 2, 1)
    s = style_summary([{"style": c, "position": 1, "rounds": 1, "draw": False}])
    assert s["waited_share"] == 0.5 and s["trades_paying_10_share"] == 0.5 and s["missed_kills_per_game"] == 0


# ---- M5 step 2: cards, move-ins, stacks and Asia -------------------------------------------


def test_turns_with_a_card_and_big_move_ins_after_a_full_blitz():
    rng, style = np.random.default_rng(0), StyleStats(3)
    state = board({"siam": 40}, {"indonesia": (2, 1), "india": (2, 1), "new_guinea": (2, 1)}, rules=THREE)
    # A card grab: 3 of the 39 troops, moving in the fewest. Not a big move-in.
    state = watched_step(state, Attack(T["siam"], T["india"], commit=3), rng, style)
    assert state.owners[T["india"]] == 0
    state = watched_step(state, MoveIn(state.pending_move_in[2]), rng, style)
    # A blitz with every troop, then moving most of them in: a big move-in.
    state = watched_step(state, Attack(T["siam"], T["indonesia"]), rng, style)
    most = int(state.armies[T["siam"]]) - 1
    assert most >= 20
    state = watched_step(state, MoveIn(most), rng, style)
    state = end_turn(state, rng, style)  # player 0 captured: a card
    state = pass_turn(state, rng, style)  # player 1 didn't
    c0, c1 = style.result()[0], style.result()[1]
    assert (c0["turns"], c0["card_turns"]) == (1, 1) and (c1["turns"], c1["card_turns"]) == (1, 0)
    assert (c0["big_move_ins"], c0["big_move_ins_most"], c0["big_move_ins_half"]) == (1, 1, 0)
    assert c0["big_moved_share"] == pytest.approx(1.0)
    s = style_summary([{"style": c0, "position": 1, "rounds": 1, "draw": False}])
    assert s["card_turn_share"] == 1.0 and s["big_move_in_most_share"] == 1.0 and s["big_move_in_half_share"] == 0.0


def test_moving_about_half_in_counts_as_half():
    rng, style = np.random.default_rng(0), StyleStats(3)
    state = board({"siam": 41}, {"indonesia": (2, 1)}, rules=THREE)
    state = watched_step(state, Attack(T["siam"], T["indonesia"]), rng, style)
    most = int(state.armies[T["siam"]]) - 1
    state = watched_step(state, MoveIn(most // 2), rng, style)
    c = style.counts[0]
    assert (c["big_move_ins"], c["big_move_ins_most"], c["big_move_ins_half"]) == (1, 0, 1)


def test_small_front_line_stacks_and_rounds_holding_asia():
    rng, style = np.random.default_rng(0), StyleStats(3)
    # Siam 40 is big; China 3 and India 5 are small (under max(6, a tenth of
    # 48)); Japan 1 doesn't count (a single army).
    state = board({"siam": 40, "china": 3, "india": 5, "japan": 1}, {"indonesia": (2, 1)}, rules=THREE)
    state = end_turn(state, rng, style)
    c = style.counts[0]
    assert (c["front_stacks"], c["small_stacks"], c["asia_turns"]) == (3, 2, 0)
    asia = ("ural", "siberia", "yakutsk", "kamchatka", "irkutsk", "mongolia", "japan", "afghanistan", "china", "middle_east", "india", "siam")
    style = StyleStats(3)
    state = board({t: 3 for t in asia}, {"indonesia": (2, 1)}, rules=THREE)
    state = end_turn(state, rng, style)
    assert style.counts[0]["asia_turns"] == 1 and style.counts[0]["continent_turns"] == 1
