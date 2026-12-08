"""bots/memory.py: what every player has done to every other, from public
information only. Hand-made positions check each record, how it fades, and
that hidden cards never change what is remembered."""

import numpy as np
import pytest
from positions import T, board, scramble, watched_step

from bots.features import board_stats
from bots.heuristic_bot import default_bot
from bots.memory import ABLE_CHANCE, DECAY, GRUDGE_DECAY, TRUCE_TURNS, Memory
from engine.actions import Attack, EndAttack, MoveIn, Place, SkipFortify, TradeCards
from engine.game import new_game, step
from engine.rules import RuleSet

THREE = RuleSet(num_players=3)


def three_players(**fields):
    """Player 0 holds Ukraine (4) and its neighbours in Europe; player 2
    holds Ural (10) and Afghanistan (10); player 1 everything else. Player 0
    attacks; turn order 0, 1, 2."""
    mine = {"ukraine": 4, "scandinavia": 1, "northern_europe": 1, "southern_europe": 1}
    others = {"ural": (2, 10), "afghanistan": (2, 10)}
    return board(mine, others, rules=THREE, **fields)


def finish_turn(state, rng, *watchers):
    """End the current player's attacks and skip fortifying."""
    for action in (EndAttack(), SkipFortify()):
        state = watched_step(state, action, rng, *watchers)
    return state


def pass_turn(state, rng, *watchers):
    """A whole turn without attacking: every army on the player's first territory."""
    first = int(np.flatnonzero(state.owners == state.current_player)[0])
    state = watched_step(state, Place(first, state.armies_to_place), rng, *watchers)
    return finish_turn(state, rng, *watchers)


def test_an_attack_counts_once_per_territory_per_turn():
    rng, memory = np.random.default_rng(0), Memory(3)
    state = three_players()
    roll = Attack(T["ukraine"], T["ural"], blitz=False, dice=3)  # 10 defenders: no capture in one roll
    state = watched_step(state, roll, rng, memory)
    state = watched_step(state, roll, rng, memory)
    assert memory.attacks[0][2] == 1.0  # two single rolls on Ural: one attack
    state = watched_step(state, Attack(T["ukraine"], T["afghanistan"], blitz=False, dice=1), rng, memory)
    assert memory.attacks[0][2] == 2.0  # a second territory of player 2
    assert memory.attacks[0][1] == memory.attacks[2][0] == 0.0
    assert memory.taken[0][2] == 0.0


def test_captures_and_broken_continent_bonuses_are_recorded():
    rng, memory = np.random.default_rng(0), Memory(3)
    australia = {t: (2, 1) for t in ("indonesia", "new_guinea", "western_australia", "eastern_australia")}
    state = board({"siam": 31}, australia, rules=THREE)
    state = watched_step(state, Attack(T["siam"], T["indonesia"]), rng, memory)  # 30 v 1: always taken
    assert state.owners[T["indonesia"]] == 0
    assert memory.taken[0][2] == 1.0 and memory.bonuses_broken[0][2] == 1.0
    assert memory.broken_this_turn == {2}
    # Breaking it is about owning it whole: the next capture there breaks nothing new.
    state = watched_step(state, _move_in_all(state), rng, memory)
    state = watched_step(state, Attack(T["indonesia"], T["new_guinea"]), rng, memory)
    assert memory.taken[0][2] == 2.0 and memory.bonuses_broken[0][2] == 1.0
    # The next turn starts with nobody's bonus broken yet.
    state = watched_step(state, _move_in_all(state), rng, memory)
    state = finish_turn(state, rng, memory)
    assert memory.broken_this_turn == set()


def test_a_broken_bonus_records_the_round_and_who_broke_it():
    rng, memory = np.random.default_rng(0), Memory(3)
    australia = {t: (2, 1) for t in ("indonesia", "new_guinea", "western_australia", "eastern_australia")}
    state = board({"siam": 31}, australia, rules=THREE, round=6)
    assert memory.last_bonus_break[0][2] is None
    state = watched_step(state, Attack(T["siam"], T["indonesia"]), rng, memory)
    assert memory.last_bonus_break[0][2] == 6
    assert memory.last_bonus_break[2][0] is None and memory.last_bonus_break[0][1] is None


AUSTRALIA = ("indonesia", "new_guinea", "western_australia", "eastern_australia")


def respect_board(siam):
    """Player 2 holds Australia (1 on each); player 0 holds Siam, next to
    Indonesia; player 1 holds everything else, none of it next to
    Australia. Player 0 attacks."""
    return board({"siam": siam}, {t: (2, 1) for t in AUSTRALIA}, rules=THREE)


def test_leaving_a_bonus_alone_while_able_to_break_it_counts_as_respect():
    rng, memory = np.random.default_rng(0), Memory(3)
    state = respect_board(10)  # 9 v 1: able to break it
    state = finish_turn(state, rng, memory)
    assert memory.bonus_respect[0][2] == 1
    assert memory.bonus_respect[1][2] == 0 and memory.bonus_respect[2][0] == 0
    state = pass_turn(state, rng, memory)  # player 1: nothing next to Australia, so not able
    assert memory.bonus_respect[1][2] == 0
    state = pass_turn(state, rng, memory)  # player 2
    state = pass_turn(state, rng, memory)  # player 0 again: a second turn of respect
    assert memory.bonus_respect[0][2] == 2
    # Attacking the bonus, even without breaking it, ends the respect.
    state = pass_turn(state, rng, memory)
    state = pass_turn(state, rng, memory)
    assert state.current_player == 0
    state = watched_step(state, Place(T["siam"], state.armies_to_place), rng, memory)
    state.armies[T["indonesia"]] = 50  # so a single roll can't take it
    state = watched_step(state, Attack(T["siam"], T["indonesia"], blitz=False, dice=1), rng, memory)
    assert state.owners[T["indonesia"]] == 2
    assert memory.bonus_respect[0][2] == 0
    state = finish_turn(state, rng, memory)
    assert memory.bonus_respect[0][2] == 0  # not that turn either
    assert memory.last_bonus_break[0][2] is None  # tried, but didn't break it


def test_a_bonus_out_of_reach_earns_no_respect():
    rng, memory = np.random.default_rng(0), Memory(3)
    state = respect_board(2)  # 1 v 1: a 36.5% blitz, below ABLE_CHANCE
    assert ABLE_CHANCE == 0.5
    finish_turn(state, rng, memory)
    assert memory.bonus_respect[0][2] == 0


def _move_in_all(state):
    source, _, _ = state.pending_move_in
    return MoveIn(int(state.armies[source]) - 1)


def test_quiet_borders_count_up_to_a_truce_and_an_attack_breaks_it():
    rng, memory = np.random.default_rng(0), Memory(3)
    state = three_players(phase="reinforce", armies_to_place=3)
    # Turns by players 0, 1, 2, 0. Players 0 and 2 share a border (Ukraine
    # with Ural and Afghanistan): each of their turns counts, player 1's don't.
    for _ in range(4):
        state = pass_turn(state, rng, memory)
    assert memory.quiet[0][2] == memory.quiet[2][0] == 3
    assert memory.quiet[0][1] == 3  # turns by 0, 1 and 0 again; player 2's turn isn't theirs
    for _ in range(4):  # players 1, 2, 0, 1
        state = pass_turn(state, rng, memory)
    assert memory.quiet[0][2] == 5 >= TRUCE_TURNS
    state = pass_turn(state, rng, memory)  # player 2
    # Player 0's turn: attacking player 2 now breaks the truce.
    assert state.current_player == 0
    state = watched_step(state, Place(T["ukraine"], state.armies_to_place), rng, memory)
    state = watched_step(state, Attack(T["ukraine"], T["ural"], blitz=False, dice=1), rng, memory)
    assert memory.quiet[0][2] == memory.quiet[2][0] == 0
    assert memory.truces_broken[0][2] == 1.0 and memory.truces_broken[2][0] == 0.0
    # The turn it was broken in doesn't count as quiet.
    state = finish_turn(state, rng, memory)
    assert memory.quiet[0][2] == 0


def test_players_without_a_shared_border_build_no_truce():
    rng, memory = np.random.default_rng(0), Memory(3)
    # Player 2 holds only Argentina, which borders nothing of player 0's.
    state = board({"ukraine": 4}, {"argentina": (2, 3)}, rules=THREE, phase="reinforce", armies_to_place=3)
    for _ in range(6):
        state = pass_turn(state, rng, memory)
    assert memory.quiet[0][2] == 0
    assert memory.quiet[0][1] > 0  # player 1 surrounds Ukraine


def test_attacks_fade_each_round_and_grudges_fade_more_slowly():
    rng, memory = np.random.default_rng(0), Memory(3)
    australia = {t: (2, 1) for t in ("indonesia", "new_guinea", "western_australia", "eastern_australia")}
    state = board({"siam": 31, "ukraine": 2}, australia, rules=THREE)
    state = watched_step(state, Attack(T["siam"], T["indonesia"]), rng, memory)
    state = watched_step(state, _move_in_all(state), rng, memory)
    state = finish_turn(state, rng, memory)
    assert (memory.attacks[0][2], memory.taken[0][2], memory.bonuses_broken[0][2]) == (1.0, 1.0, 1.0)
    state = pass_turn(state, rng, memory)  # player 1
    assert memory.attacks[0][2] == 1.0  # still round 1
    state = pass_turn(state, rng, memory)  # player 2: round 2 starts
    assert state.round == 2
    assert memory.attacks[0][2] == pytest.approx(DECAY)
    assert memory.taken[0][2] == pytest.approx(GRUDGE_DECAY)
    assert memory.bonuses_broken[0][2] == pytest.approx(GRUDGE_DECAY)
    for _ in range(3):
        state = pass_turn(state, rng, memory)  # one more round
    assert memory.attacks[0][2] == pytest.approx(DECAY**2)
    assert memory.taken[0][2] == pytest.approx(GRUDGE_DECAY**2)
    assert DECAY < GRUDGE_DECAY < 1


def test_income_counts_reinforcements_and_card_trades_with_the_bonus():
    rng, memory = np.random.default_rng(0), Memory(3)
    # Alaska, Northwest Territory, Greenland: infantry, cavalry, artillery =
    # 10 armies, +2 on Alaska, which player 0 owns.
    hand = (T["alaska"], T["northwest_territory"], T["greenland"])
    state = three_players(phase="trade", armies_to_place=3)
    state.owners[T["alaska"]] = 0
    state.hands = (hand, (), ())
    state.draw_pile = tuple(c for c in state.draw_pile if c not in hand)
    state = watched_step(state, TradeCards(hand), rng, memory)
    assert state.armies_to_place == 13 and state.armies[T["alaska"]] == 3
    state = pass_turn(state, rng, memory)
    assert memory.income[0] == 3 + 10 + 2
    assert memory.income[1] is None  # its turn hasn't ended yet
    reinforcements = state.armies_to_place  # player 1's, no cards to trade
    state = pass_turn(state, rng, memory)
    assert memory.income[1] == reinforcements > 3


def test_the_leader_is_tracked_with_the_round_they_took_the_lead():
    rng, memory = np.random.default_rng(0), Memory(3)
    state = three_players(phase="reinforce", armies_to_place=3)
    assert memory.leader is None
    state = pass_turn(state, rng, memory)
    stats = board_stats(state.owners.tolist(), state.armies.tolist(), 3)
    assert memory.leader == stats.leader == 1 and memory.leader_since == 1


def test_a_whole_game_and_hidden_cards_change_nothing():
    """Two memories watch the same game; one sees every state with the
    hidden cards shuffled (other hands and the draw pile). They remember
    exactly the same."""
    rules, seed = RuleSet(), 3
    bots = [default_bot(np.random.default_rng(s)) for s in np.random.SeedSequence(seed).spawn(6)]
    rng, shuffle = np.random.default_rng(seed), np.random.default_rng(99)
    honest, fooled = Memory(6), Memory(6)
    state = new_game(rules, rng)
    moves = 0
    while state.phase != "game_over":
        action = bots[state.current_player].choose_action(state)
        after = step(state, action, rng)
        for bot in bots:
            bot.observe(state, action, after)
        honest.observe(state, action, after)
        seat = state.current_player
        fooled.observe(scramble(state, seat, shuffle), action, scramble(after, seat, shuffle))
        state, moves = after, moves + 1
    assert honest.snapshot() == fooled.snapshot()
    assert honest.moves_seen == moves
    assert honest.snapshot() == bots[0].memory.snapshot()
    assert any(any(row) for row in honest.taken) and any(any(row) for row in honest.quiet)
    assert all(i is not None for i in honest.income)
