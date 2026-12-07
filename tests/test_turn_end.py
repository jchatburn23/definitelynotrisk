"""Tests for fortifying, ending a turn, rounds, draws and whole games (M2 step 5).

Covers CLAUDE.md sections 4.2 (fortify, draw a card) and 4.4 (round limit
and finishing order), plus RandomBot and play_game.
"""

from collections import Counter

import numpy as np
import pytest

from bots.random_bot import RandomBot
from engine import map_classic as m
from engine.actions import (
    Attack,
    EndAttack,
    Fortify,
    IllegalActionError,
    Place,
    SkipFortify,
    TradeCards,
    legal_actions,
)
from engine.game import finishing_order, is_draw, is_terminal, new_game, play_game, step, winner
from engine.rules import RuleSet
from engine.state import GameState
from scripts.random_games import check_finished_game

RNG = np.random.default_rng(0)
ALASKA = m.TERRITORY_INDEX["alaska"]
NORTHWEST = m.TERRITORY_INDEX["northwest_territory"]
GREENLAND = m.TERRITORY_INDEX["greenland"]
KAMCHATKA = m.TERRITORY_INDEX["kamchatka"]


def checked_step(state, action, rng=RNG):
    """step(), checking that the old state is left exactly as it was."""
    before = state.to_json()
    new = step(state, action, rng)
    assert state.to_json() == before
    assert new.owners is not state.owners and new.armies is not state.armies
    return new


def bots(seed, n=6):
    return [RandomBot(np.random.default_rng(s)) for s in np.random.SeedSequence(seed).spawn(n)]


def fortify_scene(mine=("alaska", "northwest_territory", "greenland"), mode="connected", **rules):
    """Player 0's fortify phase. Player 0 owns exactly ``mine``, Alaska with 10
    armies and the rest with 1; players 1-5 share everything else."""
    state = new_game(RuleSet(fortify_mode=mode, **rules), np.random.default_rng(0)).copy()
    state.turn_order = tuple(range(6))
    state.current_player = 0
    state.phase = "fortify"
    state.armies_to_place = 0
    state.owners[:] = np.arange(42) % 5 + 1
    state.armies[:] = 3
    for name in mine:
        state.owners[m.TERRITORY_INDEX[name]] = 0
        state.armies[m.TERRITORY_INDEX[name]] = 1
    state.armies[ALASKA] = 10
    return state


def pass_turn(state):
    """Play the current player's turn without attacking: trade if forced,
    place everything on their first territory, skip fortifying."""
    while state.phase == "trade":
        state = checked_step(state, legal_actions(state)[0])
    t = int(np.flatnonzero(state.owners == state.current_player)[0])
    state = checked_step(state, Place(t, state.armies_to_place))
    state = checked_step(state, EndAttack())
    return checked_step(state, SkipFortify())


# --- Fortifying -----------------------------------------------------------------


def test_connected_fortify_works_through_a_chain_of_own_territories():
    state = fortify_scene()
    assert not m.is_border("alaska", "greenland")  # joined only through Northwest Territory
    new = checked_step(state, Fortify(ALASKA, GREENLAND, 5))
    assert new.armies[ALASKA] == 5 and new.armies[GREENLAND] == 6
    assert new.armies.sum() == state.armies.sum()


def test_connected_fortify_is_refused_through_an_enemy_territory():
    state = fortify_scene(mine=("alaska", "greenland"))
    with pytest.raises(IllegalActionError, match="aren't joined by a chain"):
        step(state, Fortify(ALASKA, GREENLAND, 5), RNG)
    assert Fortify(ALASKA, GREENLAND, 9) not in legal_actions(state)


def test_adjacent_fortify_needs_a_shared_border():
    state = fortify_scene(mode="adjacent")
    with pytest.raises(IllegalActionError, match="don't share a border"):
        step(state, Fortify(ALASKA, GREENLAND, 5), RNG)
    new = checked_step(state, Fortify(ALASKA, NORTHWEST, 5))
    assert new.armies[NORTHWEST] == 6


@pytest.mark.parametrize("armies", [10, 11, 0, -1])
def test_at_least_one_army_stays_behind(armies):
    with pytest.raises(IllegalActionError, match="can move 1 to 9 armies"):
        step(fortify_scene(), Fortify(ALASKA, NORTHWEST, armies), RNG)


def test_any_amount_that_leaves_one_behind_is_accepted():
    state = fortify_scene()
    for armies in range(1, 10):
        new = checked_step(state, Fortify(ALASKA, GREENLAND, armies))
        assert new.armies[ALASKA] == 10 - armies


@pytest.mark.parametrize(
    "action, message",
    [
        (Fortify(ALASKA, ALASKA, 3), "two different territories"),
        (Fortify(KAMCHATKA, ALASKA, 1), "Kamchatka: it belongs to player"),
        (Fortify(ALASKA, KAMCHATKA, 1), "Kamchatka: it belongs to player"),
        (Fortify(ALASKA, 42, 1), "no territory 42"),
        (Fortify(ALASKA, NORTHWEST, "all"), "whole number"),
        (Attack(ALASKA, KAMCHATKA), "isn't allowed in the fortify phase"),
    ],
)
def test_bad_fortifies_are_refused(action, message):
    with pytest.raises(IllegalActionError, match=message):
        step(fortify_scene(), action, RNG)


def test_fortifying_is_refused_outside_the_fortify_phase():
    state = fortify_scene()
    state.phase = "attack"
    for action in (Fortify(ALASKA, NORTHWEST, 1), SkipFortify()):
        with pytest.raises(IllegalActionError, match="isn't allowed in the attack phase"):
            step(state, action, RNG)


def test_only_one_fortify_a_turn():
    state = checked_step(fortify_scene(), Fortify(ALASKA, NORTHWEST, 4))
    # The fortify ended the turn: it's someone else's go now.
    assert state.current_player == 1 and state.phase in ("trade", "reinforce")
    with pytest.raises(IllegalActionError):
        step(state, Fortify(ALASKA, NORTHWEST, 1), RNG)


@pytest.mark.parametrize("mode, targets", [("connected", [NORTHWEST, GREENLAND]), ("adjacent", [NORTHWEST])])
def test_legal_fortifies_move_all_but_one_to_each_reachable_territory(mode, targets):
    actions = legal_actions(fortify_scene(mode=mode))
    assert sorted(actions[:-1]) == sorted(Fortify(ALASKA, t, 9) for t in targets)
    assert actions[-1] == SkipFortify()


def fortify_pairs_step_accepts(state):
    pairs = set()
    for source in range(42):
        for target in range(42):
            try:
                step(state, Fortify(source, target, 1), RNG)
            except IllegalActionError:
                continue
            pairs.add((source, target))
    return pairs


# --- The end of a turn ------------------------------------------------------------


def test_a_card_is_drawn_after_a_capture():
    state = fortify_scene()
    state.captured_this_turn = True
    top = state.draw_pile[0]
    new = checked_step(state, SkipFortify())
    assert new.hands[0] == (top,)
    assert new.draw_pile == state.draw_pile[1:]


def test_no_card_without_a_capture():
    state = fortify_scene()
    new = checked_step(state, SkipFortify())
    assert new.hands == state.hands and new.draw_pile == state.draw_pile


def test_no_card_from_an_empty_pile():
    state = fortify_scene(card_mode="none")
    state.captured_this_turn = True
    new = checked_step(state, SkipFortify())
    assert new.hands[0] == () and new.draw_pile == ()


def test_a_fortify_also_draws_the_card():
    state = fortify_scene()
    state.captured_this_turn = True
    new = checked_step(state, Fortify(ALASKA, NORTHWEST, 3))
    assert new.hands[0] == state.draw_pile[:1]


def test_knocked_out_players_are_skipped():
    state = fortify_scene()
    state.owners[state.owners == 1] = 2
    state.eliminated = (1,)
    new = checked_step(state, SkipFortify())
    assert new.current_player == 2
    assert new.turn == state.turn + 1 and new.round == state.round


def test_the_next_turn_starts_properly():
    state = fortify_scene()
    state.captured_this_turn = True
    new = checked_step(state, SkipFortify())
    assert new.current_player == 1
    assert not new.captured_this_turn
    assert new.phase == "reinforce"
    assert new.armies_to_place == max(3, int((new.owners == 1).sum()) // 3)  # no whole continents here


def test_turns_and_rounds_are_counted():
    state = new_game(RuleSet(), np.random.default_rng(3))
    for k in range(20):
        assert state.turn == k + 1
        assert state.round == k // 6 + 1
        assert state.current_player == state.turn_order[k % 6]
        state = pass_turn(state)


def test_a_round_is_one_turn_for_each_player_still_in():
    state = new_game(RuleSet(), np.random.default_rng(3)).copy()
    gone = state.turn_order[0]  # even the first player in turn order
    state.owners[state.owners == gone] = state.turn_order[1]
    state.eliminated = (gone,)
    state.current_player = state.turn_order[1]
    state.phase, state.armies_to_place = "reinforce", 3
    seen = []
    for _ in range(11):
        seen.append((state.round, state.current_player))
        state = pass_turn(state)
    assert [r for r, _ in seen] == [1] * 5 + [2] * 5 + [3]
    assert gone not in [p for _, p in seen]


# --- The round limit and draws ----------------------------------------------------


def test_the_game_is_a_draw_after_max_rounds():
    state = new_game(RuleSet(max_rounds=2), np.random.default_rng(3))
    for _ in range(11):
        state = pass_turn(state)
        assert not is_terminal(state)
    state = pass_turn(state)  # the 12th turn ends round 2
    assert is_terminal(state) and is_draw(state)
    assert winner(state) is None
    assert state.round == 2 and state.turn == 12
    assert legal_actions(state) == []
    with pytest.raises(IllegalActionError, match="the game is over"):
        step(state, SkipFortify(), RNG)
    assert GameState.from_json(state.to_json()) == state


def test_finishing_order_after_a_draw():
    state = new_game(RuleSet(max_rounds=7), np.random.default_rng(0)).copy()
    state.turn_order = (0, 1, 2, 3, 4, 5)
    state.eliminated = (3, 1)
    owners = [0] * 10 + [2] * 12 + [4] * 10 + [5] * 10  # 42 territories
    state.owners[:] = owners
    state.armies[:] = 1
    state.armies[0] += 20  # player 0: 10 territories, 30 armies
    state.armies[22] += 20  # player 4: 10 territories, 30 armies
    state.armies[32] += 15  # player 5: 10 territories, 25 armies
    state.hands = ((),) * 6
    state.round, state.current_player, state.phase = 7, 5, "fortify"
    state = checked_step(state, SkipFortify())
    assert is_draw(state)
    # Most territories first (2), then most armies (0 and 4 tie on 30, so the
    # lower seat, 0, goes first), then 5; then the knocked out, last out first.
    assert finishing_order(state) == [2, 0, 4, 5, 1, 3]


def test_finishing_order_is_only_for_finished_games():
    with pytest.raises(ValueError):
        finishing_order(new_game(RuleSet(), np.random.default_rng(0)))


# --- Whole games ----------------------------------------------------------------


def test_the_same_seed_plays_out_the_identical_game():
    first, moves = play_game(RuleSet(), bots(7), np.random.default_rng(7))
    again, moves_again = play_game(RuleSet(), bots(7), np.random.default_rng(7))
    assert first.to_json() == again.to_json() and moves == moves_again
    other, _ = play_game(RuleSet(), bots(8), np.random.default_rng(8))
    assert other.to_json() != first.to_json()


@pytest.mark.parametrize(
    "rules",
    [
        RuleSet(),
        RuleSet(num_players=2),
        RuleSet(num_players=3, card_mode="progressive", fortify_mode="adjacent"),
        RuleSet(num_players=4, dice_mode="true_random", territory_card_bonus=False),
        RuleSet(num_players=5, card_mode="none", wild_cards=0),
    ],
)
def test_full_random_games_end_in_game_over(rules):
    for seed in range(3):
        state, moves = play_game(rules, bots(seed, rules.num_players), np.random.default_rng(seed))
        assert is_terminal(state) and moves > 0
        check_finished_game(state)


def test_a_short_round_limit_ends_in_a_draw():
    state, _ = play_game(RuleSet(max_rounds=3), bots(1), np.random.default_rng(1))
    assert is_draw(state) and state.round == 3
    check_finished_game(state)


def test_play_game_needs_one_player_per_seat():
    with pytest.raises(ValueError, match="need 6 players"):
        play_game(RuleSet(), bots(0, 5), np.random.default_rng(0))


@pytest.mark.parametrize("seed", range(6))
def test_everything_legal_actions_returns_is_accepted_in_random_games(seed):
    rules = RuleSet(fortify_mode=("connected", "adjacent")[seed % 2], max_rounds=60)
    players = bots(seed)
    rng = np.random.default_rng(seed)
    trial_rng = np.random.default_rng(1000 + seed)
    state = new_game(rules, rng)
    seen = Counter()
    moves = 0
    while not is_terminal(state):
        actions = legal_actions(state)
        assert actions
        if moves % 5 == 0 or state.phase == "fortify":
            for action in actions:
                step(state, action, trial_rng)
        if state.phase == "fortify" and seen["fortify"] % 10 == 0:
            offered = {(a.source, a.target) for a in actions if isinstance(a, Fortify)}
            assert offered == fortify_pairs_step_accepts(state)
        seen[state.phase] += 1
        action = players[state.current_player].choose_action(state)
        assert action in actions
        new = checked_step(state, action, rng)
        if isinstance(action, (Fortify, SkipFortify)) and not is_terminal(new):
            assert new.current_player != state.current_player or len(state.eliminated) == 5
        assert GameState.from_json(new.to_json()) == new
        state, moves = new, moves + 1
    check_finished_game(state)
    assert seen["fortify"] > 0 and seen["attack"] > 0


# --- RandomBot ------------------------------------------------------------------


def test_random_bot_picks_uniformly_from_the_legal_actions():
    state = fortify_scene()
    state.armies[[NORTHWEST, GREENLAND]] = 4  # more fortify options
    actions = legal_actions(state)
    bot = RandomBot(np.random.default_rng(0))
    picks = Counter(bot.choose_action(state) for _ in range(7_000))
    assert set(picks) == set(actions)
    expected = 7_000 / len(actions)
    for action in actions:
        assert abs(picks[action] - expected) < 5 * np.sqrt(expected), action


def test_random_bot_uses_only_its_own_rng():
    state = new_game(RuleSet(), np.random.default_rng(0))
    a = [RandomBot(np.random.default_rng(4)).choose_action(state) for _ in range(3)]
    np.random.seed(123)  # numpy's global random state must make no difference
    b = [RandomBot(np.random.default_rng(4)).choose_action(state) for _ in range(3)]
    assert a == b
