"""Tests for attacking, moving in, knocking players out and winning (M2 step 4).

Covers CLAUDE.md sections 4.2 (attack and capture), 4.3 (taking a knocked-out
player's cards) and 4.4 (winning). Most tests build a small scene: player 0
attacks from Alaska into Kamchatka, which player 1 holds.
"""

from collections import Counter

import numpy as np
import pytest

from engine import battle
from engine import map_classic as m
from engine.actions import (
    Attack,
    EndAttack,
    IllegalActionError,
    MoveIn,
    Place,
    SkipFortify,
    SkipTrade,
    TradeCards,
    legal_actions,
    move_in_choices,
)
from engine.battle import DICE_MODES
from engine.cards import MUST_TRADE_AT, has_set, set_value, valid_sets
from engine.game import finishing_order, is_knockout_trade, is_terminal, new_game, step, step_with_battle, winner
from engine.rules import RuleSet
from engine.state import GameState

ALASKA = m.TERRITORY_INDEX["alaska"]
KAMCHATKA = m.TERRITORY_INDEX["kamchatka"]
NORTHWEST = m.TERRITORY_INDEX["northwest_territory"]
BRAZIL = m.TERRITORY_INDEX["brazil"]


class FixedDice:
    """Stands in for the rng in a single roll and hands out chosen dice.

    It checks that the engine asks for exactly as many dice as given, so it
    also tests how many dice each side rolls. It has no ``random()``, so a
    blitz (which needs one) would fail with it.
    """

    def __init__(self, attacker, defender):
        self.values = np.array(attacker + defender)

    def integers(self, low, high, size):
        assert (low, high) == (1, 7)
        assert size == len(self.values), f"asked for {size} dice, expected {len(self.values)}"
        return self.values


def attack_state(n=6, seed=0, **rules):
    """Player 0's attack phase in a random n-player game. Turn order is 0, 1, 2, ..."""
    state = new_game(RuleSet(num_players=n, **rules), np.random.default_rng(seed)).copy()
    state.turn_order = tuple(range(n))
    state.current_player = 0
    state.phase = "attack"
    state.armies_to_place = 0
    return state


def scene(attackers, defenders, n=6, seed=0, **rules):
    """Player 0 holds Alaska with ``attackers`` armies, player 1 Kamchatka with ``defenders``."""
    state = attack_state(n, seed, **rules)
    state.owners[ALASKA], state.armies[ALASKA] = 0, attackers
    state.owners[KAMCHATKA], state.armies[KAMCHATKA] = 1, defenders
    return state


def checked_step(state, action, rng):
    """step(), checking that the old state is left exactly as it was."""
    before = state.to_json()
    owners, armies = state.owners.copy(), state.armies.copy()
    new = step(state, action, rng)
    assert state.to_json() == before
    assert np.array_equal(state.owners, owners) and np.array_equal(state.armies, armies)
    assert new.owners is not state.owners and new.armies is not state.armies
    return new


def capture(state, dice=3):
    """Take Kamchatka (1 army) from Alaska with a single roll that can't fail."""
    return checked_step(state, Attack(ALASKA, KAMCHATKA, blitz=False, dice=dice), FixedDice([6] * dice, [1]))


# --- Illegal attacks ----------------------------------------------------------


@pytest.mark.parametrize(
    "alaska, action, message",
    [
        (10, Attack(KAMCHATKA, ALASKA), "can't attack from Kamchatka: it belongs to player 1"),
        (10, Attack(ALASKA, BRAZIL), "don't share a border"),
        (10, Attack(ALASKA, NORTHWEST), "owns it already"),
        (1, Attack(ALASKA, KAMCHATKA), "only 1 army"),
        (3, Attack(ALASKA, KAMCHATKA, blitz=False, dice=3), "can roll 1 to 2 dice"),
        (10, Attack(ALASKA, KAMCHATKA, blitz=False, dice=4), "can roll 1 to 3 dice"),
        (10, Attack(ALASKA, KAMCHATKA, blitz=False, dice=0), "can roll 1 to 3 dice"),
        (5, Attack(ALASKA, KAMCHATKA, commit=5), "can commit 1 to 4 troops"),
        (5, Attack(ALASKA, KAMCHATKA, commit=0), "can commit 1 to 4 troops"),
        (5, Attack(ALASKA, KAMCHATKA, blitz=True, dice=2), "dice is only for single rolls"),
        (5, Attack(ALASKA, KAMCHATKA, blitz=False, commit=2), "commit is only for a blitz"),
        (5, Attack(ALASKA, KAMCHATKA, blitz="yes"), "True or False"),
        (5, Attack(ALASKA, 42), "no territory 42"),
        (5, Attack("alaska", KAMCHATKA), "whole number"),
        (5, Attack(ALASKA, KAMCHATKA, commit=2.5), "whole number"),
        (5, MoveIn(1), "MoveIn isn't allowed in the attack phase"),
        (5, Place(ALASKA, 1), "Place isn't allowed in the attack phase"),
    ],
)
def test_illegal_attacks_are_refused_and_never_offered(alaska, action, message):
    state = scene(alaska, 3)
    state.owners[NORTHWEST] = 0
    state.owners[BRAZIL] = 1
    with pytest.raises(IllegalActionError, match=message):
        step(state, action, np.random.default_rng(0))
    assert action not in legal_actions(state)


def test_attacks_are_refused_in_other_phases():
    state = capture(scene(10, 1))
    assert state.phase == "move_in"
    with pytest.raises(IllegalActionError, match="isn't allowed in the move_in phase"):
        step(state, Attack(ALASKA, NORTHWEST), np.random.default_rng(0))


def test_defenders_choosing_dice_is_not_built_yet():
    state = scene(10, 3, defender_always_max=False)
    with pytest.raises(NotImplementedError):
        step(state, Attack(ALASKA, KAMCHATKA, blitz=False), FixedDice([6, 6, 6], [1, 1]))


# --- Single rolls -------------------------------------------------------------


@pytest.mark.parametrize("defenders, defender_dice", [(1, 1), (2, 2), (5, 2)])
def test_the_defender_rolls_as_many_dice_as_allowed(defenders, defender_dice):
    state = scene(10, defenders)
    # FixedDice fails unless the engine asks for exactly 3 + defender_dice dice.
    step(state, Attack(ALASKA, KAMCHATKA, blitz=False, dice=3), FixedDice([1, 1, 1], [6] * defender_dice))


@pytest.mark.parametrize(
    "alaska, dice, attacker, defender, losses",
    [
        (10, 3, [6, 5, 1], [5, 5], (1, 1)),  # 6 beats 5; 5 v 5 is a tie, so the defender wins it
        (10, 3, [6, 6, 6], [5, 5], (0, 2)),
        (10, 3, [1, 1, 1], [1, 1], (2, 0)),
        (10, 3, [2, 6, 3], [5, 1], (0, 2)),  # sorted: 6 v 5 and 3 v 1
        (10, 1, [6], [6, 5], (1, 0)),  # one die against the higher defender die: a tie
        (10, 2, [4, 3], [4, 2], (1, 1)),
        (3, 2, [6, 6], [6, 6], (2, 0)),
        (2, 1, [5], [4, 4], (0, 1)),
    ],
)
def test_single_rolls_change_armies_exactly_as_the_dice_say(alaska, dice, attacker, defender, losses):
    state = scene(alaska, 5)
    new = checked_step(state, Attack(ALASKA, KAMCHATKA, blitz=False, dice=dice), FixedDice(attacker, defender))
    assert new.armies[ALASKA] == alaska - losses[0]
    assert new.armies[KAMCHATKA] == 5 - losses[1]
    changed = np.flatnonzero(new.armies != state.armies)
    assert set(changed.tolist()) <= {ALASKA, KAMCHATKA}
    assert np.array_equal(new.owners, state.owners)
    assert new.phase == "attack" and not new.captured_this_turn


def test_a_single_roll_with_no_dice_given_uses_the_most():
    state = scene(3, 5)
    # 3 armies: at most 2 dice. FixedDice fails if 3 are asked for.
    step(state, Attack(ALASKA, KAMCHATKA, blitz=False), FixedDice([6, 6], [1, 1]))


# --- Blitz --------------------------------------------------------------------


@pytest.mark.parametrize("mode", DICE_MODES)
def test_a_blitz_is_battle_blitz_with_the_games_dice_mode(mode):
    for seed in range(300):
        attackers, defenders = 2 + seed % 15, 1 + seed % 11
        commit = None if seed % 3 else 1 + seed % (attackers - 1)
        committed = attackers - 1 if commit is None else commit
        state = scene(attackers, defenders, dice_mode=mode)
        new = checked_step(state, Attack(ALASKA, KAMCHATKA, commit=commit), np.random.default_rng(seed))
        lost, killed = battle.blitz(committed, defenders, np.random.default_rng(seed), mode)
        assert new.armies[ALASKA] + (new.armies[KAMCHATKA] if new.phase == "move_in" else 0) == attackers - lost
        captured = new.owners[KAMCHATKA] == 0
        assert captured == (killed == defenders)
        # Exactly one side runs out of committed troops.
        assert (killed == defenders and lost < committed) != (lost == committed and killed < defenders)
        if not captured:
            assert new.armies[ALASKA] == attackers - lost
            assert new.armies[KAMCHATKA] == defenders - killed


def test_a_blitz_uses_exactly_one_random_draw():
    rng, reference = np.random.default_rng(5), np.random.default_rng(5)
    step(scene(20, 15), Attack(ALASKA, KAMCHATKA), rng)
    reference.random()
    assert rng.random() == reference.random()


def test_the_same_seed_gives_the_same_blitz():
    results = {
        seed: [step(scene(12, 9), Attack(ALASKA, KAMCHATKA), np.random.default_rng(seed)) for _ in range(2)]
        for seed in range(20)
    }
    for first, second in results.values():
        assert first == second
    assert len({r[0].to_json() for r in results.values()}) > 1  # and different seeds differ


def test_true_random_and_balanced_use_different_tables():
    # 3 attackers against 1: true random fails 8.4% of the time, balanced never.
    outcomes = {mode: Counter() for mode in DICE_MODES}
    for mode in DICE_MODES:
        for seed in range(400):
            new = step(scene(4, 1, dice_mode=mode), Attack(ALASKA, KAMCHATKA), np.random.default_rng(seed))
            outcomes[mode][new.phase] += 1
    assert outcomes["balanced"]["attack"] == 0
    assert outcomes["true_random"]["attack"] > 0


def test_a_blitz_with_a_commit_keeps_the_rest_at_home():
    for seed in range(100):
        new = step(scene(10, 9), Attack(ALASKA, KAMCHATKA, commit=4), np.random.default_rng(seed))
        if new.phase == "attack":  # the 4 committed troops all fell
            assert new.armies[ALASKA] == 6
        else:
            assert new.armies[ALASKA] > 6


# --- Capturing and moving in --------------------------------------------------


def test_a_capture_changes_the_owner_and_waits_for_the_move_in():
    state = scene(10, 1)
    new = capture(state, dice=2)
    assert new.owners[KAMCHATKA] == 0
    assert new.armies[KAMCHATKA] == 0
    assert new.armies[ALASKA] == 10  # the capturing roll cost nothing
    assert new.phase == "move_in"
    assert new.pending_move_in == (ALASKA, KAMCHATKA, 2)
    assert new.captured_this_turn


def test_move_in_minimum_and_maximum_after_a_single_roll():
    state = capture(scene(10, 1), dice=2)
    for bad in (1, 10, 0):
        with pytest.raises(IllegalActionError, match="must move 2 to 9 armies"):
            step(state, MoveIn(bad), np.random.default_rng(0))
    for good in (2, 5, 9):
        new = checked_step(state, MoveIn(good), np.random.default_rng(0))
        assert new.armies[KAMCHATKA] == good and new.armies[ALASKA] == 10 - good
        assert new.phase == "attack" and new.pending_move_in is None


def test_move_in_minimum_after_a_blitz_is_min_3_attackers_left():
    seen = set()
    for seed in range(300):
        attackers = 2 + seed % 6
        state = scene(attackers, 1 + seed % 3, dice_mode="true_random")
        new = checked_step(state, Attack(ALASKA, KAMCHATKA), np.random.default_rng(seed))
        if new.phase == "move_in":
            left = (attackers - 1) - (attackers - new.armies[ALASKA])
            assert new.pending_move_in == (ALASKA, KAMCHATKA, min(3, left))
            seen.add(min(3, left))
            with pytest.raises(IllegalActionError):
                step(new, MoveIn(min(3, left) - 1), np.random.default_rng(0))
    assert seen == {1, 2, 3}


@pytest.mark.parametrize(
    "alaska, dice, choices",
    [(10, 3, [3, 5, 9]), (4, 3, [3]), (7, 2, [2, 3, 6]), (3, 2, [2]), (5, 1, [1, 2, 4]), (2, 1, [1])],
)
def test_move_in_choices_are_fewest_half_and_all_but_one(alaska, dice, choices):
    state = capture(scene(alaska, 1), dice=dice)
    assert move_in_choices(state) == choices
    assert legal_actions(state) == [MoveIn(k) for k in choices]
    for action in legal_actions(state):
        checked_step(state, action, np.random.default_rng(0))


def test_captured_this_turn():
    state = scene(10, 5)
    assert not state.captured_this_turn
    state = checked_step(state, Attack(ALASKA, KAMCHATKA, blitz=False, dice=1), FixedDice([1], [6, 6]))
    assert not state.captured_this_turn  # a lost roll isn't a capture
    state.armies[KAMCHATKA] = 1
    state = capture(state)
    assert state.captured_this_turn
    state = checked_step(state, MoveIn(3), np.random.default_rng(0))
    state.owners[NORTHWEST], state.armies[NORTHWEST] = 1, 9
    state = checked_step(state, Attack(ALASKA, NORTHWEST, blitz=False, dice=1), FixedDice([1], [6, 6]))
    assert state.captured_this_turn  # stays True for the rest of the turn


def test_end_attack_moves_to_fortify():
    state = scene(10, 5)
    new = checked_step(state, EndAttack(), np.random.default_rng(0))
    assert new.phase == "fortify"
    assert np.array_equal(new.armies, state.armies)


# --- Knocking a player out ----------------------------------------------------


def knockout_scene(attacker_cards, loser_cards, **rules):
    """Player 1's only territory is Kamchatka (1 army). Both players hold cards."""
    state = scene(20, 1, **rules)
    others = (state.owners == 1) & (np.arange(42) != KAMCHATKA)
    state.owners[others] = 2
    hands = [()] * state.num_players
    hands[0], hands[1] = tuple(attacker_cards), tuple(loser_cards)
    state.hands = tuple(hands)
    state.draw_pile = tuple(c for c in state.draw_pile if c not in attacker_cards + loser_cards)
    return state


def test_a_knocked_out_player_hands_over_their_cards():
    state = knockout_scene((0, 1), (2, 5))
    new = capture(state)
    assert new.eliminated == (1,)
    assert new.hands[1] == ()
    assert new.hands[0] == (0, 1, 2, 5)
    assert new.phase == "move_in"
    after = checked_step(new, MoveIn(3), np.random.default_rng(0))
    assert after.phase == "attack"  # 4 cards: no forced trade


# Card i shows symbol i % 3 (0 infantry, 1 cavalry, 2 artillery), so cards
# 0-8 go I, C, A, I, C, A, I, C, A. Every hand here holds a set, and so does
# what's left after the forced trades unless that's only 2 cards: so the only
# reason not to trade is the rule.
KNOCKOUT_HANDS = {
    4: ((0, 1), (2, 3), 0),  # (attacker's cards, loser's cards, forced trades)
    5: ((0, 1), (2, 3, 4), 1),
    6: ((0, 1, 2), (3, 4, 5), 1),
    9: ((0, 1, 2, 3), (4, 5, 6, 7, 8), 2),
}


@pytest.mark.parametrize("held", KNOCKOUT_HANDS)
def test_after_a_knockout_trading_is_forced_at_5_or_more_cards_and_only_then(held):
    """Section 4.3: with 5 or more cards after a knockout you must trade, and
    keep trading until you hold fewer than 5; then you place those armies and
    carry on attacking. With fewer than 5 there's no trade, not even an
    optional one, although the hand holds a set."""
    attacker_cards, loser_cards, trades = KNOCKOUT_HANDS[held]
    rng = np.random.default_rng(0)
    state = checked_step(capture(knockout_scene(attacker_cards, loser_cards)), MoveIn(3), rng)
    assert len(state.hands[0]) == held
    gained = 0
    for _ in range(trades):
        hand = state.hands[0]
        assert state.phase == "trade" and len(hand) >= 5
        actions = legal_actions(state)
        assert actions and all(isinstance(a, TradeCards) for a in actions)  # no SkipTrade
        with pytest.raises(IllegalActionError, match="must trade"):
            step(state, SkipTrade(), rng)
        gained += set_value(actions[0].cards, state.rules, state.sets_traded)
        state = checked_step(state, actions[0], rng)

    hand = state.hands[0]
    assert len(hand) < 5 and len(hand) == held - 3 * trades
    assert has_set(hand) == (len(hand) >= 3)  # a set is left, but it can't be traded until next turn
    if trades == 0:
        assert state.phase == "attack" and state.armies_to_place == 0
    else:
        assert state.phase == "reinforce" and state.armies_to_place == gained > 0
        assert all(isinstance(a, Place) for a in legal_actions(state))
        while state.phase == "reinforce":
            state = checked_step(state, legal_actions(state)[-1], rng)
    assert state.phase == "attack"
    assert any(isinstance(a, Attack) for a in legal_actions(state))
    for action in [TradeCards(cards) for cards in valid_sets(hand)] + [SkipTrade()]:
        with pytest.raises(IllegalActionError, match="isn't allowed in the attack phase"):
            step(state, action, rng)


def test_start_of_turn_trading_is_unchanged_after_a_knockout_turn():
    """The turn after a knockout trade starts as usual: a set may be traded or
    kept with fewer than 5 cards."""
    rng = np.random.default_rng(0)
    state = capture(knockout_scene((0, 1, 2), (3, 4, 5), n=3))  # 6 cards
    state = checked_step(state, MoveIn(3), rng)
    state = checked_step(state, legal_actions(state)[0], rng)  # forced: 3 left, still a set
    assert state.phase == "reinforce"
    # Play to the start of player 0's next turn, never trading.
    while state.phase != "trade" or state.current_player != 0:
        if state.phase == "reinforce":
            action = legal_actions(state)[-1]  # place them all
        else:
            action = {"trade": SkipTrade(), "attack": EndAttack(), "fortify": SkipFortify()}[state.phase]
        state = checked_step(state, action, rng)
    assert state.turn == 3 and not state.captured_this_turn
    assert len(state.hands[0]) == 4  # the 3 kept and the card drawn for the capture
    actions = legal_actions(state)
    assert SkipTrade() in actions and any(isinstance(a, TradeCards) for a in actions)
    assert checked_step(state, SkipTrade(), rng).phase == "reinforce"


def test_without_cards_a_knockout_just_carries_on():
    state = capture(knockout_scene((), (), card_mode="none"))
    assert state.eliminated == (1,)
    assert checked_step(state, MoveIn(3), np.random.default_rng(0)).phase == "attack"


# --- Winning ------------------------------------------------------------------


def last_territory_scene(n, eliminated=()):
    """Player 0 owns everything but Kamchatka, which the last opponent holds with 1 army."""
    state = attack_state(n)
    survivor = next(p for p in range(1, n) if p not in eliminated)
    state.owners[:] = 0
    state.owners[KAMCHATKA], state.armies[KAMCHATKA] = survivor, 1
    state.armies[ALASKA] = 10
    state.eliminated = tuple(eliminated)
    hands = [()] * n
    hands[survivor] = (0, 3)
    state.hands = tuple(hands)
    state.draw_pile = tuple(c for c in state.draw_pile if c not in (0, 3))
    return state, survivor


def test_taking_the_last_territory_wins_1v1():
    state, survivor = last_territory_scene(2)
    assert winner(state) is None and not is_terminal(state)
    new = capture(state)
    assert new.phase == "game_over" and is_terminal(new)
    assert winner(new) == 0
    assert new.eliminated == (survivor,)
    assert finishing_order(new) == [0, survivor]
    assert new.hands[0] == (0, 3)
    # The fewest armies move in automatically, so every territory keeps an army.
    assert new.armies[KAMCHATKA] == 3 and new.armies[ALASKA] == 7
    assert (new.armies >= 1).all()
    assert legal_actions(new) == []
    with pytest.raises(IllegalActionError, match="the game is over"):
        step(new, EndAttack(), np.random.default_rng(0))


def test_finishing_order_with_6_players():
    state, survivor = last_territory_scene(6, eliminated=(3, 1, 4, 2))
    assert survivor == 5
    new = capture(state)
    assert finishing_order(new) == [0, 5, 2, 4, 1, 3]


def test_finishing_order_needs_a_finished_game():
    with pytest.raises(ValueError):
        finishing_order(scene(10, 3))


# --- legal_actions and JSON ---------------------------------------------------


def attack_pairs_step_accepts(state, rng):
    pairs = set()
    for source in range(42):
        for target in range(42):
            try:
                step(state, Attack(source, target), rng)
            except IllegalActionError:
                continue
            pairs.add((source, target))
    return pairs


def test_legal_attacks_are_a_full_blitz_and_a_full_roll_for_every_pair():
    state = scene(10, 3)
    actions = legal_actions(state)
    assert actions[-1] == EndAttack()
    pairs = attack_pairs_step_accepts(state, np.random.default_rng(0))
    expected = []
    for source, target in sorted(pairs):
        spare = int(state.armies[source]) - 1
        expected += [Attack(source, target, True, spare, None), Attack(source, target, False, None, min(3, spare))]
    assert sorted(actions[:-1]) == sorted(expected)
    for action in actions:
        checked_step(state, action, np.random.default_rng(1))


def test_step_accepts_any_valid_commit_or_dice():
    state = scene(8, 20)
    for commit in range(1, 8):
        checked_step(state, Attack(ALASKA, KAMCHATKA, commit=commit), np.random.default_rng(commit))
    for dice in (1, 2, 3):
        checked_step(state, Attack(ALASKA, KAMCHATKA, blitz=False, dice=dice), np.random.default_rng(dice))


def test_json_round_trip_in_the_move_in_and_game_over_phases():
    state = capture(knockout_scene((0, 1), (2, 5)))
    again = GameState.from_json(state.to_json())
    assert again == state and again.pending_move_in == (ALASKA, KAMCHATKA, 3)
    state, _ = last_territory_scene(6, eliminated=(3, 1, 4, 2))
    over = capture(state)
    assert GameState.from_json(over.to_json()) == over


# --- Fuzz test: thousands of random moves within one turn ---------------------


def check_move(old, action, new, deck):
    """Everything that must hold after any move during an attack turn."""
    player = old.current_player
    n = old.num_players

    # No card is ever lost or copied.
    assert sorted(sum(new.hands, ()) + new.draw_pile) == deck

    # Every territory keeps an army, except one just captured and waiting.
    empty = new.armies < 1
    if new.phase == "move_in":
        empty[new.pending_move_in[1]] = False
    assert not empty.any()

    # Knocked-out players own nothing, and everyone else owns something.
    counts = new.territory_counts()
    for p in range(n):
        assert (counts[p] == 0) == (p in new.eliminated)

    lost = int(old.armies.sum() - new.armies.sum())
    if isinstance(action, Attack):
        s, t = action.source, action.target
        changed = np.flatnonzero((new.armies != old.armies) | (new.owners != old.owners))
        assert set(changed.tolist()) <= {s, t}
        assert lost >= 1  # every battle costs somebody an army
        if new.owners[t] == player:  # captured: the defender lost everything
            attacker_lost = lost - int(old.armies[t])
            if action.blitz:
                assert 0 <= attacker_lost < action.commit
            else:
                assert attacker_lost == 0  # the capturing roll never costs the attacker
        else:
            assert lost == (old.armies[s] - new.armies[s]) + (old.armies[t] - new.armies[t])
            if action.blitz:
                assert old.armies[s] - new.armies[s] == action.commit  # the attacker ran out
            else:
                assert lost == min(action.dice, min(2, int(old.armies[t])))
    elif isinstance(action, TradeCards):
        assert -lost in (0, 2)  # only the territory bonus reaches the board
        value = set_value(action.cards, old.rules, old.sets_traded)
        assert new.armies_to_place == old.armies_to_place + value
    elif isinstance(action, Place):
        assert -lost == action.armies == old.armies_to_place - new.armies_to_place
    else:  # MoveIn, SkipTrade, EndAttack: armies only move
        assert lost == 0


def test_fuzz_thousands_of_random_moves_within_one_turn():
    stats = Counter()
    trial_rng = np.random.default_rng(999)
    for seed in range(100):
        rng = np.random.default_rng(seed)
        n = 2 + seed % 5
        rules = RuleSet(
            num_players=n,
            card_mode=("fixed", "progressive")[seed % 2],
            dice_mode=DICE_MODES[(seed // 2) % 2],
        )
        state = new_game(rules, rng).copy()
        player = state.current_player
        # Give everyone 0 to 4 cards (a player who is attacking has already
        # traded down to 4 or fewer), so knockouts pass cards on and can
        # force trades.
        pile = list(state.draw_pile)
        hands = []
        for p in range(n):
            k = int(rng.integers(0, 5))
            hands.append(tuple(pile[:k]))
            del pile[:k]
        state.hands, state.draw_pile = tuple(hands), tuple(pile)
        # A huge army, so one turn goes on for hundreds of moves.
        mine = state.owners == player
        state.armies[mine] += rng.integers(10, 60, size=int(mine.sum()))
        deck = sorted(sum(state.hands, ()) + state.draw_pile)

        knockout = False  # did the last attack knock a player out?
        while state.phase not in ("fortify", "game_over"):
            actions = legal_actions(state)
            assert actions
            if stats["moves"] % 7 == 0:  # nothing illegal is ever offered
                for action in actions:
                    step(state, action, trial_rng)
            if stats["moves"] % 60 == 0 and state.phase == "attack":  # and nothing legal is missing
                offered = {(a.source, a.target) for a in actions if isinstance(a, Attack)}
                assert offered == attack_pairs_step_accepts(state, trial_rng)
            if state.phase == "attack" and len(actions) > 1 and rng.random() > 0.005:
                action = actions[rng.integers(len(actions) - 1)]  # rarely stop early
            else:
                action = actions[rng.integers(len(actions))]
            new = checked_step(state, action, rng)
            check_move(state, action, new, deck)
            assert GameState.from_json(new.to_json()) == new

            # Trading mid-turn only after a knockout, only at 5 or more
            # cards, and only until fewer than 5 are left (section 4.3).
            held = len(new.hands[player])
            if isinstance(action, MoveIn | TradeCards) and held >= MUST_TRADE_AT:
                assert new.phase == "trade"
            elif isinstance(action, MoveIn):
                assert new.phase == "attack"
            elif isinstance(action, TradeCards):
                assert new.phase == "reinforce"
            if new.phase == "trade":
                assert is_knockout_trade(new) and held >= MUST_TRADE_AT
                assert SkipTrade() not in legal_actions(new)

            stats["moves"] += 1
            stats["captures"] += new.phase == "move_in" or (new.phase == "game_over")
            stats["knockouts"] += len(new.eliminated) - len(state.eliminated)
            stats["forced trades"] += isinstance(action, MoveIn) and new.phase == "trade"
            if isinstance(action, Attack):
                knockout = len(new.eliminated) > len(state.eliminated)
            elif isinstance(action, MoveIn) and knockout:
                stats["5 cards after a knockout"] += held == MUST_TRADE_AT
                stats["a set but no trade after a knockout"] += held < MUST_TRADE_AT and has_set(new.hands[player])
            state = new

        if state.phase == "game_over":
            stats["wins"] += 1
            order = finishing_order(state)
            assert order[0] == winner(state) == player
            assert sorted(order) == list(range(n))

    assert stats["moves"] >= 5_000, stats
    events = ("captures", "knockouts", "forced trades", "5 cards after a knockout", "a set but no trade after a knockout", "wins")
    for event in events:
        assert stats[event] >= 5, stats


# --- step_with_battle: what an attack did, for the web page -------------------


def test_step_with_battle_reports_a_single_rolls_dice_and_losses():
    state = scene(10, 5)
    new, fight = step_with_battle(state, Attack(ALASKA, KAMCHATKA, blitz=False, dice=3), FixedDice([6, 2, 4], [5, 3]))
    assert fight.attacker_dice == (6, 4, 2) and fight.defender_dice == (5, 3)
    assert (fight.attacker_losses, fight.defender_losses, fight.captured) == (0, 2, False)
    assert new.armies[ALASKA] == 10 and new.armies[KAMCHATKA] == 3


def test_step_with_battle_reports_a_capture():
    new, fight = step_with_battle(scene(10, 1), Attack(ALASKA, KAMCHATKA, blitz=False, dice=2), FixedDice([6, 6], [1]))
    assert fight == (0, 1, (6, 6), (1,), True)
    assert new.phase == "move_in"


def test_step_with_battle_reports_a_blitz_without_dice():
    state = scene(30, 4)
    new, fight = step_with_battle(state, Attack(ALASKA, KAMCHATKA), np.random.default_rng(3))
    assert fight.attacker_dice == () and fight.defender_dice == ()
    assert fight.captured == (new.owners[KAMCHATKA] == 0)
    assert state.armies[ALASKA] - new.armies[ALASKA] == fight.attacker_losses
    assert fight.defender_losses == (4 if fight.captured else state.armies[KAMCHATKA] - new.armies[KAMCHATKA])


@pytest.mark.parametrize("seed", range(5))
def test_step_with_battle_is_the_same_game_as_step(seed):
    """Same new states and the same random numbers drawn, for every kind of move."""
    from bots.random_bot import random_bots

    rules = RuleSet()
    rng_a, rng_b = np.random.default_rng(seed), np.random.default_rng(seed)
    state_a, state_b = new_game(rules, rng_a), new_game(rules, rng_b)
    bots = random_bots(seed, 6)
    attacks = 0
    while state_a.phase != "game_over":
        action = bots[state_a.current_player].choose_action(state_a)
        before = state_a
        state_a = step(state_a, action, rng_a)
        state_b, fight = step_with_battle(state_b, action, rng_b)
        assert state_a == state_b
        if isinstance(action, Attack):
            attacks += 1
            defender_left = 0 if fight.captured else int(state_b.armies[action.target])
            assert int(before.armies[action.target]) - fight.defender_losses == defender_left
            if not action.blitz:
                assert len(fight.attacker_dice) == action.dice
                assert len(fight.defender_dice) == min(2, int(before.armies[action.target]))
                assert fight.attacker_losses + fight.defender_losses == min(len(fight.attacker_dice), len(fight.defender_dice))
        else:
            assert fight is None
    assert rng_a.random() == rng_b.random()
    assert attacks > 100


def test_step_with_battle_refuses_what_step_refuses():
    state = scene(1, 5)
    with pytest.raises(IllegalActionError, match="only 1 army"):
        step_with_battle(state, Attack(ALASKA, KAMCHATKA), np.random.default_rng(0))
    with pytest.raises(IllegalActionError, match="isn't allowed in the attack phase"):
        step_with_battle(state, MoveIn(3), np.random.default_rng(0))
