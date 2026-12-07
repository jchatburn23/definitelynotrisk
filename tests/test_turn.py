"""Tests for actions, card trades and placing armies (M2 step 3).

Covers CLAUDE.md sections 4.2 (reinforce) and 4.3 (cards). Card shapes are
written with one letter per card: I infantry, C cavalry, A artillery, W wild.
"""

import itertools

import numpy as np
import pytest

from engine import game
from engine.actions import (
    Attack,
    EndAttack,
    IllegalActionError,
    Place,
    SkipFortify,
    SkipTrade,
    TradeCards,
    legal_actions,
)
from engine.cards import has_set, is_valid_set, is_wild, valid_sets
from engine.game import new_game, reinforcements, step
from engine.rules import RuleSet
from engine.state import GameState

RNG = np.random.default_rng(0)  # step() doesn't draw random numbers in these phases

# Card ids by symbol: territory i shows symbol i % 3, wild cards are 42 and up.
POOL = {
    "I": list(range(0, 42, 3)),
    "C": list(range(1, 42, 3)),
    "A": list(range(2, 42, 3)),
    # Games here have 3 wilds (42-44). The extra ids only appear in hands
    # checked with has_set() and valid_sets(), which treat any id from 42 up as wild.
    "W": [42, 43, 44, 45, 46],
}


def cards_for(shape, skip=""):
    """Distinct card ids for a shape such as "IIW", avoiding the cards of ``skip``."""
    used = {s: skip.count(s) for s in POOL}
    cards = []
    for s in shape:
        cards.append(POOL[s][used[s]])
        used[s] += 1
    return tuple(cards)


def turn_start(hand, owned=frozenset(), sets_traded=0, seed=0, **rules):
    """A 6-player game at the start of the first player's turn, holding ``hand``.

    ``owned`` lists the hand's territory cards that the player owns; the
    others go to another player. ``owned=None`` leaves the territories as
    dealt. Uses 3 wild cards unless told otherwise, so "WWW" is possible.
    """
    rules.setdefault("wild_cards", 3)
    state = new_game(RuleSet(**rules), np.random.default_rng(seed)).copy()
    player, other = state.turn_order[0], state.turn_order[1]
    hand = tuple(hand)
    state.hands = tuple(hand if p == player else () for p in range(state.num_players))
    state.draw_pile = tuple(c for c in state.draw_pile if c not in hand)
    state.sets_traded = sets_traded
    if owned is not None:
        for card in hand:
            if not is_wild(card):
                state.owners[card] = player if card in owned else other
    game._begin_turn(state)
    return state


def checked_step(state, action):
    """step(), checking that the old state is left exactly as it was."""
    before = state.to_json()
    owners, armies = state.owners.copy(), state.armies.copy()
    new = step(state, action, RNG)
    assert state.to_json() == before
    assert np.array_equal(state.owners, owners) and np.array_equal(state.armies, armies)
    assert new.owners is not state.owners and new.armies is not state.armies
    return new


# --- Set shapes and values (section 4.3) ------------------------------------

FIXED_VALUES = {
    "III": 4,
    "CCC": 6,
    "AAA": 8,
    "ICA": 10,
    "IIW": 4,
    "CCW": 6,
    "AAW": 8,
    "ICW": 10,
    "IAW": 10,
    "CAW": 10,
    "IWW": 10,
    "CWW": 10,
    "AWW": 10,  # one of each (10) pays more than three artillery (8)
    "WWW": 10,
}
INVALID_SHAPES = ["IIC", "IIA", "CCI", "CCA", "AAI", "AAC"]


def test_the_shapes_tested_cover_every_combination_of_symbols():
    every = {"".join(sorted(c)) for c in itertools.combinations_with_replacement("ACIW", 3)}
    tested = {"".join(sorted(s)) for s in list(FIXED_VALUES) + INVALID_SHAPES}
    assert tested == every and len(every) == 20


@pytest.mark.parametrize("shape", FIXED_VALUES)
def test_every_valid_shape_is_accepted_with_its_fixed_value(shape):
    hand = cards_for(shape)
    assert is_valid_set(hand)
    state = turn_start(hand)
    assert state.phase == "trade"
    new = checked_step(state, TradeCards(hand))
    assert new.armies_to_place == state.armies_to_place + FIXED_VALUES[shape]
    assert new.sets_traded == state.sets_traded + 1


@pytest.mark.parametrize("shape", INVALID_SHAPES)
def test_every_invalid_shape_is_rejected(shape):
    trio = cards_for(shape)
    assert not is_valid_set(trio)
    assert not has_set(trio)
    # Add the missing symbol so the hand holds a valid set and trading is open.
    missing = ({"I", "C", "A"} - set(shape)).pop()
    state = turn_start(trio + cards_for(missing, skip=shape))
    assert state.phase == "trade"
    with pytest.raises(IllegalActionError, match="isn't a valid set"):
        step(state, TradeCards(trio), RNG)


def test_a_wild_counts_as_the_best_paying_set():
    assert FIXED_VALUES["AWW"] == 10  # not three artillery (8)
    for shape in ("IIW", "AWW", "ICW", "WWW"):
        hand = cards_for(shape)
        new = step(turn_start(hand), TradeCards(hand), RNG)
        assert new.armies_to_place == turn_start(hand).armies_to_place + FIXED_VALUES[shape]


PROGRESSIVE = [(0, 4), (1, 6), (2, 8), (3, 10), (4, 12), (5, 15), (6, 20), (7, 25), (8, 30), (9, 35), (20, 90)]


@pytest.mark.parametrize("sets_traded, value", PROGRESSIVE)
def test_progressive_values(sets_traded, value):
    for shape in ("III", "ICA", "IWW"):  # the shape doesn't matter
        hand = cards_for(shape)
        state = turn_start(hand, sets_traded=sets_traded, card_mode="progressive")
        new = checked_step(state, TradeCards(hand))
        assert new.armies_to_place == state.armies_to_place + value
        assert new.sets_traded == sets_traded + 1


def test_the_trade_counter_is_shared_and_counts_every_set():
    hand = cards_for("IIIIIICCC")  # 9 cards: three sets
    state = turn_start(hand, card_mode="progressive")
    values = []
    while state.phase == "trade":
        before = state.armies_to_place
        state = checked_step(state, legal_actions(state)[0])
        values.append(state.armies_to_place - before)
    assert values == [4, 6, 8]
    assert state.sets_traded == 3


# --- The territory bonus ----------------------------------------------------


def board_total(state):
    return int(state.armies.sum())


def test_the_bonus_goes_on_the_first_owned_card_in_the_order_given():
    a, b, c = cards_for("III")
    state = turn_start((a, b, c), owned={b, c})
    new = checked_step(state, TradeCards((a, b, c)))
    assert new.armies[b] == state.armies[b] + 2
    assert new.armies[c] == state.armies[c] and new.armies[a] == state.armies[a]
    new = checked_step(state, TradeCards((c, a, b)))
    assert new.armies[c] == state.armies[c] + 2
    assert new.armies[b] == state.armies[b]


def test_the_bonus_applies_once_per_trade():
    hand = cards_for("ICA")
    state = turn_start(hand, owned=set(hand))
    new = checked_step(state, TradeCards(hand))
    assert board_total(new) == board_total(state) + 2
    assert new.armies[hand[0]] == state.armies[hand[0]] + 2


def test_no_bonus_without_an_owned_territory():
    hand = cards_for("ICA")
    state = turn_start(hand, owned=set())
    assert board_total(checked_step(state, TradeCards(hand))) == board_total(state)


def test_a_wild_card_never_gives_the_bonus():
    w, a, b = cards_for("WII")
    state = turn_start((w, a, b), owned={b})
    new = checked_step(state, TradeCards((w, a, b)))
    assert new.armies[b] == state.armies[b] + 2
    assert board_total(new) == board_total(state) + 2


def test_no_bonus_when_the_setting_is_off():
    hand = cards_for("ICA")
    state = turn_start(hand, owned=set(hand), territory_card_bonus=False)
    assert board_total(checked_step(state, TradeCards(hand))) == board_total(state)


def test_the_bonus_is_placed_straight_away_not_added_to_the_armies_to_place():
    hand = cards_for("CCC")
    state = turn_start(hand, owned=set(hand))
    new = checked_step(state, TradeCards(hand))
    assert new.armies_to_place == state.armies_to_place + 6


def test_trade_value_names_the_value_and_the_bonus_territory():
    a, b, c = cards_for("III")
    state = turn_start((a, b, c), owned={b, c})
    player = state.current_player
    assert game.trade_value(state, player, (a, b, c)) == (4, b, 2)
    assert game.trade_value(state, player, (c, a, b)) == (4, c, 2)
    other = state.turn_order[1]  # owns a, so a gets the bonus if they trade
    assert game.trade_value(state, other, (a, b, c)) == (4, a, 2)
    assert game.trade_value(turn_start((a, b, c), owned=set()), player, (a, b, c)) == (4, None, 0)


@pytest.mark.parametrize("seed", range(40))
def test_trade_value_says_exactly_what_trading_does(seed):
    """For random hands, rules and boards, trade_value() matches step()."""
    rng = np.random.default_rng(seed)
    # Every hand of 5 or more cards holds a set.
    hand = tuple(int(c) for c in rng.choice(45, size=int(rng.integers(5, 8)), replace=False))
    card_mode = "fixed" if seed % 2 else "progressive"
    state = turn_start(hand, owned=None, seed=seed, card_mode=card_mode, territory_card_bonus=bool(seed % 3),
                       sets_traded=int(rng.integers(0, 8)))  # fmt: skip
    assert state.phase == "trade"
    for cards in valid_sets(hand):
        for order in itertools.permutations(cards):
            gain = game.trade_value(state, state.current_player, order)
            new = checked_step(state, TradeCards(order))
            assert new.armies_to_place - state.armies_to_place == gain.armies
            changed = np.flatnonzero(new.armies != state.armies).tolist()
            if gain.bonus_territory is None:
                assert changed == [] and gain.bonus_armies == 0
            else:
                assert changed == [gain.bonus_territory]
                assert new.armies[gain.bonus_territory] - state.armies[gain.bonus_territory] == gain.bonus_armies == 2


# --- When trading is allowed or forced --------------------------------------


def test_every_5_card_hand_holds_a_set():
    for shape in itertools.combinations_with_replacement("ICAW", 5):
        hand = cards_for(shape)
        assert has_set(hand), shape
        assert valid_sets(hand), shape


def test_has_set_agrees_with_valid_sets():
    rng = np.random.default_rng(1)
    for _ in range(2_000):
        hand = tuple(rng.permutation(45)[: rng.integers(0, 9)].tolist())
        assert has_set(hand) == bool(valid_sets(hand)), hand


def test_holding_5_cards_forces_a_trade():
    hand = cards_for("IICCA")
    state = turn_start(hand)
    assert SkipTrade() not in legal_actions(state)
    with pytest.raises(IllegalActionError, match="must trade"):
        step(state, SkipTrade(), RNG)
    new = checked_step(state, TradeCards(cards_for("ICA")))
    assert len(new.hands[new.current_player]) == 2
    assert new.phase == "reinforce"


def test_keep_trading_until_fewer_than_5_cards():
    state = turn_start(cards_for("IIICCCAA"))  # 8 cards
    state = checked_step(state, TradeCards(cards_for("III")))  # 5 left: still forced
    assert state.phase == "trade"
    with pytest.raises(IllegalActionError, match="must trade"):
        step(state, SkipTrade(), RNG)
    state = checked_step(state, TradeCards(cards_for("CCC")))  # 2 left
    assert state.phase == "reinforce"


def test_after_a_forced_trade_another_set_is_optional():
    state = turn_start(cards_for("IIIICA"))  # 6 cards
    assert SkipTrade() not in legal_actions(state)
    state = checked_step(state, TradeCards(cards_for("III")))  # I, C, A left
    assert state.phase == "trade"
    assert SkipTrade() in legal_actions(state)
    assert checked_step(state, SkipTrade()).phase == "reinforce"


def test_with_fewer_than_5_cards_trading_is_optional():
    state = turn_start(cards_for("ICAI"))
    assert state.phase == "trade"
    assert SkipTrade() in legal_actions(state)
    new = checked_step(state, SkipTrade())
    assert new.phase == "reinforce"
    assert new.armies_to_place == state.armies_to_place
    assert new.hands == state.hands


@pytest.mark.parametrize("shape", ["", "I", "IC", "IIC", "IICC", "AACC"])
def test_without_a_set_the_turn_starts_at_reinforce(shape):
    assert turn_start(cards_for(shape)).phase == "reinforce"


def test_traded_cards_go_to_the_bottom_of_the_draw_pile():
    hand = cards_for("IAICW")
    trade = (hand[3], hand[0], hand[1])  # C, I, A in that order
    state = turn_start(hand)
    new = checked_step(state, TradeCards(trade))
    assert new.draw_pile == state.draw_pile + trade
    assert new.hands[new.current_player] == (hand[2], hand[4])  # kept in the order held


# --- Placing armies (section 4.2) -------------------------------------------


def test_armies_to_place_are_reinforcements_plus_trades():
    hand = cards_for("AAA")
    state = turn_start(hand)
    player = state.current_player
    assert state.armies_to_place == reinforcements(state, player)
    state = checked_step(state, TradeCards(hand))
    assert state.armies_to_place == reinforcements(state, player) + 8
    start_total = state.army_counts()[player]
    t = int(np.flatnonzero(state.owners == player)[0])
    state = checked_step(state, Place(t, state.armies_to_place))
    assert state.army_counts()[player] == start_total + reinforcements(state, player) + 8


def test_placing_everything_moves_to_the_attack_phase():
    state = turn_start(())
    left = state.armies_to_place
    t = int(np.flatnonzero(state.owners == state.current_player)[0])
    for placed in range(1, left + 1):
        state = checked_step(state, Place(t, 1))
        assert state.armies_to_place == left - placed
        assert state.phase == ("attack" if placed == left else "reinforce")


def test_any_amount_from_1_to_what_is_left_can_be_placed():
    state = turn_start(cards_for("WWW"))
    state = checked_step(state, TradeCards(cards_for("WWW")))
    left = state.armies_to_place
    mine = np.flatnonzero(state.owners == state.current_player).tolist()
    for amount in range(1, left + 1):
        new = checked_step(state, Place(mine[amount % len(mine)], amount))
        assert new.armies_to_place == left - amount


def test_placing_on_several_territories():
    state = turn_start(())
    mine = np.flatnonzero(state.owners == state.current_player).tolist()
    expected = state.armies.copy()
    while state.phase == "reinforce":
        t = mine[state.armies_to_place % len(mine)]
        expected[t] += 1
        state = checked_step(state, Place(t, 1))
    assert np.array_equal(state.armies, expected)


@pytest.mark.parametrize(
    "make_action, message",
    [
        (lambda mine, theirs, left: Place(theirs, 1), "belongs to player"),
        (lambda mine, theirs, left: Place(mine, 0), "can place 1 to"),
        (lambda mine, theirs, left: Place(mine, -1), "can place 1 to"),
        (lambda mine, theirs, left: Place(mine, left + 1), "can place 1 to"),
        (lambda mine, theirs, left: Place(42, 1), "no territory 42"),
        (lambda mine, theirs, left: Place(-1, 1), "no territory -1"),
        (lambda mine, theirs, left: Place("alaska", 1), "whole number"),
        (lambda mine, theirs, left: Place(mine, 1.5), "whole number"),
        (lambda mine, theirs, left: Place(mine, True), "whole number"),
    ],
)
def test_bad_placements_are_rejected(make_action, message):
    state = turn_start(())
    mine = int(np.flatnonzero(state.owners == state.current_player)[0])
    theirs = int(np.flatnonzero(state.owners != state.current_player)[0])
    with pytest.raises(IllegalActionError, match=message):
        step(state, make_action(mine, theirs, state.armies_to_place), RNG)


@pytest.mark.parametrize(
    "action, message",
    [
        (TradeCards((0, 3)), "exactly 3 cards"),
        (TradeCards((0, 3, 6, 9)), "exactly 3 cards"),
        (TradeCards((0, 0, 3)), "twice"),
        (TradeCards((0, 3, 12)), "doesn't hold card 12"),
        (TradeCards(5), "tuple of 3 cards"),
    ],
)
def test_bad_trades_are_rejected(action, message):
    state = turn_start(cards_for("IIII"))  # cards 0, 3, 6 and 9
    with pytest.raises(IllegalActionError, match=message):
        step(state, action, RNG)


def test_actions_from_the_wrong_phase_are_rejected():
    trading = turn_start(cards_for("ICA"))
    placing = turn_start(())
    t = int(np.flatnonzero(placing.owners == placing.current_player)[0])
    with pytest.raises(IllegalActionError, match="Place isn't allowed in the trade phase"):
        step(trading, Place(t, 1), RNG)
    for action in (TradeCards(cards_for("ICA")), SkipTrade(), Attack(t, 0), EndAttack(), (t, 1)):
        with pytest.raises(IllegalActionError, match="isn't allowed in the reinforce phase"):
            step(placing, action, RNG)


def test_a_whole_turn_without_attacking_passes_play_on():
    state = turn_start(())
    player = state.current_player
    t = int(np.flatnonzero(state.owners == player)[0])
    state = checked_step(state, Place(t, state.armies_to_place))
    assert state.phase == "attack"
    state = checked_step(state, EndAttack())
    assert state.phase == "fortify"
    state = checked_step(state, SkipFortify())
    assert state.current_player == state.turn_order[1] != player
    assert state.turn == 2


# --- legal_actions ----------------------------------------------------------


def test_legal_placements_are_1_or_all_on_each_owned_territory():
    state = turn_start(())
    left = state.armies_to_place
    mine = np.flatnonzero(state.owners == state.current_player).tolist()
    assert legal_actions(state) == [a for t in mine for a in (Place(t, 1), Place(t, left))]


def test_legal_trades_list_each_set_once():
    i1, i2, i3, c, a = hand = cards_for("IIICA")
    state = turn_start(hand)
    assert set(legal_actions(state)) == {
        TradeCards((i1, i2, i3)),
        TradeCards((i1, c, a)),
        TradeCards((i2, c, a)),
        TradeCards((i3, c, a)),
    }  # 5 cards: no SkipTrade


@pytest.mark.parametrize("seed", range(60))
def test_random_turns_accept_every_legal_action_and_never_change_the_old_state(seed):
    rng = np.random.default_rng(seed)
    card_mode = ("fixed", "progressive")[seed % 2]
    deck_size = 42 + 3
    hand = tuple(rng.permutation(deck_size)[: rng.integers(0, 9)].tolist())
    state = turn_start(hand, owned=None, seed=seed, card_mode=card_mode, territory_card_bonus=bool(seed % 3))
    steps = 0
    while state.phase in ("trade", "reinforce"):
        actions = legal_actions(state)
        assert actions
        for action in actions:  # every legal action is accepted
            checked_step(state, action)
        action = actions[rng.integers(len(actions))]
        new = checked_step(state, action)
        if isinstance(action, Place):
            # Placing only moves armies from the pool to the board.
            assert board_total(new) + new.armies_to_place == board_total(state) + state.armies_to_place
        # No card is ever lost or copied.
        assert sorted(sum(new.hands, ()) + new.draw_pile) == list(range(deck_size))
        assert GameState.from_json(new.to_json()) == new
        state = new
        steps += 1
    assert state.phase == "attack" and state.armies_to_place == 0
    assert steps >= 1


# --- Actions themselves -----------------------------------------------------


def test_actions_only_equal_actions_of_the_same_type():
    assert SkipTrade() != SkipFortify() and SkipTrade() != EndAttack()
    assert Place(3, 5) != Attack(3, 5)
    assert Place(3, 5) != (3, 5)
    assert Place(3, 5) == Place(3, 5)
    assert len({SkipTrade(), SkipFortify(), EndAttack(), SkipTrade()}) == 3
    assert hash(Place(3, 5)) == hash(Place(3, 5))


def test_actions_cannot_be_changed():
    with pytest.raises(AttributeError):
        Place(3, 5).armies = 2


# --- JSON -------------------------------------------------------------------


def test_json_round_trip_mid_trade_and_mid_placement():
    state = turn_start(cards_for("IICCA"), sets_traded=4, card_mode="progressive")
    assert GameState.from_json(state.to_json()) == state
    state = checked_step(state, TradeCards(cards_for("ICA")))
    t = int(np.flatnonzero(state.owners == state.current_player)[0])
    state = checked_step(state, Place(t, 2))
    again = GameState.from_json(state.to_json())
    assert again == state
    assert again.armies_to_place == state.armies_to_place > 0
