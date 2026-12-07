"""The engine's public interface (CLAUDE.md section 5.1).

Written so far:

- ``new_game(rules, rng) -> GameState``: random setup (section 4.4).
- ``reinforcements(state, player)``: armies for the start of a turn (section 4.2).
- ``step(state, action, rng) -> GameState``: the trade and reinforce
  phases so far. It never changes the old state.
- ``legal_actions(state)`` is in actions.py.

Still to come in M2:

- ``step()`` for attacking, moving in, fortifying and the end of a turn
- ``is_terminal(state)`` and ``winner(state)``
- ``observation(state, player) -> numpy array``, for the learning code

``GameState.to_json()`` and ``GameState.from_json()`` in state.py handle the
web page, saved games and replays.

All randomness comes from the ``numpy.random.Generator`` passed in, so the
same seed and the same actions always give the same game (ground rule 3).
"""

from __future__ import annotations

import operator

import numpy as np

from engine.actions import IllegalActionError, Place, SkipTrade, TradeCards
from engine.cards import (
    MUST_TRADE_AT,
    TERRITORY_BONUS,
    card_name,
    has_set,
    is_valid_set,
    is_wild,
    new_deck,
    set_value,
)
from engine.map_classic import CONTINENT_BONUS, CONTINENT_MASK, NUM_TERRITORIES, TERRITORY_NAMES
from engine.rules import RuleSet
from engine.state import GameState


def new_game(rules: RuleSet, rng: np.random.Generator) -> GameState:
    """Set up a new game at random, like the app's auto setup.

    1. The turn order is shuffled.
    2. The 42 territories are shuffled and dealt one at a time in turn
       order, so everyone gets the same number, give or take one. With 4
       or 5 players 42 doesn't split evenly, and the first two players in
       turn order get one extra.
    3. Every territory gets 1 army. Each player's other starting armies are
       then placed one at a time on their own territories, each army on a
       territory picked at random.
    4. The deck is shuffled.

    The first player's turn then starts. Nobody holds cards yet, so it
    starts at the reinforce phase.
    """
    if rules.neutral_player:
        raise NotImplementedError("the neutral player isn't built yet")
    n = rules.num_players

    turn_order = tuple(int(p) for p in rng.permutation(n))

    owners = np.empty(NUM_TERRITORIES, dtype=np.int64)
    deal_order = rng.permutation(NUM_TERRITORIES)
    owners[deal_order] = np.array(turn_order)[np.arange(NUM_TERRITORIES) % n]

    armies = np.ones(NUM_TERRITORIES, dtype=np.int64)
    for player in range(n):
        mine = np.flatnonzero(owners == player)
        extra = rules.starting_armies_each - len(mine)
        armies[mine] += rng.multinomial(extra, np.full(len(mine), 1 / len(mine)))

    state = GameState(
        rules=rules,
        owners=owners,
        armies=armies,
        turn_order=turn_order,
        current_player=turn_order[0],
        phase="reinforce",
        turn=1,
        armies_to_place=0,
        hands=((),) * n,
        draw_pile=new_deck(rules, rng),
        sets_traded=0,
        captured_this_turn=False,
        eliminated=(),
    )
    _begin_turn(state)
    return state


def reinforcements(state: GameState, player: int) -> int:
    """Armies ``player`` gets at the start of a turn, before any card trade.

    ``max(3, territories // 3)``, plus the bonus for each continent the
    player owns all of (section 4.2). Call it at the start of the turn:
    continent bonuses count continents owned then.
    """
    owned = state.owners == player
    base = max(3, int(owned.sum()) // 3)
    # A continent is whole if none of its territories belongs to anyone else.
    whole = ~(CONTINENT_MASK & ~owned).any(axis=1)
    return base + int(CONTINENT_BONUS[whole].sum())


def _begin_turn(state: GameState) -> None:
    """Start the current player's turn. Changes ``state``: pass a fresh copy.

    The armies to place are worked out now, from what the player owns at the
    start of the turn. The turn starts with trading if the player holds a
    valid set, and otherwise goes straight to placing armies.
    """
    player = state.current_player
    state.armies_to_place = reinforcements(state, player)
    state.captured_this_turn = False
    state.phase = "trade" if has_set(state.hands[player]) else "reinforce"


# --- step() -----------------------------------------------------------------

_ALLOWED = {
    "trade": "TradeCards or SkipTrade",
    "reinforce": "Place",
}


def step(state: GameState, action, rng: np.random.Generator) -> GameState:
    """Apply ``action`` for the current player and return the new state.

    ``state`` is never changed. An action that isn't allowed raises
    ``IllegalActionError`` with the reason. ``legal_actions(state)`` in
    actions.py lists the allowed actions.
    """
    phase = state.phase
    if phase == "trade":
        if isinstance(action, TradeCards):
            return _trade(state, action)
        if isinstance(action, SkipTrade):
            return _skip_trade(state)
    elif phase == "reinforce":
        if isinstance(action, Place):
            return _place(state, action)
    else:
        raise NotImplementedError(f"the {phase!r} phase isn't built yet")
    raise IllegalActionError(
        f"{type(action).__name__} isn't allowed in the {phase} phase (allowed: {_ALLOWED[phase]})"
    )


def _whole_number(value, what: str) -> int:
    if isinstance(value, bool):
        raise IllegalActionError(f"{what} must be a whole number, not {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise IllegalActionError(f"{what} must be a whole number, not {value!r}") from None


def _trade(state: GameState, action: TradeCards) -> GameState:
    player = state.current_player
    hand = state.hands[player]
    try:
        cards = tuple(_whole_number(c, "a card") for c in action.cards)
    except TypeError:
        raise IllegalActionError(f"TradeCards needs a tuple of 3 cards, not {action.cards!r}") from None
    if len(cards) != 3:
        raise IllegalActionError(f"a trade is exactly 3 cards, not {len(cards)}")
    if len(set(cards)) != 3:
        raise IllegalActionError(f"the same card can't be traded twice: {cards}")
    for card in cards:
        if card not in hand:
            raise IllegalActionError(f"player {player} doesn't hold card {card}")
    if not is_valid_set(cards):
        names = ", ".join(card_name(c) for c in cards)
        raise IllegalActionError(
            f"{names} isn't a valid set: trade three of one symbol, one of each, or any two plus a wild"
        )

    new = state.copy()
    new.armies_to_place += set_value(cards, state.rules, state.sets_traded)
    new.sets_traded += 1
    if state.rules.territory_card_bonus:
        # +2 on the first card, in the order given, whose territory the
        # player owns. At most once per trade.
        for card in cards:
            if not is_wild(card) and new.owners[card] == player:
                new.armies[card] += TERRITORY_BONUS
                break
    kept = tuple(c for c in hand if c not in cards)
    new.hands = state.hands[:player] + (kept,) + state.hands[player + 1 :]
    new.draw_pile = state.draw_pile + cards  # traded cards go to the bottom
    if not has_set(kept):
        new.phase = "reinforce"
    return new


def _skip_trade(state: GameState) -> GameState:
    held = len(state.hands[state.current_player])
    if held >= MUST_TRADE_AT:
        raise IllegalActionError(
            f"player {state.current_player} holds {held} cards, so must trade until holding "
            f"fewer than {MUST_TRADE_AT}"
        )
    new = state.copy()
    new.phase = "reinforce"
    return new


def _place(state: GameState, action: Place) -> GameState:
    player = state.current_player
    territory = _whole_number(action.territory, "the territory")
    armies = _whole_number(action.armies, "the number of armies")
    if not 0 <= territory < NUM_TERRITORIES:
        raise IllegalActionError(f"there's no territory {territory} (territories are 0 to {NUM_TERRITORIES - 1})")
    owner = int(state.owners[territory])
    if owner != player:
        raise IllegalActionError(
            f"player {player} can't place armies on {TERRITORY_NAMES[territory]}: it belongs to player {owner}"
        )
    left = state.armies_to_place
    if not 1 <= armies <= left:
        raise IllegalActionError(f"player {player} can place 1 to {left} armies, not {armies}")

    new = state.copy()
    new.armies[territory] += armies
    new.armies_to_place -= armies
    if new.armies_to_place == 0:
        new.phase = "attack"
    return new
