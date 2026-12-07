"""Action types and ``legal_actions(state)``.

Each turn is broken into small decisions (CLAUDE.md section 5.1), and each
decision is one small, unchangeable action:

=================  ==========================================================
Phase              Actions
=================  ==========================================================
trade              ``TradeCards(cards)``, or ``SkipTrade()`` unless forced
reinforce          ``Place(territory, armies)``
attack             ``Attack(source, target, ...)`` or ``EndAttack()``
move_in            ``MoveIn(armies)``
fortify            ``Fortify(source, target, armies)`` or ``SkipFortify()``
                   (M2 step 5)
game_over          nothing
=================  ==========================================================

Territories are indices from map_classic.py and cards are card ids from
cards.py. Pass an action to ``step()`` in game.py.

Actions are NamedTuples, but an action only equals an action of the same
type. Plain NamedTuples compare as bare tuples, so ``SkipTrade()`` would
equal ``SkipFortify()`` and ``Place(3, 5)`` would equal ``Attack(3, 5)``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from engine.cards import MUST_TRADE_AT, valid_sets
from engine.map_classic import NEIGHBOURS
from engine.state import GameState


class IllegalActionError(ValueError):
    """An action that isn't allowed in this state. The message says why."""


class TradeCards(NamedTuple):
    """Trade three cards for armies. Their order picks the +2 territory bonus."""

    cards: tuple[int, int, int]


class SkipTrade(NamedTuple):
    """Don't trade (or stop trading) this turn. Not allowed holding 5+ cards."""


class Place(NamedTuple):
    """Place ``armies`` (1 to all that are left) on your own ``territory``."""

    territory: int
    armies: int


class Attack(NamedTuple):
    """Attack ``target`` from ``source``, with a blitz or one single roll.

    - Blitz (``blitz=True``, the default): fight with ``commit`` attacking
      troops until the territory falls or they're all lost, settled with one
      random draw using the game's dice mode. ``commit=None`` means all but
      the army that stays behind.
    - Single roll (``blitz=False``): roll ``dice`` dice once, always true
      random. ``dice=None`` means as many as allowed, ``min(3, armies - 1)``.
      The defender rolls ``min(2, armies)``.
    """

    source: int
    target: int
    blitz: bool = True
    commit: int | None = None
    dice: int | None = None


class EndAttack(NamedTuple):
    """Stop attacking and go on to fortify."""


class MoveIn(NamedTuple):
    """Move ``armies`` from the attacking territory into the one just captured.

    At least the number of dice in the last roll (``min(3, attackers left)``
    after a blitz), and at most all but one of the source's armies.
    """

    armies: int


class Fortify(NamedTuple):
    """Move ``armies`` from ``source`` to ``target``. Not built yet (M2 step 5)."""

    source: int
    target: int
    armies: int


class SkipFortify(NamedTuple):
    """End the turn without fortifying. Not built yet (M2 step 5)."""


ACTION_TYPES = (TradeCards, SkipTrade, Place, Attack, EndAttack, MoveIn, Fortify, SkipFortify)


def _same_type_eq(self, other):
    return type(self) is type(other) and tuple.__eq__(self, other)


def _same_type_ne(self, other):
    return not _same_type_eq(self, other)


def _same_type_hash(self):
    return hash((type(self).__name__, tuple.__hash__(self)))


for _cls in ACTION_TYPES:
    _cls.__eq__ = _same_type_eq
    _cls.__ne__ = _same_type_ne
    _cls.__hash__ = _same_type_hash
del _cls


def legal_actions(state: GameState) -> list:
    """The actions the current player may take now.

    The list is kept short for speed: each card set appears once, with its
    cards in the order held; for placing only ``Place(t, 1)`` and
    ``Place(t, all that are left)`` are listed for each territory; each
    attack is listed as a full blitz and as one single roll with the most
    dice; and a move-in offers the fewest, about half and all but one.
    ``step()`` also accepts the same cards in another order, any number of
    armies from 1 to all that are left, any valid ``commit`` or ``dice``,
    and any move-in amount in range.
    """
    player = state.current_player
    if state.phase == "trade":
        hand = state.hands[player]
        actions: list = [TradeCards(cards) for cards in valid_sets(hand)]
        if len(hand) < MUST_TRADE_AT:
            actions.append(SkipTrade())
        return actions
    if state.phase == "reinforce":
        left = state.armies_to_place
        actions = []
        for t in np.flatnonzero(state.owners == player).tolist():
            actions.append(Place(t, 1))
            if left > 1:
                actions.append(Place(t, left))
        return actions
    if state.phase == "attack":
        actions = []
        owners, armies = state.owners, state.armies
        for source in np.flatnonzero((owners == player) & (armies >= 2)).tolist():
            spare = int(armies[source]) - 1
            for target in NEIGHBOURS[source]:
                if owners[target] != player:
                    actions.append(Attack(source, target, blitz=True, commit=spare))
                    actions.append(Attack(source, target, blitz=False, dice=min(3, spare)))
        actions.append(EndAttack())
        return actions
    if state.phase == "move_in":
        return [MoveIn(k) for k in move_in_choices(state)]
    if state.phase == "game_over":
        return []
    raise NotImplementedError(f"the {state.phase!r} phase isn't built yet")


def move_in_choices(state: GameState) -> list[int]:
    """The move-in amounts legal_actions offers: the fewest, about half the
    source's armies, and all but one, without repeats."""
    source, _, fewest = state.pending_move_in
    most = int(state.armies[source]) - 1
    half = min(max(int(state.armies[source]) // 2, fewest), most)
    return sorted({fewest, half, most})
