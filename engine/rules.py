"""RuleSet: one frozen dataclass holding every configurable rule (ground rule 5).

The defaults copy the app's Classic 6-player FFA game (CLAUDE.md sections 4
and 4.6). Change a setting by making a new RuleSet::

    from engine.rules import RuleSet
    rules = RuleSet()                                  # the app's game
    one_v_one = RuleSet(num_players=2)                 # 40 armies each
    classic = RuleSet(card_mode="progressive", fortify_mode="adjacent")

A RuleSet can't be changed once made. ``dataclasses.replace(rules, ...)``
makes a changed copy, and checks it the same way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from engine.battle import DICE_MODES
from engine.map_classic import NUM_TERRITORIES

CARD_MODES = ("fixed", "progressive", "none")
FORTIFY_MODES = ("connected", "adjacent")
SETUP_MODES = ("random",)

#: The classic board game's starting armies for each player, by player count.
CLASSIC_STARTING_ARMIES = {2: 40, 3: 35, 4: 30, 5: 25, 6: 20}


@dataclass(frozen=True, slots=True)
class RuleSet:
    """Every rule that differs between Risk editions and the app.

    - ``num_players``: 2 to 6. Default 6, the app's FFA.
    - ``card_mode``: ``"fixed"`` (default, the app: sets worth 4 / 6 / 8 /
      10), ``"progressive"`` (classic: 4, 6, 8, 10, 12, 15, then +5) or
      ``"none"``.
    - ``territory_card_bonus``: +2 armies on a traded card's territory if you
      own it. Default True, still to check in the app for fixed cards.
    - ``wild_cards``: wild cards in the deck. Default 2 (classic), still to
      check in the app.
    - ``fortify_mode``: ``"connected"`` (default, the app: along a chain of
      your own territories) or ``"adjacent"`` (classic).
    - ``dice_mode``: for blitz only, ``"balanced"`` (default, SMG Studio's
      Balanced Blitz, used with permission) or ``"true_random"``. Single
      rolls are always true random.
    - ``setup_mode``: ``"random"`` (the app's auto setup), the only one so far.
    - ``starting_armies``: armies each player starts with. None (default)
      means the classic number for the player count: 40 / 35 / 30 / 25 / 20
      for 2-6 players (still to check in the app). Read the number actually
      used from ``starting_armies_each``.
    - ``neutral_player``: classic 2-player rules add a neutral army. Default
      False, as in the app. Only allowed with 2 players, and not built yet.
    - ``defender_always_max``: the defender always rolls as many dice as it
      can. Default True.
    - ``max_rounds``: the game stops as a draw after this many rounds. A
      round is one turn for every player still in the game. Default 200.
    """

    num_players: int = 6
    card_mode: str = "fixed"
    territory_card_bonus: bool = True
    wild_cards: int = 2
    fortify_mode: str = "connected"
    dice_mode: str = "balanced"
    setup_mode: str = "random"
    starting_armies: int | None = None
    neutral_player: bool = False
    defender_always_max: bool = True
    max_rounds: int = 200

    def __post_init__(self) -> None:
        _check_int("num_players", self.num_players, low=2, high=6)
        _check_choice("card_mode", self.card_mode, CARD_MODES)
        _check_bool("territory_card_bonus", self.territory_card_bonus)
        _check_int("wild_cards", self.wild_cards, low=0)
        _check_choice("fortify_mode", self.fortify_mode, FORTIFY_MODES)
        _check_choice("dice_mode", self.dice_mode, DICE_MODES)
        _check_choice("setup_mode", self.setup_mode, SETUP_MODES)
        if self.starting_armies is not None:
            # Every territory starts with 1 army, so each player needs at
            # least as many armies as the most territories anyone is dealt.
            most_territories = math.ceil(NUM_TERRITORIES / self.num_players)
            _check_int("starting_armies", self.starting_armies, low=most_territories)
        _check_bool("neutral_player", self.neutral_player)
        if self.neutral_player and self.num_players != 2:
            raise ValueError("neutral_player is only for 2-player games")
        _check_bool("defender_always_max", self.defender_always_max)
        _check_int("max_rounds", self.max_rounds, low=1)

    @property
    def starting_armies_each(self) -> int:
        """The armies each player starts with, once the default is filled in."""
        if self.starting_armies is None:
            return CLASSIC_STARTING_ARMIES[self.num_players]
        return self.starting_armies


def _check_int(name: str, value: object, low: int, high: int | None = None) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be a whole number, not {value!r}")
    if value < low or (high is not None and value > high):
        allowed = f"from {low} to {high}" if high is not None else f"at least {low}"
        raise ValueError(f"{name} must be {allowed}, not {value}")


def _check_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be True or False, not {value!r}")


def _check_choice(name: str, value: object, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, not {value!r}")
