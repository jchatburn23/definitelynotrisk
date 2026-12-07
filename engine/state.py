"""GameState: everything about a game at one moment.

Per-territory data lives in numpy arrays indexed by the territory indices
from map_classic.py. Players are numbered 0 to ``num_players - 1``; that
number is a player's seat and never changes. The order of play is
``turn_order``, which is random.

States are never changed in place by the engine: ``step()`` in game.py will
return a new state (CLAUDE.md section 5.1). If you hold a state and want to
change it, call ``copy()`` first. ``copy()`` is cheap: only the two numpy
arrays are copied, because everything else is a tuple, number or string,
and those can't be changed anyway.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass

import numpy as np

from engine.map_classic import NUM_TERRITORIES
from engine.rules import RuleSet

#: The parts of a turn (section 4.2), plus the end of the game.
#: "move_in" is the choice of how many armies follow a capture.
PHASES = ("trade", "reinforce", "attack", "move_in", "fortify", "game_over")

#: Bump this when the JSON layout changes, so old saved games are caught.
JSON_VERSION = 4


@dataclass(slots=True, eq=False)
class GameState:
    """One moment of a game.

    - ``rules``: the RuleSet for this game.
    - ``owners[t]``: the player who owns territory ``t`` (numpy, 42 entries).
    - ``armies[t]``: the armies on territory ``t`` (numpy, 42 entries).
    - ``turn_order``: players in the order they play, e.g. ``(3, 0, 5, 1, 4, 2)``.
    - ``current_player``: whose turn it is.
    - ``phase``: which part of the turn we're in, one of ``PHASES``.
    - ``turn``: the turn number, starting at 1. Every player's turn counts,
      so with 6 players turn 7 is the first player's second turn.
    - ``round``: the round number, starting at 1. A round is one turn for
      every player still in the game; a new one starts when play passes the
      end of ``turn_order``.
    - ``armies_to_place``: armies the current player still has to place this
      turn: reinforcements plus card trades, minus what's been placed.
    - ``hands[p]``: the card ids player ``p`` holds (see cards.py).
    - ``draw_pile``: card ids, top card first. Traded cards go to the bottom.
    - ``sets_traded``: card sets traded so far by everyone (for progressive
      card values).
    - ``captured_this_turn``: has the current player captured a territory
      this turn? If so they draw a card at the end of it.
    - ``pending_move_in``: in the move_in phase, ``(source, target, fewest
      armies to move)``; otherwise None. The captured territory holds 0
      armies until the move-in.
    - ``eliminated``: players who have been knocked out, first out first.
    """

    rules: RuleSet
    owners: np.ndarray
    armies: np.ndarray
    turn_order: tuple[int, ...]
    current_player: int
    phase: str
    turn: int
    round: int
    armies_to_place: int
    hands: tuple[tuple[int, ...], ...]
    draw_pile: tuple[int, ...]
    sets_traded: int
    captured_this_turn: bool
    pending_move_in: tuple[int, int, int] | None
    eliminated: tuple[int, ...]

    @property
    def num_players(self) -> int:
        return self.rules.num_players

    def territory_counts(self) -> np.ndarray:
        """How many territories each player owns, by player number."""
        return np.bincount(self.owners, minlength=self.num_players)

    def army_counts(self) -> np.ndarray:
        """How many armies each player has on the board, by player number."""
        return np.bincount(self.owners, weights=self.armies, minlength=self.num_players).astype(np.int64)

    def copy(self) -> GameState:
        """A copy that can be changed without changing this state."""
        return GameState(
            rules=self.rules,
            owners=self.owners.copy(),
            armies=self.armies.copy(),
            turn_order=self.turn_order,
            current_player=self.current_player,
            phase=self.phase,
            turn=self.turn,
            round=self.round,
            armies_to_place=self.armies_to_place,
            hands=self.hands,
            draw_pile=self.draw_pile,
            sets_traded=self.sets_traded,
            captured_this_turn=self.captured_this_turn,
            pending_move_in=self.pending_move_in,
            eliminated=self.eliminated,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GameState):
            return NotImplemented
        for field in dataclasses.fields(self):
            mine, theirs = getattr(self, field.name), getattr(other, field.name)
            if isinstance(mine, np.ndarray):
                if not np.array_equal(mine, theirs):
                    return False
            elif mine != theirs:
                return False
        return True

    def to_json(self) -> str:
        """The whole state as a JSON string, for the web page, saves and replays.

        Territory lists are in territory index order (map_classic.py).
        """
        data = {
            "version": JSON_VERSION,
            "rules": dataclasses.asdict(self.rules),
            "owners": self.owners.tolist(),
            "armies": self.armies.tolist(),
            "turn_order": [int(p) for p in self.turn_order],
            "current_player": int(self.current_player),
            "phase": self.phase,
            "turn": int(self.turn),
            "round": int(self.round),
            "armies_to_place": int(self.armies_to_place),
            "hands": [[int(c) for c in hand] for hand in self.hands],
            "draw_pile": [int(c) for c in self.draw_pile],
            "sets_traded": int(self.sets_traded),
            "captured_this_turn": bool(self.captured_this_turn),
            "pending_move_in": None if self.pending_move_in is None else [int(x) for x in self.pending_move_in],
            "eliminated": [int(p) for p in self.eliminated],
        }
        return json.dumps(data, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> GameState:
        """Rebuild a state from ``to_json()`` output."""
        data = json.loads(text)
        if data.get("version") != JSON_VERSION:
            raise ValueError(f"expected JSON version {JSON_VERSION}, got {data.get('version')!r}")
        rules = RuleSet(**data["rules"])
        owners = np.array(data["owners"], dtype=np.int64)
        armies = np.array(data["armies"], dtype=np.int64)
        if owners.shape != (NUM_TERRITORIES,) or armies.shape != (NUM_TERRITORIES,):
            raise ValueError(f"owners and armies must have {NUM_TERRITORIES} entries each")
        if data["phase"] not in PHASES:
            raise ValueError(f"unknown phase {data['phase']!r}")
        if len(data["hands"]) != rules.num_players:
            raise ValueError(f"expected {rules.num_players} hands, got {len(data['hands'])}")
        return cls(
            rules=rules,
            owners=owners,
            armies=armies,
            turn_order=tuple(data["turn_order"]),
            current_player=data["current_player"],
            phase=data["phase"],
            turn=data["turn"],
            round=data["round"],
            armies_to_place=data["armies_to_place"],
            hands=tuple(tuple(hand) for hand in data["hands"]),
            draw_pile=tuple(data["draw_pile"]),
            sets_traded=data["sets_traded"],
            captured_this_turn=data["captured_this_turn"],
            pending_move_in=None if data["pending_move_in"] is None else tuple(data["pending_move_in"]),
            eliminated=tuple(data["eliminated"]),
        )
