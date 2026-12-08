"""What happens at the table, beyond who wins: bonus breaks, how long
continents stay held, and whether players attack a runaway leader.

``TableStats`` watches a game like a bot's memory does (``observe(before,
action, after)`` after every move; ``play_game(..., watchers=[stats])``) and
counts, for the whole table:

- **Bonus breaks:** captures that take a territory from a player who owned
  its whole continent.
- **Holds:** each time a player completes a continent a hold starts; it ends
  when anyone takes a territory there, or when the game ends. A hold's
  length is the number of turns the holder started while holding it, which
  is the number of times the bonus was paid. A continent completed and lost
  before the holder's next turn is a hold of 0.
- **Attacks on a runaway leader:** an attack counts once per territory
  attacked per turn (as in bots/memory.py). An attack is made *while a
  runaway leader is ahead* if, just before it, the leader (``board_stats``
  in bots/features.py) is at least ``RUNAWAY`` stronger than the next
  player (dominance at least 0.25) and isn't the attacker. The share is how
  many of those attacks were on the leader. For comparison, ``by chance``
  is the average share of the attacker's possible targets (enemy
  territories next to its territories with 2 or more armies) that were the
  leader's: what the share would be if targets were picked at random.

eval/tournament.py adds these to every game's result and sums them up in
its report. Python and numpy only.
"""

from __future__ import annotations

from engine.actions import Attack
from engine.map_classic import CONTINENT_TERRITORIES, NEIGHBOURS, NUM_CONTINENTS, TERRITORY_CONTINENT

from bots.features import board_stats

#: A leader at least this far ahead (dominance: strength ratio - 1) is a
#: runaway leader.
RUNAWAY = 0.25

_CONTINENT_OF = TERRITORY_CONTINENT.tolist()


def continent_owners(owners) -> list[int]:
    """Who owns each whole continent, or -1."""
    found = []
    for members in CONTINENT_TERRITORIES:
        first = owners[members[0]]
        found.append(first if all(owners[t] == first for t in members) else -1)
    return found


class TableStats:
    """Counts bonus breaks, holds and attacks on a runaway leader in one game
    (see the module docstring). Call ``observe`` after every move from the
    first, then ``finish(final_state)``; ``result()`` gives the counts."""

    def __init__(self) -> None:
        self.bonus_breaks = 0
        self.holds: list[dict] = []  # finished holds: {"continent", "player", "paid"}
        self._open: list[dict | None] = [None] * NUM_CONTINENTS
        self.attacks = 0
        self.runaway_attacks = 0
        self.runaway_on_leader = 0
        self.runaway_leader_targets = 0.0
        self._started = False
        self._turn = None
        self._targets: set[int] = set()

    def _begin(self, state) -> None:
        """Holds at the start of the game, and the first turn's payment."""
        for c, owner in enumerate(continent_owners(state.owners.tolist())):
            if owner >= 0:
                self._open[c] = {"continent": c, "player": owner, "paid": 0}
        self._turn_starts(state)

    def _turn_starts(self, state) -> None:
        p = state.current_player
        for hold in self._open:
            if hold is not None and hold["player"] == p:
                hold["paid"] += 1

    def observe(self, before, action, after) -> None:
        if not self._started:
            self._started = True
            self._begin(before)
        if type(action) is Attack:
            target = int(action.target)
            if before.turn != self._turn:
                self._turn, self._targets = before.turn, set()
            if target not in self._targets:
                self._targets.add(target)
                self.attacks += 1
                owners, armies = before.owners.tolist(), before.armies.tolist()
                stats = board_stats(owners, armies, before.num_players)
                me = before.current_player
                if stats.dominance >= RUNAWAY and stats.leader != me:
                    self.runaway_attacks += 1
                    if owners[target] == stats.leader:
                        self.runaway_on_leader += 1
                    targets = {n for t, o in enumerate(owners) if o == me and armies[t] >= 2 for n in NEIGHBOURS[t] if owners[n] != me}
                    self.runaway_leader_targets += sum(owners[n] == stats.leader for n in targets) / len(targets)
            if after.owners[target] != before.owners[target]:  # captured
                c = _CONTINENT_OF[target]
                hold = self._open[c]
                if hold is not None:
                    self.bonus_breaks += 1
                    self.holds.append(hold)
                    self._open[c] = None
                attacker = before.current_player
                if all(after.owners[t] == attacker for t in CONTINENT_TERRITORIES[c]):
                    self._open[c] = {"continent": c, "player": attacker, "paid": 0}
        if after.turn != before.turn and after.phase != "game_over":
            self._turn_starts(after)

    def finish(self, state) -> None:
        """Close the holds still open when the game ends."""
        for c, hold in enumerate(self._open):
            if hold is not None:
                self.holds.append(hold)
                self._open[c] = None

    def result(self) -> dict:
        return {
            "bonus_breaks": self.bonus_breaks,
            "holds": [h["paid"] for h in self.holds],
            "attacks": self.attacks,
            "runaway_attacks": self.runaway_attacks,
            "runaway_on_leader": self.runaway_on_leader,
            "runaway_leader_targets": self.runaway_leader_targets,
        }
