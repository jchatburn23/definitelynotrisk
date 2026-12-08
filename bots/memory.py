"""Memory: what every player has done to every other, from public information.

HeuristicBot (CLAUDE.md section 6, stage 1) keeps one ``Memory``. Whoever runs
the game calls the bot's ``observe(before, action, after)`` after every move,
whoever made it (``engine.game.observers``), and the bot passes it on to
``Memory.observe``. The memory reads only what everyone at the table can see:
the board, whose turn it is, the moves, and how many cards each player holds.
It never reads which cards anyone holds or the draw pile (the tests check
this by shuffling the hidden cards).

It keeps tables for every pair of players, ``table[a][b]`` being what
player ``a`` did to player ``b``, so it works the same whatever seat the bot
sits in:

- ``attacks[a][b]``: attacks by ``a`` on ``b``. Each territory attacked in a
  turn counts once, however many single rolls it took. Fades by ``DECAY``
  each round.
- ``taken[a][b]``: territories ``a`` took from ``b``. Fades by
  ``GRUDGE_DECAY`` each round, more slowly.
- ``quiet[a][b]`` (the same both ways): turns, of either player, that ended
  with the two sharing a border and neither having attacked the other that
  turn. Any attack between them sets it back to 0. ``TRUCE_TURNS`` quiet
  turns make a truce.
- ``truces_broken[a][b]``: times ``a`` attacked ``b`` during a truce. Fades
  by ``GRUDGE_DECAY``.
- ``bonuses_broken[a][b]``: times ``a`` took a territory from a continent
  ``b`` owned whole, breaking its bonus. Fades by ``GRUDGE_DECAY``.
- ``last_bonus_break[a][b]``: the round in which ``a`` last broke ``b``'s
  continent bonus, or None if it never has.
- ``bonus_respect[a][b]``: turns in which ``a`` left ``b``'s continent bonus
  alone while able to break it: when ``a`` ended its attacks, ``b`` owned a
  whole continent, ``a`` had a stack next to it with at least an
  ``ABLE_CHANCE`` blitz chance of taking one of its territories, and ``a``
  hadn't attacked any continent ``b`` owned whole that turn. Any attack by
  ``a`` on a continent ``b`` owns whole sets it back to 0, whether or not
  it breaks the bonus. It doesn't fade: it's a record of the whole game.
- ``broken_this_turn``: players whose continent bonus the player whose turn
  it is has broken so far this turn.
- ``income[p]``: armies player ``p`` received in their last turn:
  reinforcements plus every card trade, the +2 territory bonus included.
  None before their first turn ends.
- ``leader`` and ``leader_since``: the strongest player (bots/features.py,
  ``board_stats``) when the last turn ended, and the round they took the lead.
- ``pile_known``: the traded cards known to be in the draw pile, in order.
  Traded sets are public and go to the bottom of the pile; each card drawn
  comes off the top. The pile's size is public too (the deck less every
  hand), so once the unseen cards on top have all been drawn, the next card
  drawn is the first of these, and it leaves the list (who drew it is
  forgotten: that card is unseen again). bots/deck.py uses it for the odds
  of the next card.

Python only, so it can run in the browser.
"""

from __future__ import annotations

from engine.actions import Attack, EndAttack, TradeCards
from engine.map_classic import BORDERS, CONTINENT_TERRITORIES, NEIGHBOURS, TERRITORY_CONTINENT

from bots.deck import deck_size
from bots.features import blitz_stats, board_stats

#: Attacks fade by this much each round (a half-life of about 2 rounds).
DECAY = 0.7
#: Territories taken, truces broken and bonuses broken fade by this much each
#: round (a half-life of about 6.6 rounds).
GRUDGE_DECAY = 0.9
#: A shared border quiet for this many turns (of either player) is a truce.
TRUCE_TURNS = 4
#: A player is able to break a continent bonus if one of their stacks has at
#: least this blitz chance of taking a territory of it.
ABLE_CHANCE = 0.5

_CONTINENT_OF = TERRITORY_CONTINENT.tolist()


# Every bot's memory sees the same move, so the leader after it is worked out
# once and shared. The state is kept (not its id) so it can't be confused
# with a later one.
_last_leader: list = [None, None]


def _leader(state, owners: list) -> int:
    if _last_leader[0] is not state:
        _last_leader[:] = [state, board_stats(owners, state.armies.tolist(), state.num_players).leader]
    return _last_leader[1]


def _table(n: int) -> list[list[float]]:
    return [[0.0] * n for _ in range(n)]


class Memory:
    """What every player has done to every other (see the module docstring).

    Make one per bot per game, and call ``observe`` after every move from the
    first. A memory that has seen nothing is all zeros, which is also fine.
    """

    def __init__(self, num_players: int) -> None:
        n = num_players
        self.num_players = n
        self.attacks = _table(n)
        self.taken = _table(n)
        self.quiet = [[0] * n for _ in range(n)]
        self.truces_broken = _table(n)
        self.bonuses_broken = _table(n)
        self.last_bonus_break: list[list[int | None]] = [[None] * n for _ in range(n)]
        self.bonus_respect = [[0] * n for _ in range(n)]
        self.broken_this_turn: set[int] = set()
        self.income: list[int | None] = [None] * n
        self.leader: int | None = None
        self.leader_since: int | None = None
        self.pile_known: list[int] = []
        self.moves_seen = 0
        # This turn so far.
        self._started = False
        self._turn_income = 0
        self._targets: set[int] = set()  # territories attacked
        self._attacked: set[int] = set()  # players attacked
        self._bonus_attacked: set[int] = set()  # players whose whole continent was attacked

    def observe(self, before, action, after) -> None:
        """Record one move: ``before`` is the state it was made in, ``after``
        the state it led to."""
        if not self._started:
            self._started = True
            self._turn_income = before.armies_to_place
        self.moves_seen += 1
        kind = type(action)
        if kind is Attack:
            self._attack(before, action, after)
        elif kind is EndAttack:
            self._respect(before)
        elif kind is TradeCards:
            # The armies to place, plus the +2 bonus placed straight away.
            self._turn_income += after.armies_to_place - before.armies_to_place
            self._turn_income += int(after.armies.sum() - before.armies.sum())
            self.pile_known.extend(int(c) for c in action.cards)  # to the bottom of the pile
        if after.turn != before.turn or (after.phase == "game_over" and before.phase != "game_over"):
            self._drawn(before, after)
            self._end_turn(before, after)

    def _drawn(self, before, after) -> None:
        """A card drawn at the end of a turn (the hand grew as the turn
        ended) comes off the top of the pile: one of the known cards if no
        unseen card is left above them. Only hand sizes are read."""
        p = before.current_player
        if before.phase == "fortify" and len(after.hands[p]) > len(before.hands[p]) and self.pile_known:
            pile = deck_size(before.rules) - sum(len(h) for h in before.hands)
            if pile <= len(self.pile_known):
                self.pile_known.pop(0)

    def _attack(self, before, action, after) -> None:
        a = before.current_player
        target = int(action.target)
        b = int(before.owners[target])
        if target not in self._targets:
            self._targets.add(target)
            self.attacks[a][b] += 1.0
            if self.quiet[a][b] >= TRUCE_TURNS:
                self.truces_broken[a][b] += 1.0
            self.quiet[a][b] = self.quiet[b][a] = 0
        self._attacked.add(b)
        owners = before.owners
        whole = all(owners[t] == b for t in CONTINENT_TERRITORIES[_CONTINENT_OF[target]])
        if whole:
            self._bonus_attacked.add(b)
            self.bonus_respect[a][b] = 0
        if after.owners[target] == a:  # captured
            self.taken[a][b] += 1.0
            if whole:
                self.bonuses_broken[a][b] += 1.0
                self.last_bonus_break[a][b] = before.round
                self.broken_this_turn.add(b)

    def _respect(self, state) -> None:
        """The player ending their attacks has left alone the bonus of every
        player whose whole continent they could have attacked with at least
        ``ABLE_CHANCE`` and didn't attack at all this turn."""
        a = state.current_player
        owners, armies, mode = state.owners.tolist(), state.armies.tolist(), state.rules.dice_mode
        respected = set()
        for members in CONTINENT_TERRITORIES:
            b = owners[members[0]]
            if b == a or b in respected or b in self._bonus_attacked or any(owners[t] != b for t in members):
                continue
            if any(
                owners[s] == a and armies[s] >= 2 and blitz_stats(armies[s] - 1, armies[t], mode)[0] >= ABLE_CHANCE
                for t in members
                for s in NEIGHBOURS[t]
            ):
                respected.add(b)
        for b in respected:
            self.bonus_respect[a][b] += 1

    def _end_turn(self, before, after) -> None:
        p = before.current_player
        self.income[p] = self._turn_income

        # Every player sharing a border with p whom p didn't attack this turn
        # has had one more quiet turn with p.
        owners = after.owners.tolist()
        neighbours = set()
        for x, y in BORDERS:
            ox, oy = owners[x], owners[y]
            if ox != oy:
                if ox == p:
                    neighbours.add(oy)
                elif oy == p:
                    neighbours.add(ox)
        for q in neighbours - self._attacked:
            self.quiet[p][q] += 1
            self.quiet[q][p] += 1

        leader = _leader(after, owners)
        if leader != self.leader:
            self.leader, self.leader_since = leader, after.round

        if after.round > before.round:
            self._fade(after.round - before.round)

        self._targets = set()
        self._attacked = set()
        self._bonus_attacked = set()
        self.broken_this_turn = set()
        self._turn_income = after.armies_to_place  # the next player's reinforcements

    def _fade(self, rounds: int) -> None:
        fast, slow = DECAY**rounds, GRUDGE_DECAY**rounds
        for row in self.attacks:
            row[:] = [x * fast for x in row]
        for table in (self.taken, self.truces_broken, self.bonuses_broken):
            for row in table:
                row[:] = [x * slow for x in row]

    def snapshot(self) -> dict:
        """Everything remembered, as plain data (for tests and debugging)."""
        return {
            "attacks": [list(r) for r in self.attacks],
            "taken": [list(r) for r in self.taken],
            "quiet": [list(r) for r in self.quiet],
            "truces_broken": [list(r) for r in self.truces_broken],
            "bonuses_broken": [list(r) for r in self.bonuses_broken],
            "last_bonus_break": [list(r) for r in self.last_bonus_break],
            "bonus_respect": [list(r) for r in self.bonus_respect],
            "broken_this_turn": sorted(self.broken_this_turn),
            "income": list(self.income),
            "leader": self.leader,
            "leader_since": self.leader_since,
            "pile_known": list(self.pile_known),
            "moves_seen": self.moves_seen,
        }
