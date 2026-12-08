"""The knockout planner: can I take every territory a player holds this turn?

Knocking a player out gives you all their cards, and if you then hold 5 or
more you must trade straight away, place the armies and carry on attacking
(CLAUDE.md section 4.3), which can set up the next knockout. So spotting a
knockout is worth a lot. ``Planner`` works one out for every opponent with
at most ``KO_MAX`` territories, from one stack or several:

- **Attacks.** Each step is a blitz with every troop that can go (all but
  one) from one of my territories next to one of theirs: a stack I hold now,
  or a territory the plan has just taken.
- **Moving in.** After a capture the plan moves in all the surviving troops
  (to attack on from the new territory), the fewest (to attack again from
  the old one), or about half (when both have targets left).
- **Chance and cost.** The plan's chance is the product of its steps' exact
  blitz win chances (bots/odds.py, Balanced Blitz by default), each step
  using the troops expected to survive the one before (rounded): an
  estimate, close when the odds are good. Its cost is the attacking troops
  it expects to lose, counting only steps it gets to.
- **Search.** Every order of the targets and every stack that can reach each
  one, best odds first, keeping the plan with the best chance (the lower
  cost on a tie). Steps worse than the best plan so far are skipped, since a
  plan's chance can't beat its first step's.

``opening(victim, source, target, attackers)`` is the chance of the best
plan that starts with a given attack: what HeuristicBot's knockout features
use (bots/features.py). ``best(victim, extra)`` may put ``extra`` armies on
one of my stacks first (armies still to place, or a trade's). ``after(plan)``
is the board once a plan has worked, to look for the next knockout.

Only the board is used, never anyone's cards. Python and numpy only, so it
runs in the browser.
"""

from __future__ import annotations

from typing import NamedTuple

from bots.odds import blitz_stats
from engine.map_classic import NEIGHBOURS, NUM_TERRITORIES

#: Opponents holding at most this many territories are planned for.
KO_MAX = 4

#: Chances this close count as equal (then the lower cost wins).
TIE = 1e-9

_NEIGHBOUR_SETS = tuple(frozenset(n) for n in NEIGHBOURS)


class Step(NamedTuple):
    """One attack of a plan: from ``source`` on ``target``, leaving
    ``source_after`` armies on the source and moving ``target_after`` in."""

    source: int
    target: int
    source_after: int
    target_after: int


class Plan(NamedTuple):
    """The best way found to knock out ``victim`` this turn: the chance it
    works, the attacking troops it expects to lose, and its attacks in
    order."""

    victim: int
    chance: float
    cost: float
    steps: tuple[Step, ...]


_DONE = (1.0, 0.0, ())
_NONE = (0.0, 0.0, ())


def _pool(stacks: dict, remaining: frozenset) -> tuple:
    """The stacks that matter for ``remaining``: 2 or more armies, next to
    one of them. Sorted, so it can be a dict key."""
    return tuple(sorted((t, a) for t, a in stacks.items() if a >= 2 and not remaining.isdisjoint(_NEIGHBOUR_SETS[t])))


def _move_ins(armies: int, survivors: float, source: int, target: int, rest: frozenset) -> list[tuple[int, int]]:
    """``(armies left on source, armies moved into target)`` to try after
    ``source``, holding ``armies``, takes ``target`` with all but one."""
    left = min(armies - 1, max(1, int(survivors + 0.5)))
    all_in = (1, left)
    if not rest:
        return [all_in]
    fewest = min(3, left)
    onward = not rest.isdisjoint(_NEIGHBOUR_SETS[target])
    back = left > fewest and not rest.isdisjoint(_NEIGHBOUR_SETS[source])
    options = []
    if onward:
        options.append(all_in)
    if back:
        options.append((1 + left - fewest, fewest))
        if onward:
            half = max(fewest, left // 2)
            if half not in (fewest, left):
                options.append((1 + left - half, half))
    return options or [all_in]


def _better(a: tuple, b: tuple) -> bool:
    """Is result ``a`` (chance, cost, ...) better than ``b``?"""
    return a[0] > b[0] + TIE or (a[0] >= b[0] - TIE and a[1] < b[1] - TIE)


class Planner:
    """Knockout plans for player ``me`` on a board given as lists of owners
    and armies by territory (see the module docstring). Results are kept, so
    make one per decision."""

    def __init__(self, owners: list, armies: list, me: int, mode: str) -> None:
        self.owners, self.armies, self.me, self.mode = owners, armies, me, mode
        held: dict[int, list[int]] = {}
        for t in range(NUM_TERRITORIES):
            held.setdefault(owners[t], []).append(t)
        self.held = held
        self._memo: dict = {}
        self._best: dict = {}
        self._opening: dict = {}

    def victims(self) -> list[int]:
        """Opponents with 1 to ``KO_MAX`` territories, lowest seat first."""
        return sorted(p for p, ts in self.held.items() if p != self.me and len(ts) <= KO_MAX)

    def _stacks(self, territories) -> dict:
        """My territories next to any of ``territories``, with their armies."""
        owners, armies, me = self.owners, self.armies, self.me
        return {s: armies[s] for t in territories for s in NEIGHBOURS[t] if owners[s] == me}

    def _search(self, remaining: frozenset, pool: tuple) -> tuple:
        """``(chance, cost, steps)`` of the best way to take every territory
        in ``remaining`` with the stacks in ``pool``."""
        if not remaining:
            return _DONE
        key = (remaining, pool)
        got = self._memo.get(key)
        if got is not None:
            return got
        stacks = dict(pool)
        armies, mode = self.armies, self.mode
        moves = []
        for x in remaining:
            defenders = armies[x]
            for s in NEIGHBOURS[x]:
                a = stacks.get(s, 0)
                if a >= 2:
                    win, lost, _, survivors = blitz_stats(a - 1, defenders, mode)
                    if win > 0:
                        moves.append((win, lost, survivors, s, x))
        moves.sort(key=lambda m: (-m[0], m[1], m[3], m[4]))
        best = _NONE
        for win, lost, survivors, s, x in moves:
            if win < best[0] - TIE:
                break  # a plan can't beat its first step's chance
            rest = remaining - {x}
            for s_after, x_after in _move_ins(stacks[s], survivors, s, x, rest):
                if rest:
                    new = dict(stacks)
                    new[s], new[x] = s_after, x_after
                    sub = self._search(rest, _pool(new, rest))
                else:
                    sub = _DONE
                chance = win * sub[0]
                if chance <= 0:
                    continue
                found = (chance, lost + win * sub[1], (Step(s, x, s_after, x_after),) + sub[2])
                if _better(found, best):
                    best = found
        self._memo[key] = best
        return best

    def best(self, victim: int, extra: int = 0) -> Plan | None:
        """The best plan to knock out ``victim`` this turn, with ``extra``
        armies placed first on whichever of my stacks helps most; None if
        there's no way (or they hold more than ``KO_MAX`` territories)."""
        key = (victim, extra)
        if key in self._best:
            return self._best[key]
        plan = None
        targets = self.held.get(victim, ())
        if victim != self.me and 1 <= len(targets) <= KO_MAX:
            remaining = frozenset(targets)
            base = self._stacks(targets)
            if extra > 0:
                found = _NONE
                for s in sorted(base):
                    stacks = dict(base)
                    stacks[s] += extra
                    got = self._search(remaining, _pool(stacks, remaining))
                    if _better(got, found):
                        found = got
            else:
                found = self._search(remaining, _pool(base, remaining))
            if found[0] > 0:
                plan = Plan(victim, *found)
        self._best[key] = plan
        return plan

    def opening(self, victim: int, source: int, target: int, attackers: int) -> tuple[float, float]:
        """``(chance, cost)`` of knocking ``victim`` out this turn if I start
        by blitzing ``target`` (theirs) from ``source`` with ``attackers``
        troops, then follow the best plan. ``(0, 0)`` if they hold more than
        ``KO_MAX`` territories."""
        key = (source, target, attackers)
        got = self._opening.get(key)
        if got is not None:
            return got
        targets = self.held.get(victim, ())
        got = (0.0, 0.0)
        if attackers >= 1 and 1 <= len(targets) <= KO_MAX:
            win, lost, _, survivors = blitz_stats(attackers, self.armies[target], self.mode)
            rest = frozenset(targets) - {target}
            if not rest:
                got = (win, lost)
            elif win > 0:
                stacks = self._stacks(rest)
                found = _NONE
                for s_after, x_after in _move_ins(attackers + 1, survivors, source, target, rest):
                    new = dict(stacks)
                    new[source], new[target] = s_after, x_after
                    sub = self._search(rest, _pool(new, rest))
                    if _better(sub, found):
                        found = sub
                got = (win * found[0], lost + win * found[1])
        self._opening[key] = got
        return got

    def after(self, plan: Plan) -> tuple[list, list]:
        """``(owners, armies)``: the board expected once ``plan`` has worked."""
        owners, armies = list(self.owners), list(self.armies)
        for step in plan.steps:
            owners[step.target] = self.me
            armies[step.source], armies[step.target] = step.source_after, step.target_after
        return owners, armies

    def next_knockout(self, plan: Plan, extra: int = 0) -> float:
        """The best chance of knocking out another player this turn once
        ``plan`` has worked, with ``extra`` armies (from the forced trade its
        cards bring) placed first: a knockout chain."""
        owners, armies = self.after(plan)
        then = Planner(owners, armies, self.me, self.mode)
        best = 0.0
        for d in then.victims():
            found = then.best(d, extra)
            if found is not None and found.chance > best:
                best = found.chance
        return best
