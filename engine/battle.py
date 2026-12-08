"""Dice: single rolls, exact one-round odds and blitz tables.

Follows CLAUDE.md sections 4.2, 4.5 and 4.7.

The dice rules
--------------
Each round the attacker rolls 1 to 3 dice and the defender 1 or 2. Both sets
are sorted from highest to lowest and compared in pairs. Ties go to the
defender. Each side loses one troop for each pair it loses.

What is in this module
----------------------
- ``roll_dice``: one round with true-random dice, for human players. Single
  rolls are always true random, whatever the game's dice mode.
- ``round_odds``: the exact chance of each result of one round, found by
  listing every possible roll.
- ``blitz_table``: the exact chance of every final result of a whole battle,
  fought until one side has no troops left, with true-random dice or with
  Balanced Blitz.
- ``blitz``: plays a whole battle with one random draw from that table.
- ``attacker_win_chance``: the attacker's chance of winning a battle,
  rounded to 12 decimal places so it's the same on every computer.

Balanced Blitz
--------------
Balanced Blitz is SMG Studio's method, from the dice code of their RISK:
Global Domination app (https://github.com/smgstudio/risk-dice), and we use it
with SMG's permission. This file is our own Python version, written from the
description in CLAUDE.md section 4.7. None of SMG's code is copied here.
Credit SMG wherever Balanced Blitz is used or shown.

Speed
-----
Each table is built the first time it is needed and then kept in memory, so
the same battle never has to be worked out twice. After that, a whole blitz
costs one random number and one lookup.
"""

from __future__ import annotations

import bisect
import itertools
import operator
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import numpy as np

DICE_MODES = ("balanced", "true_random")

# SMG's default settings for Balanced Blitz (CLAUDE.md section 4.7).
WIN_CHANCE_CUTOFF = 0.05
WIN_CHANCE_POWER = 1.3
OUTCOME_CUTOFF = 0.10
OUTCOME_POWER = 1.8

# The most tables to keep in memory at once. Each one is small (one number for
# each possible result) and the least recently used are dropped first, so
# memory stays bounded even if a game produces huge armies.
_CACHE_SIZE = 1 << 14

# How often (in lines) the exact table checks whether every battle has ended.
_CHECK_EVERY = 16


# ---------------------------------------------------------------------------
# One round of dice
# ---------------------------------------------------------------------------


class Roll(NamedTuple):
    """The result of one round. The dice are sorted from highest to lowest."""

    attacker_dice: tuple[int, ...]
    defender_dice: tuple[int, ...]
    attacker_losses: int
    defender_losses: int


def _check_dice(attacker_dice: int, defender_dice: int) -> None:
    if not 1 <= attacker_dice <= 3:
        raise ValueError(f"the attacker rolls 1 to 3 dice, not {attacker_dice}")
    if not 1 <= defender_dice <= 2:
        raise ValueError(f"the defender rolls 1 or 2 dice, not {defender_dice}")


def _compare(attacker: tuple[int, ...], defender: tuple[int, ...]) -> tuple[int, int]:
    """Return (attacker losses, defender losses) for dice sorted high to low."""
    attacker_losses = defender_losses = 0
    for a, d in zip(attacker, defender):
        if a > d:
            defender_losses += 1
        else:  # ties go to the defender
            attacker_losses += 1
    return attacker_losses, defender_losses


def roll_dice(attacker_dice: int, defender_dice: int, rng: np.random.Generator) -> Roll:
    """Roll one round of true-random dice.

    ``attacker_dice`` is 1 to 3 and ``defender_dice`` is 1 or 2. The caller
    decides how many dice each side rolls (section 4.2): at most
    ``min(3, armies - 1)`` for the attacker and ``min(2, armies)`` for the
    defender.
    """
    _check_dice(attacker_dice, defender_dice)
    values = rng.integers(1, 7, size=attacker_dice + defender_dice)
    attacker = tuple(sorted((int(v) for v in values[:attacker_dice]), reverse=True))
    defender = tuple(sorted((int(v) for v in values[attacker_dice:]), reverse=True))
    return Roll(attacker, defender, *_compare(attacker, defender))


def round_odds(attacker_dice: int, defender_dice: int) -> dict[tuple[int, int], Fraction]:
    """Exact chance of each result of one round, by listing every possible roll.

    Returns ``{(attacker losses, defender losses): probability}``, with each
    probability as an exact fraction. It uses the same comparison as
    ``roll_dice``, so the tests of these odds also test the real rule.
    """
    _check_dice(attacker_dice, defender_dice)
    counts: dict[tuple[int, int], int] = {}
    for roll in itertools.product(range(1, 7), repeat=attacker_dice + defender_dice):
        attacker = tuple(sorted(roll[:attacker_dice], reverse=True))
        defender = tuple(sorted(roll[attacker_dice:], reverse=True))
        result = _compare(attacker, defender)
        counts[result] = counts.get(result, 0) + 1
    total = 6 ** (attacker_dice + defender_dice)
    return {result: Fraction(n, total) for result, n in sorted(counts.items())}


# The one-round odds as plain numbers, for building blitz tables:
# (attacker dice, defender dice) -> ((attacker losses, defender losses, chance), ...)
_ROUND = {
    (na, nd): tuple((al, dl, float(p)) for (al, dl), p in round_odds(na, nd).items())
    for na in (1, 2, 3)
    for nd in (1, 2)
}
_ODDS_3V2 = round_odds(3, 2)
_P_DEFENDER_LOSES_2 = float(_ODDS_3V2[0, 2])
_P_ONE_EACH = float(_ODDS_3V2[1, 1])
_P_ATTACKER_LOSES_2 = float(_ODDS_3V2[2, 0])


# ---------------------------------------------------------------------------
# Blitz tables
# ---------------------------------------------------------------------------


def _true_random_table(attackers: int, defenders: int, stop_early: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Exact chance of every final result with true-random dice (section 4.7, step 0).

    Returns ``(att_win, def_win)``: ``att_win[i]`` is the chance the attacker
    wins having lost ``i`` troops, and ``def_win[j]`` the chance the defender
    wins having lost ``j`` troops.

    How it works: follow the battle round by round and keep track of the
    chance of passing through each state (``a`` attackers and ``d``
    defenders left). Every round removes 1 or 2 troops in total, so states
    are handled in order of ``s = a + d``, from the start down to 1. A state
    on line ``s`` only passes its chance on to lines ``s - 1`` and
    ``s - 2``, so only three lines need to be held in memory at once. That
    keeps even battles of thousands of troops cheap.

    In a lopsided battle (3,700 troops against 5, say) the chance of the
    longest ways it could go becomes so small that it rounds to exactly 0
    after a few hundred rounds, and from then on every line is empty. With
    ``stop_early`` (the default) the loop stops there, checking every
    ``_CHECK_EVERY`` lines, instead of copying zeros all the way down to
    line 1. The table comes out exactly the same, bit for bit
    (tests/test_battle.py), in about a third of the time.
    """
    A, D = attackers, defenders
    att_win = np.zeros(A)
    def_win = np.zeros(D)
    # lines[s % 3][a] = chance of passing through a attackers and s - a defenders.
    lines = [np.zeros(A + 1) for _ in range(3)]
    lines[(A + D) % 3][A] = 1.0

    for s in range(A + D, 0, -1):
        line = lines[s % 3]

        # Battles that end on this line.
        if s <= A:
            att_win[A - s] = line[s]  # s attackers left, no defenders
        if s <= D:
            def_win[D - s] = line[0]  # no attackers left, s defenders

        # Battles still going: a attackers and d = s - a defenders, both >= 1.
        lo, hi = max(1, s - D), min(A, s - 1)

        # Most states roll 3 dice against 2 (a >= 3 and d >= 2). These sit
        # next to each other on the line, so they are handled all at once.
        # Every 3 v 2 round removes exactly 2 troops, landing on line s - 2.
        b_lo, b_hi = max(3, lo), min(hi, s - 2)
        if b_lo <= b_hi:
            chance = line[b_lo : b_hi + 1]
            target = lines[(s - 2) % 3]
            target[b_lo : b_hi + 1] += _P_DEFENDER_LOSES_2 * chance
            target[b_lo - 1 : b_hi] += _P_ONE_EACH * chance
            target[b_lo - 2 : b_hi - 1] += _P_ATTACKER_LOSES_2 * chance

        # The few states that roll fewer dice: a = 1, a = 2 or d = 1.
        edges = [a for a in (1, 2) if lo <= a <= hi]
        if 3 <= s - 1 <= hi:
            edges.append(s - 1)
        for a in edges:
            chance = line[a]
            if chance:
                for al, dl, p in _ROUND[min(3, a), min(2, s - a)]:
                    lines[(s - al - dl) % 3][a - al] += p * chance

        line[:] = 0.0  # this array is reused for line s - 3

        # Only lines s - 1 and s - 2 can still hold any chance. If both are
        # empty, every battle has ended and the rest would only copy zeros.
        if stop_early and s % _CHECK_EVERY == 0 and not (lines[(s - 1) % 3].any() or lines[(s - 2) % 3].any()):
            break

    return att_win, def_win


def _rescale(x: np.ndarray, target: float) -> np.ndarray:
    """Rescale ``x`` to sum to ``target``, as SMG does it (section 4.7)."""
    if target == 0:
        return np.zeros_like(x)
    total = x.sum()
    if total == 0:
        return np.full_like(x, target / len(x))
    return x * (target / total)


def _cut_from_start(line: np.ndarray, amount: float) -> None:
    """Remove ``amount`` of probability from the start of ``line``, in place.

    Results are set to 0 working inwards until the running total reaches
    ``amount``, and the last one is reduced by just enough that exactly
    ``amount`` has gone.
    """
    running = np.cumsum(line)
    k = min(int(np.searchsorted(running, amount)), len(line) - 1)
    line[:k] = 0.0
    line[k] = max(running[k] - amount, 0.0)


def _balanced_table(att_win: np.ndarray, def_win: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn a true-random table into a Balanced Blitz table (section 4.7).

    Balanced Blitz is SMG Studio's method, from the RISK: Global Domination
    dice code (https://github.com/smgstudio/risk-dice), used with SMG's
    permission. This is our own version of it. The four adjustments are
    applied in order, with SMG's default settings.
    """
    A = len(att_win)
    att, dfn = att_win.copy(), def_win.copy()

    # 1. Win-chance cutoff: a side with 5% or less never wins.
    if att.sum() <= WIN_CHANCE_CUTOFF:
        att[:] = 0.0
        dfn = _rescale(dfn, 1.0)
    elif dfn.sum() <= WIN_CHANCE_CUTOFF:
        dfn[:] = 0.0
        att = _rescale(att, 1.0)

    # 2. Win-chance power: the favourite becomes more of a favourite.
    w = att.sum() ** WIN_CHANCE_POWER
    l = dfn.sum() ** WIN_CHANCE_POWER
    att = _rescale(att, w / (w + l))
    dfn = _rescale(dfn, l / (w + l))

    # 3. Outcome cutoff: lay every result on one line, from best for the
    # attacker to best for the defender, and remove 10% from each end. Then
    # scale the whole line back up to 1, so each side keeps its share of
    # what is left.
    line = np.concatenate([att, dfn[::-1]])
    _cut_from_start(line, OUTCOME_CUTOFF)
    _cut_from_start(line[::-1], OUTCOME_CUTOFF)
    line = _rescale(line, 1.0)
    att, dfn = line[:A], line[A:][::-1]

    # 4. Outcome power: likely results become more likely. Each side is scaled
    # back to its own total, so this step doesn't change the win chance.
    att = _rescale(att**OUTCOME_POWER, att.sum())
    dfn = _rescale(dfn**OUTCOME_POWER, dfn.sum())
    return att, dfn


@lru_cache(maxsize=_CACHE_SIZE)
def _cached_table(attackers: int, defenders: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    A, D = operator.index(attackers), operator.index(defenders)
    if A < 1 or D < 1:
        raise ValueError(f"a battle needs at least 1 troop on each side, not {A} v {D}")
    if mode == "true_random":
        att, dfn = _true_random_table(A, D)
    elif mode == "balanced":
        att, dfn = _balanced_table(*_cached_table(A, D, "true_random"))
    else:
        raise ValueError(f"dice mode must be one of {DICE_MODES}, not {mode!r}")
    att, dfn = np.ascontiguousarray(att), np.ascontiguousarray(dfn)
    # These arrays are shared by everyone who asks, so nobody may change them.
    att.flags.writeable = False
    dfn.flags.writeable = False
    return att, dfn


def blitz_table(attackers: int, defenders: int, mode: str = "balanced") -> tuple[np.ndarray, np.ndarray]:
    """Exact chance of every final result of a blitz.

    ``attackers`` is the number of attacking troops that take part: the
    territory's armies minus the one that stays behind, or fewer when the
    player sets a stop limit. ``defenders`` is the defending territory's
    armies. ``mode`` is ``"balanced"`` (Balanced Blitz, SMG Studio's method,
    used with permission) or ``"true_random"``.

    Returns ``(att_win, def_win)``, two read-only arrays:

    - ``att_win[i]``: the attacker wins having lost ``i`` troops (``i`` from
      0 to ``attackers - 1``).
    - ``def_win[j]``: the defender wins having lost ``j`` troops (``j`` from
      0 to ``defenders - 1``).

    Together they sum to 1.
    """
    return _cached_table(attackers, defenders, mode)


#: Win chances for players and bots are rounded to this many decimal places.
DECIMALS = 12


@lru_cache(maxsize=_CACHE_SIZE)
def attacker_win_chance(attackers: int, defenders: int, mode: str = "balanced") -> float:
    """The attacker's chance of winning a blitz (see ``blitz_table``),
    rounded to ``DECIMALS`` (12) decimal places. Kept in memory like the
    tables, as bots ask for the same battles again and again.

    The tables are built with numpy sums and powers, whose last binary digit
    can differ between computers (a Mac, Linux, the browser), so a sure win
    can come out as 1.0 on one and 0.9999999999999999 on another. Rounding
    makes certain wins and losses exactly 1.0 and 0.0 everywhere, so bots
    that compare win chances decide the same way on every computer. The
    tables that ``blitz`` draws from are not rounded.
    """
    return round(float(_cached_table(attackers, defenders, mode)[0].sum()), DECIMALS)


@lru_cache(maxsize=_CACHE_SIZE)
def _running_totals(attackers: int, defenders: int, mode: str) -> list[float]:
    att, dfn = _cached_table(attackers, defenders, mode)
    return np.cumsum(np.concatenate([att, dfn])).tolist()


def blitz(attackers: int, defenders: int, rng: np.random.Generator, mode: str = "balanced") -> tuple[int, int]:
    """Play a whole blitz with one random draw.

    Arguments are as for ``blitz_table``. Returns ``(attacker losses,
    defender losses)``. Exactly one side is wiped out: either the defender
    loses all ``defenders`` (the attacker captures the territory) or the
    attacker loses all ``attackers``.

    After a capture, the last roll used ``min(3, attackers left)`` dice,
    because the roll that captures a territory never costs the attacker a
    troop. So the fewest troops that may move in is ``min(3, attackers
    left)`` (section 4.2).
    """
    running = _running_totals(attackers, defenders, mode)
    # bisect_right never picks a result with zero chance, and scaling by the
    # last running total guards against rounding leaving it just under 1.
    k = bisect.bisect_right(running, rng.random() * running[-1])
    A, D = int(attackers), int(defenders)
    if k < A:
        return k, D  # the attacker won, having lost k troops
    return A, k - A  # the defender won, having lost k - A troops
