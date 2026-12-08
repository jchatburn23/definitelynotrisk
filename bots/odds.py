"""Battle odds for the bots: the exact blitz tables, with big stacks rounded.

Bots ask about many battles that never happen: what if I attacked there,
what if the enemy's stack attacked here after this fortify. Each answer
comes from the exact blitz table in engine/battle.py (Balanced Blitz by
default: SMG Studio's method, used with permission). Building one takes
a step for every troop in the battle: about 10 ms for 1,000 against 1,000,
27 ms for 2,000 against 2,000. In a long stalemate the stacks grow and
change every turn, so nearly every question needs a new table: in one game
past round 120, with stacks of 2,000 to 5,000, the bots spent 97% of their
time building them.

So bots look up the odds for a stack of 256 or more as if it were rounded
to a coarse grid (``odds_size``): to a multiple of 4 from 256 to 511, of 8
from 512 to 1,023, of 16 from 1,024 to 2,047, and so on, so never more
than 0.8% away from the real size. Nearby sizes then share one table. Each
side is rounded on its own. Below 256 every size is exact, so games without
big stacks are unchanged.

Only bots use this. Every real battle is decided by the exact table for
the real numbers (``battle.blitz``), and the game page shows the exact win
chance. Python and numpy only, so it can run in the browser.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from engine.battle import DECIMALS, attacker_win_chance, blitz_table

#: Stacks this big or bigger are rounded for the bots' odds.
BIG_STACK = 256


def odds_size(troops: int) -> int:
    """The stack size the bots look up odds for: ``troops`` itself below
    ``BIG_STACK``, otherwise rounded to the nearest multiple of a power of
    two that grows with the stack (4 from 256 to 511, 8 from 512 to 1,023,
    and so on; ties round up). Never more than 0.8% (1/128) away."""
    troops = int(troops)
    if troops < BIG_STACK:
        return troops
    step = 1 << (troops.bit_length() - 7)
    return (troops + step // 2) // step * step


def win_chance(attackers: int, defenders: int, mode: str) -> float:
    """The attacker's blitz win chance (``battle.attacker_win_chance``,
    rounded to 12 decimal places), with big stacks rounded (``odds_size``).
    """
    return attacker_win_chance(odds_size(attackers), odds_size(defenders), mode)


@lru_cache(maxsize=1 << 16)
def _exact_stats(attackers: int, defenders: int, mode: str) -> tuple[float, float, float, float]:
    att, dfn = blitz_table(attackers, defenders, mode)
    win = float(att.sum())
    lose = float(dfn.sum())
    lost_if_win = float(att @ np.arange(len(att)))  # sum of i x P(win, losing i)
    attacker_losses = lost_if_win + attackers * lose
    defender_losses = defenders * win + float(dfn @ np.arange(len(dfn)))
    survivors = attackers - lost_if_win / win if win > 0 else 0.0
    return (
        round(win, DECIMALS),
        round(attacker_losses, DECIMALS),
        round(defender_losses, DECIMALS),
        round(survivors, DECIMALS),
    )


@lru_cache(maxsize=1 << 16)
def blitz_stats(attackers: int, defenders: int, mode: str) -> tuple[float, float, float, float]:
    """The expected result of a blitz, from the exact table.

    Returns ``(win chance, expected attacker losses, expected defender
    losses, expected attacking troops left if the attacker wins)``, each
    rounded to 12 decimal places (``battle.DECIMALS``), so a sure win is
    exactly 1.0 on every computer (see ``battle.attacker_win_chance``).

    Big stacks are rounded (``odds_size``). Then the troop counts are scaled
    back to the real stacks: losses and survivors in proportion to the real
    attackers, kills to the real defenders. Below 256 troops on each side
    everything is exact.
    """
    a, d = odds_size(attackers), odds_size(defenders)
    stats = _exact_stats(a, d, mode)
    if a == attackers and d == defenders:
        return stats
    win, lost, killed, survivors = stats
    sa, sd = attackers / a, defenders / d
    return (win, round(lost * sa, DECIMALS), round(killed * sd, DECIMALS), round(survivors * sa, DECIMALS))
