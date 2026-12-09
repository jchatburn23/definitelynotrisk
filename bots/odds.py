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

**A precomputed table** (M5 step 2). Even below 256, every new pair of
stack sizes costs a table: about 0.7 ms for 100 against 100, and a game
between six champions asked for 6,000 to 19,000 new pairs, 80-95% of its
time. ``load_table`` reads a file of what the bots need (win chance,
expected losses on each side, expected survivors) for every pair of sizes
on the grid up to ``TABLE_MAX`` (4,064; ``scripts/build_odds.py`` writes it
to ``runs/odds/``, once, in about 6 minutes on 6 workers). It's only a
cache: it holds exactly the numbers ``blitz_stats`` would work out (the same
code makes them, ``_stats_from_table``), so a bot decides the same with or
without it, and pairs it doesn't cover are worked out as before. The browser
doesn't load it. Training and the evaluation scripts load it when it's
there (eval/tournament.py's ``play_all``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from engine.battle import DECIMALS, blitz_table

#: Stacks this big or bigger are rounded for the bots' odds.
BIG_STACK = 256

#: Grid sizes from BIG_STACK on: 64 for each doubling of the stack.
PER_OCTAVE = 64

#: The biggest stack size a precomputed table covers by default (the last
#: grid size below 4,096).
TABLE_MAX = 4064

#: The precomputed tables' file format (``save_table``, ``load_table``).
TABLE_FORMAT = "definitelynotrisk blitz stats"
TABLE_VERSION = 1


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


def grid_sizes(largest: int = TABLE_MAX) -> list[int]:
    """Every size ``odds_size`` can give, from 1 up to ``largest``, in order."""
    sizes = list(range(1, min(largest, BIG_STACK - 1) + 1))
    s = BIG_STACK
    while s <= largest:
        sizes.append(s)
        s += 1 << (s.bit_length() - 7)
    return sizes


def grid_index(size: int) -> int:
    """Where ``size``, a value ``odds_size`` gives, sits in ``grid_sizes()``."""
    if size < BIG_STACK:
        return size - 1
    b = size.bit_length()
    octave = b - BIG_STACK.bit_length()
    return BIG_STACK - 1 + PER_OCTAVE * octave + (size - (1 << (b - 1))) // (1 << (b - 7))


def win_chance(attackers: int, defenders: int, mode: str) -> float:
    """The attacker's blitz win chance (as ``battle.attacker_win_chance``,
    rounded to 12 decimal places), with big stacks rounded (``odds_size``).
    """
    return _exact_stats(odds_size(attackers), odds_size(defenders), mode)[0]


# ---- The precomputed table -------------------------------------------------------------

#: Loaded tables by dice mode: (grid length n, the stats as an n x n x 4
#: array indexed by ``grid_index``, the grid sizes).
_TABLES: dict[str, tuple] = {}


def _stats_from_table(att: np.ndarray, dfn: np.ndarray, attackers: int, defenders: int) -> tuple[float, float, float, float]:
    """``(win, attacker losses, defender losses, survivors)`` from an exact
    blitz table, rounded to ``DECIMALS``: what ``blitz_stats`` gives and the
    precomputed table holds (one piece of code for both)."""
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


def compute_row(attackers: int, sizes, mode: str) -> np.ndarray:
    """The stats of ``attackers`` against every defender size in ``sizes``,
    as an array of shape (len(sizes), 4), built without filling the
    battle module's caches (for ``scripts/build_odds.py``)."""
    from engine.battle import _balanced_table, _true_random_table

    row = np.empty((len(sizes), 4))
    for j, d in enumerate(sizes):
        att, dfn = _true_random_table(attackers, d)
        att, dfn = np.ascontiguousarray(att), np.ascontiguousarray(dfn)
        if mode == "balanced":
            att, dfn = (np.ascontiguousarray(x) for x in _balanced_table(att, dfn))
        elif mode != "true_random":
            raise ValueError(f"unknown dice mode {mode!r}")
        row[j] = _stats_from_table(att, dfn, attackers, d)
    return row


def save_table(path, mode: str, stats: np.ndarray, largest: int) -> None:
    """Write a precomputed table: ``stats[i, j]`` is ``_stats_from_table``
    for grid sizes ``i`` (attackers) and ``j`` (defenders)."""
    n = len(grid_sizes(largest))
    if stats.shape != (n, n, 4):
        raise ValueError(f"stats must have shape {(n, n, 4)}, not {stats.shape}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        format=np.array(TABLE_FORMAT),
        version=np.array(TABLE_VERSION),
        mode=np.array(mode),
        largest=np.array(largest),
        decimals=np.array(DECIMALS),
        stats=stats,
    )


def load_table(path) -> str:
    """Use the precomputed table in ``path`` from now on, in this process,
    and return its dice mode. Raises ValueError if it isn't one."""
    with np.load(path) as data:
        if str(data["format"]) != TABLE_FORMAT or int(data["version"]) != TABLE_VERSION:
            raise ValueError(f"{path} isn't a blitz stats table, version {TABLE_VERSION}")
        if int(data["decimals"]) != DECIMALS:
            raise ValueError(f"{path} was made with {int(data['decimals'])} decimal places, not {DECIMALS}")
        mode, largest = str(data["mode"]), int(data["largest"])
        stats = np.ascontiguousarray(data["stats"], dtype=float)
    n = len(grid_sizes(largest))
    if stats.shape != (n, n, 4):
        raise ValueError(f"{path} holds a table of shape {stats.shape}, not {(n, n, 4)}")
    stats.flags.writeable = False
    _TABLES[mode] = (n, stats, grid_sizes(largest))
    _clear_caches()
    return mode


def unload_tables() -> None:
    """Stop using any precomputed table (for tests)."""
    _TABLES.clear()
    _clear_caches()


def _clear_caches() -> None:
    _exact_stats.cache_clear()
    blitz_stats.cache_clear()


def table_loaded(mode: str) -> bool:
    """Is a precomputed table in use for ``mode``?"""
    return mode in _TABLES


@lru_cache(maxsize=1 << 16)
def _exact_stats(attackers: int, defenders: int, mode: str) -> tuple[float, float, float, float]:
    """``_stats_from_table`` for the exact table of ``attackers`` against
    ``defenders``: from the precomputed table if both are sizes on its grid,
    else worked out."""
    table = _TABLES.get(mode)
    if table is not None:
        n, _, sizes = table
        i, j = grid_index(attackers), grid_index(defenders)
        if 0 <= i < n and 0 <= j < n and sizes[i] == attackers and sizes[j] == defenders:
            win, lost, killed, survivors = table[1][i, j].tolist()
            return win, lost, killed, survivors
    att, dfn = blitz_table(attackers, defenders, mode)
    return _stats_from_table(att, dfn, attackers, defenders)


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
