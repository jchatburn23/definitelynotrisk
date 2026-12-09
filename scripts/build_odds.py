"""Precompute the bots' battle odds into runs/odds/<mode>.npz (M5 step 2).

Bots weigh up many battles that never happen, and every new pair of stack
sizes used to cost an exact blitz table (bots/odds.py): 80-95% of the time
in games between six champions. This works out, once, what the bots need
(win chance, expected losses on each side and expected survivors) for every
pair of sizes on the bots' grid up to ``TABLE_MAX`` (4,064 troops), and
saves it. Training and the evaluation scripts load it when it's there
(``bots.odds.load_table``, from eval/tournament.py's ``play_all``).

It's only a cache: the numbers come from the same code ``blitz_stats`` uses
(``_stats_from_table``), so a bot decides exactly the same with or without
the file; tests/test_odds.py checks a sample. The browser never loads it.

It takes about 33 CPU minutes, so about 6 minutes on 6 worker processes
(at most 6 on my Mac, CLAUDE.md section 9). Run it from the project folder:

    python scripts/build_odds.py
    python scripts/build_odds.py --mode true_random --largest 1016
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bots.odds import TABLE_MAX, compute_row, grid_sizes, save_table  # noqa: E402

#: Where the tables go, one file per dice mode.
ODDS_DIR = ROOT / "runs" / "odds"


def table_path(mode: str = "balanced") -> Path:
    """The precomputed table's file for ``mode``."""
    return ODDS_DIR / f"{mode}.npz"


def _row(job):
    i, attackers, sizes, mode = job
    return i, compute_row(attackers, sizes, mode)


def build(mode: str = "balanced", largest: int = TABLE_MAX, workers: int = 6, path=None, quiet: bool = False) -> Path:
    """Work out the table and save it; returns where."""
    sizes = grid_sizes(largest)
    n = len(sizes)
    stats = np.empty((n, n, 4))
    # Biggest rows first, so no worker is left with a slow one at the end.
    jobs = [(i, sizes[i], sizes, mode) for i in reversed(range(n))]
    start = time.perf_counter()
    done = 0
    if workers <= 1:
        results = map(_row, jobs)
        pool = None
    else:
        pool = multiprocessing.Pool(workers)
        results = pool.imap_unordered(_row, jobs, chunksize=1)
    try:
        for i, row in results:
            stats[i] = row
            done += 1
            if not quiet and done % 50 == 0:
                print(f"  {done}/{n} rows, {time.perf_counter() - start:.0f} s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    path = Path(path) if path is not None else table_path(mode)
    save_table(path, mode, stats, largest)
    if not quiet:
        print(f"{n} x {n} pairs ({mode}, sizes up to {largest}) in {time.perf_counter() - start:.0f} s: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", default="balanced", choices=("balanced", "true_random"))
    parser.add_argument("--largest", type=int, default=TABLE_MAX, help=f"the biggest stack covered (default {TABLE_MAX})")
    parser.add_argument("--workers", type=int, default=6, help="processes (default 6)")
    args = parser.parse_args()
    build(args.mode, args.largest, args.workers)


if __name__ == "__main__":
    main()
