"""One-vs-field tournaments for 6-player FFA (CLAUDE.md section 7).

A *candidate* bot plays against five copies of a *field* bot. For every seed
the candidate plays one game from each of the six seats, so luck of the deal
and of the turn order evens out. Games are shared out over every CPU core.

**Seeding.** Game (seed, seat) is the game for ``seed`` with the candidate in
``seat``:

- The engine's rng (setup and dice) is ``default_rng(seed)``, so all six
  games of a seed start from the same deal and turn order.
- The bots' rngs come from ``SeedSequence(seed).spawn(36)``: in the game with
  the candidate in seat ``r``, the bot in seat ``p`` gets child ``6r + p``.

None of this depends on which bots play, so every candidate meets the same
deals and the field bots start from the same rngs whatever the candidate.
Children 0 to 5 are the bots' rngs in ``scripts/random_games.py``, so with a
RandomBot candidate in seat 0 against RandomBots, game (seed, 0) is exactly
game ``seed`` there.

**What it reports.** Games, the candidate's wins and win rate with a 95%
Wilson confidence interval, draws (games that reach ``max_rounds``), its
average finishing position (1 is first, 6 last; section 4.4) with a 95%
confidence interval, and average rounds. Chance in 6-player FFA is a 16.7%
win rate and an average position of 3.5. Results go to
``runs/tournament-<name>.json``, every game included.

Run it from the project folder:

    python eval/tournament.py --candidate greedy --field random --seeds 500
    python eval/tournament.py --candidate random --field greedy --seeds 100 --workers 1

Bots: ``random`` (RandomBot), ``greedy`` (GreedyBot) and ``heuristic``
(HeuristicBot with its hand-set ``DEFAULT`` weights). Games are played with
``engine.game.play_game``, so bots that remember (``observe``) see every move.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import multiprocessing
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so `engine` and `bots` import when run as a script

import numpy as np  # noqa: E402

from bots.greedy_bot import GreedyBot  # noqa: E402
from bots.heuristic_bot import default_bot  # noqa: E402
from bots.random_bot import RandomBot  # noqa: E402
from engine.game import finishing_order, play_game, winner  # noqa: E402
from engine.rules import RuleSet  # noqa: E402

#: Bots by name: (makes one from an rng, its name in reports).
BOTS = {
    "random": (RandomBot, "RandomBot"),
    "greedy": (GreedyBot, "GreedyBot"),
    "heuristic": (default_bot, "HeuristicBot"),
}

#: z for a two-sided 95% confidence interval.
Z95 = 1.959963984540054


# ---- Confidence intervals ------------------------------------------------------------


def wilson_interval(wins: int, games: int, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval for a win rate of ``wins`` out of ``games``.

    Unlike the plain "p ± 1.96 standard errors", it stays inside 0 to 1 and
    works for win rates near 0 or 1 and for small samples.
    """
    if games <= 0:
        raise ValueError("a confidence interval needs at least one game")
    if not 0 <= wins <= games:
        raise ValueError(f"wins must be 0 to {games}, not {wins}")
    p = wins / games
    z2 = z * z
    centre = (p + z2 / (2 * games)) / (1 + z2 / games)
    half = z * math.sqrt(p * (1 - p) / games + z2 / (4 * games * games)) / (1 + z2 / games)
    return max(0.0, centre - half), min(1.0, centre + half)


def mean_interval(values, z: float = Z95) -> tuple[float, float, float]:
    """``(mean, low, high)``: the mean and its 95% confidence interval,
    mean ± z standard errors (fine for the hundreds of games we play)."""
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        raise ValueError("a confidence interval needs at least one value")
    mean = float(x.mean())
    if len(x) == 1:
        return mean, mean, mean
    half = z * float(x.std(ddof=1)) / math.sqrt(len(x))
    return mean, mean - half, mean + half


# ---- Playing ----------------------------------------------------------------------------


def make_players(candidate: str, field: str, seed: int, seat: int, num_players: int = 6) -> list:
    """The bots for game (seed, seat): the candidate in ``seat``, the field
    everywhere else, each with its rng from the module docstring's scheme."""
    children = np.random.SeedSequence(seed).spawn(num_players * num_players)
    return [
        BOTS[candidate if p == seat else field][0](np.random.default_rng(children[num_players * seat + p]))
        for p in range(num_players)
    ]


def play_one(job: tuple) -> dict:
    """Play game (seed, seat) and say how the candidate did."""
    candidate, field, seed, seat, rules = job
    start = time.perf_counter()
    players = make_players(candidate, field, seed, seat, rules.num_players)
    state, moves = play_game(rules, players, np.random.default_rng(seed))
    champion = winner(state)
    return {
        "seed": seed,
        "seat": seat,
        "turn_position": state.turn_order.index(seat) + 1,  # 1 plays first
        "winner": champion,
        "won": champion == seat,
        "draw": champion is None,
        "position": finishing_order(state).index(seat) + 1,  # 1 is first
        "rounds": state.round,
        "moves": moves,
        "seconds": time.perf_counter() - start,
    }


def run_tournament(candidate: str, field: str, seeds, rules: RuleSet | None = None, workers: int | None = None) -> dict:
    """Play every (seed, seat) game and return the summary (see ``summarise``).

    ``seeds`` is a list of game seeds; each one gives ``num_players`` games.
    ``workers`` is the number of processes (default: every core); 1 plays in
    this process. The results don't depend on it.
    """
    for name in (candidate, field):
        if name not in BOTS:
            raise ValueError(f"unknown bot {name!r} (known: {', '.join(BOTS)})")
    rules = RuleSet() if rules is None else rules
    seeds = [int(s) for s in seeds]
    jobs = [(candidate, field, seed, seat, rules) for seed in seeds for seat in range(rules.num_players)]
    workers = os.cpu_count() if workers is None else workers
    start = time.perf_counter()
    if workers == 1:
        games = [play_one(job) for job in jobs]
    else:
        with multiprocessing.Pool(workers) as pool:
            games = list(pool.imap_unordered(play_one, jobs, chunksize=max(1, min(20, len(jobs) // (4 * workers)))))
    seconds = time.perf_counter() - start
    games.sort(key=lambda g: (g["seed"], g["seat"]))
    return summarise(candidate, field, rules, seeds, games, seconds, workers)


def summarise(candidate: str, field: str, rules: RuleSet, seeds: list, games: list, seconds: float, workers: int) -> dict:
    """Everything the tournament found, as a JSON-ready dict."""
    n = len(games)
    num_players = rules.num_players
    wins = sum(g["won"] for g in games)
    draws = sum(g["draw"] for g in games)
    low, high = wilson_interval(wins, n)
    position, pos_low, pos_high = mean_interval([g["position"] for g in games])

    def split(key, values):
        """Games and wins for each value of ``key``, e.g. each seat."""
        return [
            {key: v, "games": sum(g[key] == v for g in games), "wins": sum(g["won"] for g in games if g[key] == v)}
            for v in values
        ]

    return {
        "candidate": candidate,
        "field": field,
        "matchup": f"{BOTS[candidate][1]} v {num_players - 1} {BOTS[field][1]}s",
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rules": dataclasses.asdict(rules),
        "seeds": {"first": min(seeds), "last": max(seeds), "count": len(seeds)} if seeds else None,
        "games": n,
        "wins": wins,
        "win_rate": wins / n,
        "win_rate_ci95": [low, high],
        "chance_win_rate": 1 / num_players,
        "draws": draws,
        "draw_rate": draws / n,
        "average_position": position,
        "average_position_ci95": [pos_low, pos_high],
        "chance_average_position": (num_players + 1) / 2,
        "average_rounds": float(np.mean([g["rounds"] for g in games])),
        "average_moves": float(np.mean([g["moves"] for g in games])),
        "by_seat": split("seat", range(num_players)),
        "by_turn_position": split("turn_position", range(1, num_players + 1)),
        "seconds": seconds,
        "workers": workers,
        "games_per_second": n / seconds if seconds > 0 else None,
        "game_seconds_total": sum(g["seconds"] for g in games),
        "machine": {
            "cpus": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "results": games,
    }


def report(s: dict) -> str:
    """The summary as a few readable lines."""
    lo, hi = s["win_rate_ci95"]
    plo, phi = s["average_position_ci95"]
    seeds = s["seeds"]
    return "\n".join(
        [
            f"{s['matchup']}: {s['games']:,} games ({seeds['count']:,} seeds x {s['games'] // seeds['count']} seats)",
            f"  Wins               {s['wins']:,}: {s['win_rate']:.1%} (95% CI {lo:.1%} to {hi:.1%}; chance {s['chance_win_rate']:.1%})",
            f"  Draws              {s['draws']:,} ({s['draw_rate']:.1%})",
            f"  Finishing position {s['average_position']:.2f} (95% CI {plo:.2f} to {phi:.2f}; chance {s['chance_average_position']:.1f})",
            f"  Rounds             {s['average_rounds']:.1f} on average",
            f"  Speed              {s['games_per_second']:.1f} games/s on {s['workers']} "
            f"{'core' if s['workers'] == 1 else 'cores'} ({s['seconds']:.1f} s)",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, choices=BOTS, help="the bot being tested")
    parser.add_argument("--field", required=True, choices=BOTS, help="the bot filling the other five seats")
    parser.add_argument("--seeds", type=int, default=500, help="how many seeds; each gives 6 games (default 500)")
    parser.add_argument("--first-seed", type=int, default=0, help="the first seed (default 0)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="processes (default: every core)")
    parser.add_argument("--name", help="saves to runs/tournament-<name>.json (default: <candidate>-vs-<field>)")
    args = parser.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.seeds)
    summary = run_tournament(args.candidate, args.field, seeds, workers=args.workers)
    print(report(summary))
    out = ROOT / "runs" / f"tournament-{args.name or f'{args.candidate}-vs-{args.field}'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
