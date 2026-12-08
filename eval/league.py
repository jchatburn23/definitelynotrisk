"""A league of mixed tables (CLAUDE.md section 7): every bot meets every other.

eval/tournament.py plays one bot against five copies of another. Here every
game seats six *different* bots from a pool, by default:

    random, greedy, turtle, heuristic (DEFAULT) and the five personalities
    (heuristic_aggressive, heuristic_turtle, heuristic_good_neighbour,
    heuristic_leader_basher, heuristic_opportunist)

**Lineups.** A pool of 9 has 84 ways to choose 6 (``itertools.combinations``,
in order). Seed ``s`` plays lineup ``s % 84``, so any 84 seeds in a row play
each lineup once: every bot sits at 56 of the 84 tables and every pair of
bots meets at 35. Use a multiple of 84 seeds for an even league.

**A candidate at every table** (``--candidate``, for tuning the champion,
M5): every lineup is the candidate plus five different bots from the pool,
by default ``SPARRING``, the eight sparring partners (GreedyBot, TurtleBot,
the M4 weights and the five personalities). They have 56 ways to choose 5,
so use a multiple of 56 seeds; each sparring partner sits at 35 of the 56
tables. The candidate sits in seat ``rotation`` and is recorded as
``candidate:<name>``, so it may also be one of the pool (the M4 weights
against the sparring partners, an M4 copy among them): the two are
reported apart.

**Seats and seeds, as in eval/tournament.py.** Each seed gives six games,
rotation 0 to 5: in rotation ``r`` the lineup's ``i``-th bot sits in seat
``(i + r) % 6``, so each bot plays from every seat of the deal once. The
engine's rng is ``default_rng(seed)``, so all six games share the deal and
turn order, and the bot in seat ``p`` gets child ``6r + p`` of
``SeedSequence(seed).spawn(36)``, exactly as the candidate's rotation does
in a tournament. Every game depends only on (seed, rotation), so the results
are the same for any number of worker processes (at most 6 by default,
``--workers``; on my Mac, batches of games use at most 6).

**What it reports**, for each bot: games, its **placement score** (the
headline: points by finishing place, eval/scoring.py, chance 0) with a 95%
interval, wins and win rate with a 95% Wilson interval (chance is 1 in 6),
draws, average finishing position with a 95% interval (chance 3.5), and a
**rating** fitted from who finished above
whom. Each game gives 15 pairs (first above everyone, second above four
more, ...); a Bradley-Terry model, ``P(i above j) = p_i / (p_i + p_j)``, is
fitted to all of them by the usual MM iteration (Hunter 2004), with half a
win each way for every pair as a weak prior so a bot that never finishes
above another still gets a finite rating. Ratings are on the Elo scale
(``400 log10 p``, so 400 points means finishing above 10 times out of 11)
with DEFAULT (``heuristic``) at 1500 (or the average at 1500 if it isn't
playing). Their 95% intervals come from 1,000
bootstrap resamples of the seeds (a seed's six games stay together), with a
fixed rng, so the same games always give the same intervals. numpy only.
Every bot's style numbers (eval/style.py) come too, from the same games.

Results go to ``runs/league-<name>.json``, every game included. Run it from
the project folder:

    python eval/league.py --seeds 504            # 6 rounds of all 84 lineups
    python eval/league.py --seeds 84 --first-seed 10000 --name tuning
    python eval/league.py --candidate heuristic --seeds 168   # the champion at 1,008 sparring tables
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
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

from engine.game import finishing_order, play_game, winner  # noqa: E402
from engine.rules import RuleSet  # noqa: E402
from eval.scoring import format_score, score_fields  # noqa: E402
from eval.style import StyleStats, style_summary  # noqa: E402
from eval.tournament import (  # noqa: E402
    BOTS,
    DEFAULT_WORKERS,
    WEIGHTS_PREFIX,
    bot_name,
    check_bot,
    make_bot,
    mean_interval,
    play_all,
    wilson_interval,
)

#: The bots in the league, by their eval/tournament.py names.
POOL: tuple[str, ...] = (
    "random",
    "greedy",
    "turtle",
    "heuristic",
    "heuristic_aggressive",
    "heuristic_turtle",
    "heuristic_good_neighbour",
    "heuristic_leader_basher",
    "heuristic_opportunist",
)

#: The sparring partners: the bots the champion is tuned and tested against
#: at mixed tables (``--candidate``). Not RandomBot, a free knockout.
SPARRING: tuple[str, ...] = (
    "greedy",
    "turtle",
    "heuristic_m4",
    "heuristic_aggressive",
    "heuristic_turtle",
    "heuristic_good_neighbour",
    "heuristic_leader_basher",
    "heuristic_opportunist",
)

#: How a candidate's seat is labelled in the results, to keep it apart
#: from the same bot in the pool.
CANDIDATE_TAG = "candidate:"

#: The bot whose rating is fixed at ``ANCHOR_RATING``.
ANCHOR = "heuristic"
ANCHOR_RATING = 1500.0
#: Pseudo-wins each way for every pair of bots: a weak prior.
PRIOR = 0.5
#: Bootstrap resamples for the rating intervals, and their fixed seed.
BOOTSTRAP = 1000
BOOTSTRAP_SEED = 20261208


# ---- Lineups and seats -----------------------------------------------------------------


def lineups(pool, num_players: int = 6, candidate: str | None = None) -> list[tuple[str, ...]]:
    """Every way to seat ``num_players`` different bots from ``pool``, in
    ``itertools.combinations`` order; with a ``candidate``, it plus every
    way to choose the other ``num_players - 1``."""
    if len(set(pool)) != len(pool):
        raise ValueError("a bot can only be in the pool once")
    seats = num_players if candidate is None else num_players - 1
    if len(pool) < seats:
        raise ValueError(f"the pool needs at least {seats} bots, not {len(pool)}")
    for name in pool if candidate is None else (candidate, *pool):
        check_bot(name)
    if candidate is None:
        return list(itertools.combinations(pool, num_players))
    return [(candidate, *others) for others in itertools.combinations(pool, seats)]


def seat_names(seed: int, rotation: int, pool=POOL, num_players: int = 6, candidate: str | None = None) -> list[str]:
    """The bot in each seat of game (seed, rotation): lineup ``seed % len``,
    its ``i``-th bot in seat ``(i + rotation) % num_players`` (so a
    candidate sits in seat ``rotation``)."""
    table = lineups(pool, num_players, candidate)
    lineup = table[seed % len(table)]
    return [lineup[(p - rotation) % num_players] for p in range(num_players)]


def make_league_players(seed: int, rotation: int, pool=POOL, num_players: int = 6, candidate: str | None = None) -> list:
    """The bots for game (seed, rotation), seeded as eval/tournament.py seeds
    the game with the candidate in seat ``rotation``: seat ``p`` gets child
    ``num_players * rotation + p`` of ``SeedSequence(seed).spawn(36)``."""
    children = np.random.SeedSequence(seed).spawn(num_players * num_players)
    names = seat_names(seed, rotation, pool, num_players, candidate)
    return [make_bot(name, np.random.default_rng(children[num_players * rotation + p])) for p, name in enumerate(names)]


def play_league_game(job: tuple) -> dict:
    """Play game (seed, rotation) and say how every bot did."""
    pool, seed, rotation, rules, candidate = job
    start = time.perf_counter()
    n = rules.num_players
    names = seat_names(seed, rotation, pool, n, candidate)
    style = StyleStats(n)
    players = make_league_players(seed, rotation, pool, n, candidate)
    state, moves = play_game(rules, players, np.random.default_rng(seed), watchers=[style])
    if candidate is not None:
        names[rotation] = CANDIDATE_TAG + candidate
    order = finishing_order(state)
    return {
        "seed": seed,
        "rotation": rotation,
        "seats": names,
        "winner": winner(state),
        "draw": winner(state) is None,
        "finishing_order": [int(p) for p in order],
        "turn_order": [int(p) for p in state.turn_order],
        "rounds": state.round,
        "moves": moves,
        "style": style.result(),
        "seconds": time.perf_counter() - start,
    }


# ---- Ratings ---------------------------------------------------------------------------


def pairwise(games: list, pool) -> np.ndarray:
    """``wins[i, j]``: games in which pool bot ``i`` finished above ``j``."""
    index = {name: i for i, name in enumerate(pool)}
    wins = np.zeros((len(pool), len(pool)))
    for g in games:
        ranked = [index[g["seats"][p]] for p in g["finishing_order"]]
        for a, above in enumerate(ranked):
            for below in ranked[a + 1 :]:
                wins[above, below] += 1
    return wins


def bradley_terry(wins: np.ndarray, prior: float = PRIOR, tol: float = 1e-12, max_iter: int = 100_000) -> np.ndarray:
    """Bradley-Terry strengths ``p`` (geometric mean 1) from a matrix of
    pairwise wins, ``P(i beats j) = p_i / (p_i + p_j)``, by the MM
    iteration (Hunter 2004, "MM algorithms for generalized Bradley-Terry
    models"), with ``prior`` pseudo-wins each way for every pair."""
    k = len(wins)
    w = np.asarray(wins, dtype=float) + prior * (1 - np.eye(k))
    n = w + w.T
    total = w.sum(axis=1)
    p = np.ones(k)
    for _ in range(max_iter):
        denom = (n / (p[:, None] + p[None, :])).sum(axis=1)
        new = total / denom
        new /= math.exp(float(np.log(new).mean()))
        if float(np.max(np.abs(np.log(new) - np.log(p)))) < tol:
            return new
        p = new
    return p


def elo_ratings(strengths: np.ndarray, pool, anchor: str = ANCHOR, at: float = ANCHOR_RATING) -> np.ndarray:
    """Strengths on the Elo scale, ``400 log10 p``, with ``anchor`` at ``at``
    (in the pool, or else as the candidate; otherwise their mean at ``at``)."""
    r = 400 * np.log10(strengths)
    pool = list(pool)
    for label in (anchor, CANDIDATE_TAG + anchor):
        if label in pool:
            return r - r[pool.index(label)] + at
    return r - float(r.mean()) + at


def ratings_with_intervals(games: list, pool, resamples: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> tuple:
    """``(ratings, low, high)``: each bot's rating and its 95% interval from
    ``resamples`` bootstrap resamples of the seeds."""
    rating = elo_ratings(bradley_terry(pairwise(games, pool)), pool)
    seeds = sorted({g["seed"] for g in games})
    position = {s: i for i, s in enumerate(seeds)}
    per_seed = np.zeros((len(seeds), len(pool), len(pool)))
    for g in games:
        per_seed[position[g["seed"]]] += pairwise([g], pool)
    rng = np.random.default_rng(seed)
    samples = np.empty((resamples, len(pool)))
    for b in range(resamples):
        counts = np.bincount(rng.integers(len(seeds), size=len(seeds)), minlength=len(seeds))
        samples[b] = elo_ratings(bradley_terry(np.tensordot(counts, per_seed, axes=1), tol=1e-9), pool)
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return rating, low, high


# ---- Running it ------------------------------------------------------------------------


def run_league(
    seeds,
    pool=POOL,
    rules: RuleSet | None = None,
    workers: int | None = None,
    resamples: int = BOOTSTRAP,
    candidate: str | None = None,
) -> dict:
    """Play every (seed, rotation) game and return the summary. With a
    ``candidate``, it sits at every table (see the module docstring)."""
    pool = tuple(pool)
    rules = RuleSet() if rules is None else rules
    lineups(pool, rules.num_players, candidate)  # checks the pool
    seeds = [int(s) for s in seeds]
    jobs = [(pool, seed, r, rules, candidate) for seed in seeds for r in range(rules.num_players)]
    workers = DEFAULT_WORKERS if workers is None else workers
    start = time.perf_counter()
    games = play_all(play_league_game, jobs, workers)
    seconds = time.perf_counter() - start
    games.sort(key=lambda g: (g["seed"], g["rotation"]))
    return summarise(pool, rules, seeds, games, seconds, workers, resamples, candidate)


def summarise(
    pool, rules: RuleSet, seeds: list, games: list, seconds: float, workers: int, resamples: int, candidate: str | None = None
) -> dict:
    """Everything the league found, as a JSON-ready dict."""
    n = rules.num_players
    everyone = tuple(pool) if candidate is None else (CANDIDATE_TAG + candidate, *pool)
    rating, low, high = ratings_with_intervals(games, everyone, resamples)
    wins = pairwise(games, everyone)
    bots = []
    for i, name in enumerate(everyone):
        mine = [
            {
                "seat": p,
                "won": g["winner"] == p,
                "draw": g["draw"],
                "position": g["finishing_order"].index(p) + 1,
                "rounds": g["rounds"],
                "style": g["style"][p],
            }
            for g in games
            for p in range(n)
            if g["seats"][p] == name
        ]
        played = len(mine)
        won = sum(m["won"] for m in mine)
        lo, hi = wilson_interval(won, played) if played else (None, None)
        pos, plo, phi = mean_interval([m["position"] for m in mine]) if played else (None, None, None)
        if name.startswith(CANDIDATE_TAG):
            shown = bot_name(name[len(CANDIDATE_TAG) :])
        else:
            shown = bot_name(name) + (" (sparring)" if name == candidate else "")
        bots.append(
            {
                "bot": name,
                "name": shown,
                "games": played,
                **score_fields([m["position"] for m in mine], n),
                "wins": won,
                "win_rate": won / played if played else None,
                "win_rate_ci95": [lo, hi],
                "draws": sum(m["draw"] for m in mine),
                "average_position": pos,
                "average_position_ci95": [plo, phi],
                "rating": float(rating[i]),
                "rating_ci95": [float(low[i]), float(high[i])],
                "style": style_summary(mine),
            }
        )
    return {
        "pool": list(pool),
        "candidate": candidate,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rules": dataclasses.asdict(rules),
        "seeds": {"first": min(seeds), "last": max(seeds), "count": len(seeds)} if seeds else None,
        "lineups": len(lineups(pool, n, candidate)),
        "games": len(games),
        "draws": sum(g["draw"] for g in games),
        "average_rounds": float(np.mean([g["rounds"] for g in games])) if games else None,
        "chance_win_rate": 1 / n,
        "chance_average_position": (n + 1) / 2,
        "rating": {"anchor": ANCHOR, "anchor_rating": ANCHOR_RATING, "prior": PRIOR, "bootstrap": resamples, "bootstrap_seed": BOOTSTRAP_SEED},
        "bots": sorted(bots, key=lambda b: -b["rating"]),
        "finished_above": {a: {b: int(wins[i, j]) for j, b in enumerate(everyone) if j != i} for i, a in enumerate(everyone)},
        "seconds": seconds,
        "workers": workers,
        "games_per_second": len(games) / seconds if seconds > 0 else None,
        "machine": {"cpus": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__},
        "results": games,
    }


def league_table(s: dict) -> str:
    """The league as a Markdown table, best rating first."""
    lines = [
        "| Bot | Games | Placement score (95% CI) | Wins | Win rate (95% CI) | Draws | Finishing position (95% CI) | Rating (95% CI) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for b in s["bots"]:
        if not b["games"]:
            lines.append(f"| {b['name']} | 0 | – | – | – | – | – | – |")
            continue
        lo, hi = b["win_rate_ci95"]
        plo, phi = b["average_position_ci95"]
        rlo, rhi = b["rating_ci95"]
        score = format_score(b.get("placement_score"), *b.get("placement_score_ci95", (None, None)))
        lines.append(
            f"| {b['name']} | {b['games']:,} | {score} | {b['wins']:,} | {b['win_rate']:.1%} ({lo:.1%} to {hi:.1%}) | {b['draws']} "
            f"| {b['average_position']:.2f} ({plo:.2f} to {phi:.2f}) | {b['rating']:.0f} ({rlo:.0f} to {rhi:.0f}) |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=504, help="how many seeds; each gives 6 games (default 504: all 84 lineups 6 times)")
    parser.add_argument("--first-seed", type=int, default=0, help="the first seed (default 0)")
    parser.add_argument("--pool", nargs="+", help="the bots (default: the 9 in POOL, or SPARRING with --candidate)")
    parser.add_argument("--candidate", help=f"a bot to seat at every table: {', '.join(BOTS)}, or {WEIGHTS_PREFIX}<path>")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"processes (default {DEFAULT_WORKERS})")
    parser.add_argument("--name", default="mixed", help="saves to runs/league-<name>.json (default mixed)")
    args = parser.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.seeds)
    pool = args.pool or (SPARRING if args.candidate else POOL)
    s = run_league(seeds, pool, workers=args.workers, candidate=args.candidate)
    at = f", {bot_name(args.candidate)} at every table" if args.candidate else ""
    print(
        f"League of {len(s['pool'])} bots{at}: {s['games']:,} games ({len(seeds):,} seeds x 6 seats, "
        f"{s['lineups']} lineups), seeds {seeds.start} to {seeds.stop - 1}, {s['draws']} draws, "
        f"{s['average_rounds']:.1f} rounds a game"
    )
    print(league_table(s))
    anchored = ANCHOR in s["pool"] or args.candidate == ANCHOR
    print(f"Chance: placement score 0, a {s['chance_win_rate']:.1%} win rate and finishing position {s['chance_average_position']:.1f}. "
          f"Ratings: Elo scale, {ANCHOR + ' = ' if anchored else 'average '}{ANCHOR_RATING:.0f}.")
    print(f"Speed: {s['games_per_second']:.1f} games/s on {s['workers']} workers ({s['seconds'] / 60:.1f} minutes)")
    out = ROOT / "runs" / f"league-{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, indent=1) + "\n")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
