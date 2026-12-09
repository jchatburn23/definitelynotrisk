"""One-vs-field tournaments for 6-player FFA (CLAUDE.md section 7).

A *candidate* bot plays against five copies of a *field* bot. For every seed
the candidate plays one game from each of the six seats, so luck of the deal
and of the turn order evens out. Games are shared out over at most
``DEFAULT_WORKERS`` (6) processes unless ``--workers`` says otherwise: on my
Mac, batches of games use at most 6 (CLAUDE.md section 9). The results never
depend on how many.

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

**What it reports.** Games, the candidate's **placement score** (the
headline: points by finishing place, eval/scoring.py, chance 0) with a 95%
confidence interval, its wins and win rate with a 95% Wilson confidence
interval, draws (games that reach ``max_rounds``), its average finishing
position (1 is first, 6 last; section 4.4) with a 95% confidence interval,
and average rounds. Chance in 6-player FFA is a 16.7% win rate and an
average position of 3.5. Results go to ``runs/tournament-<name>.json``,
every game included.

Run it from the project folder:

    python eval/tournament.py --candidate greedy --field random --seeds 500
    python eval/tournament.py --candidate random --field greedy --seeds 100 --workers 1
    python eval/tournament.py --candidate heuristic_m5s2 --strong --seeds 100

**The strong tables** (``--strong``, instead of ``--field``): the candidate
against five copies of the champion and against five copies of the champion
before it (``STRONG``), one tournament each, reported and saved like any
other (``runs/tournament-<name>-vs-<field>.json``, ``<name>`` being the
candidate unless ``--name`` says otherwise). The sparring tables and
GreedyBots are weaker than the champion; these show whether a bot holds up
against strong ones.

Bots: ``random`` (RandomBot), ``greedy`` (GreedyBot), ``turtle``
(TurtleBot), ``heuristic`` (HeuristicBot with ``DEFAULT``, the champion's
evolved weights from models/champion.json), ``heuristic_m5s2``
(``DEFAULT_M5S2``, the hand-set weights of M5 step 2, the champion before),
``heuristic_m5s1`` (``DEFAULT_M5S1``, the champion of M5 step 1),
``heuristic_m4`` (``DEFAULT_M4``, the weights at the end of M4),
``heuristic_v1`` (``DEFAULT_V1``, the weights before M4 step 3) and the five
personalities (bots/personalities.py, sparring partners):
``heuristic_aggressive``, ``heuristic_turtle``,
``heuristic_good_neighbour``, ``heuristic_leader_basher`` and
``heuristic_opportunist``. Any weights file works too:
``weights:<path>`` is a HeuristicBot with the weights saved there
(``save_weights``; a path from the project folder), which is how tuning
and evolution try out weights. Games are played with
``engine.game.play_game``, so bots that remember (``observe``) see every
move.

**What else it counts.** Every game is also watched by
eval/table_stats.py's ``TableStats``: bonus breaks, how many turns each
continent hold paid its bonus, and the share of attacks made while a
runaway leader was ahead that went at the leader. The summary adds them up
under ``"table"``. eval/style.py's ``StyleStats`` watches too, and the
candidate's style numbers (attacks per turn, the win chance of its attacks,
how often it goes for the leader, keeps truces, hits back...) are added up
under ``"style"``.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import multiprocessing
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so `engine` and `bots` import when run as a script

import numpy as np  # noqa: E402

from bots.greedy_bot import GreedyBot  # noqa: E402
from bots.heuristic_bot import (  # noqa: E402
    DEFAULT_M4,
    DEFAULT_M5S1,
    DEFAULT_M5S2,
    DEFAULT_V1,
    HeuristicBot,
    default_bot,
    load_weights,
)
from bots.personalities import PERSONALITIES, personality_bot  # noqa: E402
from bots.odds import load_table, table_loaded  # noqa: E402
from bots.random_bot import RandomBot  # noqa: E402
from bots.turtle_bot import TurtleBot  # noqa: E402
from engine.game import finishing_order, play_game, winner  # noqa: E402
from engine.rules import RuleSet  # noqa: E402
from eval.scoring import format_score, placement_points, score_fields  # noqa: E402
from eval.style import StyleStats, style_summary  # noqa: E402
from eval.table_stats import RUNAWAY, TableStats  # noqa: E402


def heuristic_v1(rng: np.random.Generator) -> HeuristicBot:
    """A HeuristicBot with the weights from before M4 step 3."""
    return HeuristicBot(DEFAULT_V1, rng)


def heuristic_m4(rng: np.random.Generator) -> HeuristicBot:
    """A HeuristicBot with the weights from the end of M4."""
    return HeuristicBot(DEFAULT_M4, rng)


def heuristic_m5s1(rng: np.random.Generator) -> HeuristicBot:
    """A HeuristicBot with the champion's weights from M5 step 1."""
    return HeuristicBot(DEFAULT_M5S1, rng)


def heuristic_m5s2(rng: np.random.Generator) -> HeuristicBot:
    """A HeuristicBot with the hand-set weights from M5 step 2."""
    return HeuristicBot(DEFAULT_M5S2, rng)


#: Bots by name: (makes one from an rng, its name in reports).
BOTS = {
    "random": (RandomBot, "RandomBot"),
    "greedy": (GreedyBot, "GreedyBot"),
    "turtle": (TurtleBot, "TurtleBot"),
    "heuristic": (default_bot, "HeuristicBot"),
    "heuristic_m4": (heuristic_m4, "HeuristicBot (M4 weights)"),
    "heuristic_m5s1": (heuristic_m5s1, "HeuristicBot (M5 step 1 champion)"),
    "heuristic_m5s2": (heuristic_m5s2, "HeuristicBot (M5 step 2 hand-set)"),
    "heuristic_v1": (heuristic_v1, "HeuristicBot (v1 weights)"),
    **{
        f"heuristic_{name}": (functools.partial(personality_bot, name), f"HeuristicBot ({p.label})")
        for name, p in PERSONALITIES.items()
    },
}

#: A bot name of this form is a HeuristicBot with the weights in a file.
WEIGHTS_PREFIX = "weights:"

#: The strong tables (``--strong``): five copies of the champion, and five
#: of the champion before it. When a new champion is promoted, the old one
#: keeps a name of its own (as ``heuristic_m5s2``) and takes the second place.
STRONG: tuple[str, ...] = ("heuristic", "heuristic_m5s2")


def _weights_file(name: str) -> Path:
    path = Path(name[len(WEIGHTS_PREFIX) :])
    return path if path.is_absolute() else ROOT / path


def check_bot(name: str) -> None:
    """Raise ValueError unless ``name`` is a bot in ``BOTS`` or a
    ``weights:<path>`` whose file holds weights."""
    if name in BOTS:
        return
    if name.startswith(WEIGHTS_PREFIX):
        load_weights(_weights_file(name))  # raises if it isn't a weights file
        return
    raise ValueError(f"unknown bot {name!r} (known: {', '.join(BOTS)}, or {WEIGHTS_PREFIX}<path>)")


def make_bot(name: str, rng: np.random.Generator):
    """A bot by its name in ``BOTS``, or a HeuristicBot with the weights in
    the file ``weights:<path>`` names, named after the file."""
    if name.startswith(WEIGHTS_PREFIX):
        path = _weights_file(name)
        return HeuristicBot(load_weights(path), rng, name=path.stem)
    return BOTS[name][0](rng)


def bot_name(name: str) -> str:
    """A bot's name in reports: "GreedyBot", or "HeuristicBot (tune3)" for
    ``weights:runs/tune3.json``."""
    if name.startswith(WEIGHTS_PREFIX):
        return f"HeuristicBot ({_weights_file(name).stem})"
    return BOTS[name][1]


#: Worker processes unless told otherwise. On my Mac, batches of games use
#: at most 6 (CLAUDE.md section 9): every core makes it too hot.
DEFAULT_WORKERS = min(6, os.cpu_count() or 1)

#: The bots' precomputed battle odds (scripts/build_odds.py), used when
#: it's there. Only a cache: the bots decide the same without it.
ODDS_TABLE = ROOT / "runs" / "odds" / "balanced.npz"


def use_odds_table(path=ODDS_TABLE) -> bool:
    """Load the precomputed odds table in this process if it exists (and
    isn't loaded already); True if one is in use."""
    if not table_loaded("balanced") and Path(path).exists():
        load_table(path)
    return table_loaded("balanced")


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
        make_bot(candidate if p == seat else field, np.random.default_rng(children[num_players * seat + p]))
        for p in range(num_players)
    ]


def play_one(job: tuple) -> dict:
    """Play game (seed, seat) and say how the candidate did."""
    candidate, field, seed, seat, rules = job
    start = time.perf_counter()
    players = make_players(candidate, field, seed, seat, rules.num_players)
    table, style = TableStats(), StyleStats(rules.num_players)
    state, moves = play_game(rules, players, np.random.default_rng(seed), watchers=[table, style])
    table.finish(state)
    champion = winner(state)
    return {
        "seed": seed,
        "seat": seat,
        "turn_position": state.turn_order.index(seat) + 1,  # 1 plays first
        "winner": champion,
        "won": champion == seat,
        "draw": champion is None,
        "position": (position := finishing_order(state).index(seat) + 1),  # 1 is first
        "points": placement_points(position, rules.num_players),
        "rounds": state.round,
        "moves": moves,
        "table": table.result(),
        "style": style.result()[seat],
        "seconds": time.perf_counter() - start,
    }


def run_tournament(candidate: str, field: str, seeds, rules: RuleSet | None = None, workers: int | None = None) -> dict:
    """Play every (seed, seat) game and return the summary (see ``summarise``).

    ``seeds`` is a list of game seeds; each one gives ``num_players`` games.
    ``workers`` is the number of processes (default ``DEFAULT_WORKERS``, at
    most 6); 1 plays in this process. The results don't depend on it.
    """
    for name in (candidate, field):
        check_bot(name)
    rules = RuleSet() if rules is None else rules
    seeds = [int(s) for s in seeds]
    jobs = [(candidate, field, seed, seat, rules) for seed in seeds for seat in range(rules.num_players)]
    workers = DEFAULT_WORKERS if workers is None else workers
    start = time.perf_counter()
    games = play_all(play_one, jobs, workers)
    seconds = time.perf_counter() - start
    games.sort(key=lambda g: (g["seed"], g["seat"]))
    return summarise(candidate, field, rules, seeds, games, seconds, workers)


def play_all(play, jobs: list, workers: int) -> list:
    """``[play(job) for job in jobs]``, shared out over ``workers``
    processes (1: in this one), in whatever order they finish: sort them
    afterwards. Each game depends only on its job, so the results are the
    same for any number of workers. Each process loads the precomputed odds
table if it's there (``use_odds_table``). Games go out one at a time: a game takes
    at least 10 ms, far more than handing it out, and a long stalemate in a
    batch of games would hold up the end of the run."""
    if workers < 1:
        raise ValueError(f"need at least 1 worker, not {workers}")
    if workers == 1:
        use_odds_table()
        return [play(job) for job in jobs]
    with multiprocessing.Pool(workers, initializer=use_odds_table) as pool:
        return list(pool.imap_unordered(play, jobs, chunksize=1))


def run_strong(candidate: str, seeds, rules: RuleSet | None = None, workers: int | None = None, fields=STRONG) -> dict:
    """The candidate at the strong tables: ``{field: run_tournament(...)}``
    for each field in ``fields`` (default ``STRONG``), on the same seeds."""
    seeds = list(seeds)
    return {field: run_tournament(candidate, field, seeds, rules, workers) for field in fields}


def file_name(text: str) -> str:
    """``text`` made safe for a file name: "weights:runs/a.json" becomes
    "weights-runs-a.json"."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-") or "bot"


def plural(name: str) -> str:
    """"GreedyBots", or "HeuristicBots (v1 weights)"."""
    base, sep, rest = name.partition(" (")
    return f"{base}s{sep}{rest}"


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
        "matchup": f"{bot_name(candidate)} v {num_players - 1} {plural(bot_name(field))}",
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rules": dataclasses.asdict(rules),
        "seeds": {"first": min(seeds), "last": max(seeds), "count": len(seeds)} if seeds else None,
        "games": n,
        **score_fields([g["position"] for g in games], num_players),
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
        "table": table_summary(games),
        "style": style_summary(games),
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


def table_summary(games: list) -> dict | None:
    """eval/table_stats.py's counts, added up over ``games``: bonus breaks a
    game and per 10 rounds, how many turns a continent hold paid (mean, and
    the share paying at least 3), and the share of attacks made while a
    runaway leader was ahead that went at the leader."""
    tables = [g["table"] for g in games if "table" in g]
    if not tables:
        return None
    breaks = sum(t["bonus_breaks"] for t in tables)
    rounds = sum(g["rounds"] for g in games if "table" in g)
    holds = [h for t in tables for h in t["holds"]]
    runaway = sum(t["runaway_attacks"] for t in tables)
    on_leader = sum(t["runaway_on_leader"] for t in tables)
    by_chance = sum(t["runaway_leader_targets"] for t in tables)
    return {
        "bonus_breaks_per_game": breaks / len(tables),
        "bonus_breaks_per_10_rounds": 10 * breaks / rounds if rounds else None,
        "holds": len(holds),
        "hold_turns_mean": float(np.mean(holds)) if holds else None,
        "holds_paying_3_plus": sum(h >= 3 for h in holds) / len(holds) if holds else None,
        "attacks_per_game": sum(t["attacks"] for t in tables) / len(tables),
        "runaway": RUNAWAY,
        "runaway_attacks": runaway,
        "runaway_on_leader": on_leader,
        "runaway_on_leader_share": on_leader / runaway if runaway else None,
        "runaway_on_leader_by_chance": by_chance / runaway if runaway else None,
    }


def report(s: dict) -> str:
    """The summary as a few readable lines."""
    lo, hi = s["win_rate_ci95"]
    plo, phi = s["average_position_ci95"]
    seeds = s["seeds"]
    score = format_score(s.get("placement_score"), *s.get("placement_score_ci95", (None, None)))
    return "\n".join(
        [
            f"{s['matchup']}: {s['games']:,} games ({seeds['count']:,} seeds x {s['games'] // seeds['count']} seats)",
            f"  Placement score    {score} (95% CI; chance 0)",
            f"  Wins               {s['wins']:,}: {s['win_rate']:.1%} (95% CI {lo:.1%} to {hi:.1%}; chance {s['chance_win_rate']:.1%})",
            f"  Draws              {s['draws']:,} ({s['draw_rate']:.1%})",
            f"  Finishing position {s['average_position']:.2f} (95% CI {plo:.2f} to {phi:.2f}; chance {s['chance_average_position']:.1f})",
            f"  Rounds             {s['average_rounds']:.1f} on average",
            *table_lines(s.get("table")),
            *style_lines(s.get("style")),
            f"  Speed              {s['games_per_second']:.1f} games/s on {s['workers']} "
            f"{'core' if s['workers'] == 1 else 'cores'} ({s['seconds']:.1f} s)",
        ]
    )


def table_lines(t: dict | None) -> list[str]:
    """``table_summary`` as report lines."""
    if not t:
        return []
    share = t["runaway_on_leader_share"]
    return [
        f"  Bonus breaks       {t['bonus_breaks_per_game']:.1f} a game ({t['bonus_breaks_per_10_rounds']:.2f} per 10 rounds)",
        f"  Continent holds    pay {t['hold_turns_mean']:.2f} turns on average; {t['holds_paying_3_plus']:.0%} pay 3 or more"
        if t["holds"]
        else "  Continent holds    none",
        f"  Runaway leader     {share:.1%} of {t['runaway_attacks']:,} attacks made while one was ahead went at them "
        f"({t['runaway_on_leader_by_chance']:.1%} by chance)"
        if share is not None
        else "  Runaway leader     never ahead",
    ]


def style_lines(st: dict | None) -> list[str]:
    """The candidate's style numbers (eval/style.py) as report lines."""
    if not st:
        return []

    def f(key, fmt):
        return "–" if st.get(key) is None else fmt.format(st[key])

    return [
        f"  Its style          {f('attacks_per_turn', '{:.2f}')} attacks a turn at {f('attack_win_chance', '{:.0%}')} "
        f"win chance, losing {f('armies_lost_per_capture', '{:.2f}')} armies per territory taken",
        f"                     leader ratio {f('leader_ratio', '{:.2f}')}, {f('truce_attack_share', '{:.1%}')} of attacks "
        f"on truce partners, hits back {f('hit_back_rate', '{:.0%}')}",
        f"                     a game: {f('bonus_breaks_per_game', '{:.1f}')} bonus breaks, "
        f"{f('continent_rounds_per_game', '{:.1f}')} rounds holding a continent, {f('knockouts_per_game', '{:.2f}')} knockouts, "
        f"{f('missed_kills_per_game', '{:.2f}')} missed kills",
        f"                     waited on {f('waited_share', '{:.0%}')} of optional trades; "
        f"{f('trades_paying_10_share', '{:.0%}')} of {f('trades_per_game', '{:.1f}')} trades a game paid 10",
        f"                     a card on {f('card_turn_share', '{:.0%}')} of turns; big move-ins: "
        f"{f('big_move_in_most_share', '{:.0%}')} moved most, {f('big_move_in_half_share', '{:.0%}')} about half; "
        f"{f('small_stacks_per_turn', '{:.2f}')} small stacks a turn; {f('asia_rounds_per_game', '{:.2f}')} rounds holding Asia",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, help=f"the bot being tested: {', '.join(BOTS)}, or {WEIGHTS_PREFIX}<path>")
    parser.add_argument("--field", help="the bot filling the other five seats (the same choices)")
    parser.add_argument("--strong", action="store_true", help=f"instead of --field: the strong tables, five of each of {', '.join(STRONG)}")
    parser.add_argument("--seeds", type=int, default=500, help="how many seeds; each gives 6 games (default 500)")
    parser.add_argument("--first-seed", type=int, default=0, help="the first seed (default 0)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"processes (default {DEFAULT_WORKERS})")
    parser.add_argument(
        "--name", help="saves to runs/tournament-<name>.json (default: <candidate>-vs-<field>); with --strong, to <name>-vs-<field>.json"
    )
    args = parser.parse_args()
    if bool(args.field) == args.strong:
        parser.error("give either --field or --strong")

    seeds = range(args.first_seed, args.first_seed + args.seeds)
    if args.strong:
        summaries = run_strong(args.candidate, seeds, workers=args.workers)
        names = {field: f"{args.name or file_name(args.candidate)}-vs-{field}" for field in summaries}
    else:
        summaries = {args.field: run_tournament(args.candidate, args.field, seeds, workers=args.workers)}
        names = {args.field: args.name or file_name(f"{args.candidate}-vs-{args.field}")}
    for field, summary in summaries.items():
        print(report(summary))
        out = ROOT / "runs" / f"tournament-{names[field]}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=1) + "\n")
        print(f"Saved to {out}")


if __name__ == "__main__":
    main()
