"""Evolve the champion's weights with CMA-ES (M5 step 2, CLAUDE.md section 6).

The champion is a HeuristicBot (bots/heuristic_bot.py): it scores every
candidate move with ``weights · features``. This searches over the whole
weight vector, starting from the hand-set M5 step 2 weights
(``DEFAULT_M5S2``, where the overnight run that gave the champion started),
for the weights with the best **placement score** (eval/scoring.py: +12 for
first, ..., -10 for sixth) at a mix of 6-player tables.

**The search.** CMA-ES (the ``cma`` package, training only: never imported
by engine/ or bots/). It works in scaled coordinates, ``z = (w - start) /
scale`` with ``scale = max(|start|, MIN_SCALE)`` per weight, so a step moves
a weight by a share of its own size (or by about MIN_SCALE for weights near
0), starting at ``z = 0`` with step size ``--sigma``. Every weight is free,
including those that start at 0, so evolution can switch features on or
off and find strategies the hand-set weights don't lean towards.

**A generation.** CMA-ES proposes ``--popsize`` weight sets. Every one plays
the *same* games (same seeds and seats, the same opponents with the same
rngs), so differences between them aren't luck of the deal. Each game is
one of these tables, in a fixed repeating pattern (``MIX``):

- ``self``: five copies of the current best (the mean of the search
  distribution when the generation starts: CMA-ES's best estimate, which
  averages out the luck that makes one candidate look best in one
  generation);
- ``hall``: five drawn from the hall of fame: the starting weights, the M5
  step 1 champion and the current best at every held-out check;
- ``sparring``: five of the eight sparring partners (eval/league.py's
  ``SPARRING``: GreedyBot, TurtleBot, the M4 weights and the five
  personalities), lineup ``(seed // 2) % 56``, so every lineup comes up
  in turn (sparring games are every other game) and the personalities,
  GreedyBot and TurtleBot all take part;
- ``greedy``: five GreedyBots.

Fitness is the mean placement score over its games. Game ``i`` of a
generation uses seed ``TRAIN_SEED + generation x games + i`` (never below
1,000,000, so never a held-out or tuning seed) with the candidate in seat
``(i // 8) % 6``, so every kind of table meets every seat once in 48
games; seats and rngs follow eval/tournament.py and eval/league.py (seat
``p``'s bot gets child ``6 x seat + p`` of ``SeedSequence(seed)``).

**Held-out tables.** Every ``--heldout-every`` generations the current best
plays tables it never trains on, from seed 0: the sparring tables (each of
the 56 lineups in turn, rotated through all six seats, exactly as
``eval/league.py --candidate``) and five GreedyBots (as
``eval/tournament.py``). Its placement scores, with 95% intervals, go in
``heldout.jsonl``, and the current best joins the hall of fame. The
starting weights are measured on the same tables first.

**Files** in ``runs/evolve-<name>/``: ``config.json``; ``checkpoint.pkl``
(everything needed to carry on exactly: the CMA-ES state, numpy's global
random state that CMA-ES samples from, the hall of fame, the history and
the time used) rewritten after every generation, with a copy per generation
in ``checkpoints/``; ``history.jsonl`` (a line per generation: best and
mean fitness, rounds a game, draws, step size, time); ``heldout.jsonl``;
``progress.svg`` (redrawn after every held-out check); ``weights/``
(the weights each held-out check measured); and at the end ``SUMMARY.md``
and ``best-weights.json``.

**Stopping.** It stops by itself once ``--hours`` (wall-clock, counting any
earlier sessions of the same run) have passed, finishing the generation in
hand, then measures the final weights on the held-out tables and writes
``SUMMARY.md``. ``touch runs/evolve-<name>/STOP`` stops it the same way
early. If it's killed, ``--resume`` carries on from the last checkpoint and
gives exactly the games it would have played (tests/test_evolve.py).

Batches of games use at most 6 worker processes (CLAUDE.md section 9), one
pool for the whole run; each loads the precomputed odds table
(scripts/build_odds.py) if it's there. Run it from the project folder:

    python training/evolve.py --name overnight --hours 6
    python training/evolve.py --name overnight --resume
    python training/evolve.py --name pilot --popsize 8 --games 96 --generations 2 --heldout-every 1 --heldout-seeds 14 --heldout-greedy-seeds 14
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import os
import pickle
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# cma warns that matplotlib is missing (only its plotting needs it): expected.
warnings.filterwarnings("ignore", message="Could not import matplotlib", category=UserWarning)
import cma  # noqa: E402

import numpy as np  # noqa: E402

from bots.features import FEATURE_GROUPS, FEATURE_NAMES  # noqa: E402
from bots.heuristic_bot import DEFAULT_M5S1, DEFAULT_M5S2, HeuristicBot, check_weights, save_weights  # noqa: E402
from engine.game import finishing_order, play_game, winner  # noqa: E402
from engine.rules import RuleSet  # noqa: E402
from eval.league import SPARRING  # noqa: E402
from eval.scoring import PLACEMENT_POINTS, placement_points  # noqa: E402
from eval.tournament import DEFAULT_WORKERS, Z95, make_bot, mean_interval, use_odds_table, wilson_interval  # noqa: E402

#: Weights near 0 move on this scale (see the module docstring).
MIN_SCALE = 0.5
#: The first training seed.
TRAIN_SEED = 1_000_000
#: The tables of a generation, as a repeating pattern of 8 games:
#: self-play 2, hall of fame 1, sparring 4, GreedyBots 1.
MIX = ("sparring", "self", "sparring", "greedy", "sparring", "hall", "sparring", "self")
#: The sparring lineups: every way to choose 5 of the 8.
LINEUPS = list(itertools.combinations(SPARRING, 5))
NUM_PLAYERS = 6

CHECKPOINT = "checkpoint.pkl"
STOP_FILE = "STOP"


# ---- Weights as a vector -------------------------------------------------------------------


def to_vector(weights) -> np.ndarray:
    """Weights (a dict) as a vector in feature order (missing ones 0)."""
    checked = check_weights(weights)
    return np.array([checked[name] for name in FEATURE_NAMES], dtype=float)


def from_vector(x) -> dict[str, float]:
    """A vector in feature order as weights."""
    x = np.asarray(x, dtype=float)
    if x.shape != (len(FEATURE_NAMES),):
        raise ValueError(f"a weight vector has {len(FEATURE_NAMES)} numbers, not {x.shape}")
    return check_weights({name: float(v) for name, v in zip(FEATURE_NAMES, x)})


def scales(start) -> np.ndarray:
    """How far one unit of the search moves each weight."""
    return np.maximum(np.abs(to_vector(start)), MIN_SCALE)


def decode(z, start) -> dict[str, float]:
    """The weights at search point ``z`` (scaled coordinates around ``start``)."""
    return from_vector(to_vector(start) + np.asarray(z, dtype=float) * scales(start))


def encode(weights, start) -> np.ndarray:
    """The search point of ``weights``."""
    return (to_vector(weights) - to_vector(start)) / scales(start)


# ---- Games ----------------------------------------------------------------------------------


def play_job(job: tuple) -> tuple:
    """Play one game: ``job`` is ``(key, weights, seat, seed, others,
    rules)``, ``others`` the five opponents (bot names or weight dicts) in
    the order eval/league.py seats a lineup. Returns ``(key, points,
    position, rounds, draw)``."""
    key, weights, seat, seed, others, rules = job
    children = np.random.SeedSequence(seed).spawn(NUM_PLAYERS * NUM_PLAYERS)
    players = []
    for p in range(NUM_PLAYERS):
        rng = np.random.default_rng(children[NUM_PLAYERS * seat + p])
        spec = weights if p == seat else others[(p - seat) % NUM_PLAYERS - 1]
        players.append(HeuristicBot(spec, rng) if isinstance(spec, dict) else make_bot(spec, rng))
    state, _ = play_game(rules, players, np.random.default_rng(seed))
    position = finishing_order(state).index(seat) + 1
    return key, placement_points(position, NUM_PLAYERS), position, int(state.round), winner(state) is None


def opponents(kind: str, seed: int, best: dict, hall: list) -> list:
    """The five opponents at a table of ``kind`` for ``seed``."""
    if kind == "self":
        return [best] * 5
    if kind == "hall":
        picks = np.random.default_rng([seed, 7]).integers(len(hall), size=5)
        return [hall[int(i)] for i in picks]
    if kind == "sparring":
        # Sparring games are every other game (MIX), so their seeds go up in
        # twos: halving them goes through every lineup in turn.
        return list(LINEUPS[(seed // 2) % len(LINEUPS)])
    if kind == "greedy":
        return ["greedy"] * 5
    raise ValueError(f"unknown table {kind!r}")


def generation_games(generation: int, games: int) -> list[tuple[str, int, int]]:
    """``(table, seed, seat)`` for each game of a generation: the tables go
    round ``MIX`` and the seat moves on after each round of it, so every
    kind of table meets every seat once in 6 x 8 = 48 games."""
    first = TRAIN_SEED + generation * games
    return [(MIX[i % len(MIX)], first + i, (i // len(MIX)) % NUM_PLAYERS) for i in range(games)]


class Runner:
    """Plays batches of games on at most ``workers`` processes (one pool,
    kept for the whole run), returning results in job order."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self.pool = None
        if workers > 1:
            self.pool = multiprocessing.Pool(workers, initializer=use_odds_table)
        else:
            use_odds_table()

    def play(self, jobs: list) -> list:
        if self.pool is None:
            results = [play_job(j) for j in jobs]
        else:
            results = list(self.pool.imap_unordered(play_job, jobs, chunksize=1))
        order = {j[0]: i for i, j in enumerate(jobs)}
        return sorted(results, key=lambda r: order[r[0]])

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


# ---- Held-out tables -------------------------------------------------------------------------


def heldout_jobs(weights: dict, seeds: int, greedy_seeds: int, rules) -> list:
    """The held-out games: the sparring tables for seeds 0 to ``seeds - 1``
    (each rotated through all six seats, as eval/league.py --candidate) and
    five GreedyBots for seeds 0 to ``greedy_seeds - 1`` (as
    eval/tournament.py)."""
    jobs = []
    for seed in range(seeds):
        for seat in range(NUM_PLAYERS):
            jobs.append((("sparring", seed, seat), weights, seat, seed, list(LINEUPS[seed % len(LINEUPS)]), rules))
    for seed in range(greedy_seeds):
        for seat in range(NUM_PLAYERS):
            jobs.append((("greedy", seed, seat), weights, seat, seed, ["greedy"] * 5, rules))
    return jobs


def summarise_table(results: list) -> dict:
    """Placement score (95% CI), win rate (95% Wilson CI), finishing
    position, rounds and draws of a list of play_job results."""
    points = [r[1] for r in results]
    positions = [r[2] for r in results]
    n = len(results)
    wins = sum(p == 1 and not r[4] for p, r in zip(positions, results))
    score, low, high = mean_interval(points)
    wlo, whi = wilson_interval(wins, n)
    return {
        "games": n,
        "placement_score": score,
        "placement_score_ci95": [low, high],
        "win_rate": wins / n,
        "win_rate_ci95": [wlo, whi],
        "average_position": float(np.mean(positions)),
        "average_rounds": float(np.mean([r[3] for r in results])),
        "draws": sum(r[4] for r in results),
    }


def evaluate_heldout(runner: Runner, weights: dict, config: dict, rules) -> dict:
    jobs = heldout_jobs(weights, config["heldout_seeds"], config["heldout_greedy_seeds"], rules)
    start = time.perf_counter()
    results = runner.play(jobs)
    by_kind = {kind: [r for r in results if r[0][0] == kind] for kind in ("sparring", "greedy")}
    tables = {kind: summarise_table(rs) for kind, rs in by_kind.items() if rs}
    both = [t["placement_score"] for t in tables.values()]
    return {"tables": tables, "score": float(np.mean(both)), "seconds": time.perf_counter() - start}


# ---- The run ---------------------------------------------------------------------------------


def default_config(name: str, **changes) -> dict:
    config = {
        "name": name,
        "seed": 20261209,
        # Chosen from a pilot (CLAUDE.md decisions log, 2026-12-09): 16 is
        # CMA-ES's own default for 68 weights (4 + 3 ln n); 16 x 576 games
        # play in about 10-11 minutes on 6 workers; at step size 0.3 the
        # pilot's candidates mostly broke the bot.
        "popsize": 16,
        "games": 576,
        "sigma": 0.2,
        "hours": 6.0,
        "generations": None,
        "heldout_every": 3,
        "heldout_seeds": 112,
        "heldout_greedy_seeds": 100,
        "workers": DEFAULT_WORKERS,
        "max_rounds": None,
    }
    for key, value in changes.items():
        if key not in config:
            raise ValueError(f"unknown setting {key!r}")
        if value is not None or key in ("generations", "max_rounds"):
            config[key] = value
    return config


def rules_for(config: dict) -> RuleSet:
    return RuleSet() if config.get("max_rounds") is None else RuleSet(max_rounds=config["max_rounds"])


def new_state(config: dict) -> dict:
    start = check_weights(DEFAULT_M5S2)
    n = len(FEATURE_NAMES)
    es = cma.CMAEvolutionStrategy(
        np.zeros(n),
        config["sigma"],
        {
            "popsize": config["popsize"],
            "seed": config["seed"],
            "verbose": -9,
            "verb_log": 0,
            "verb_disp": 0,
            "maxiter": 10**9,
            "tolfun": 0,
            "tolx": 0,
            "tolflatfitness": 10**9,
            "tolstagnation": 10**9,
        },
    )
    return {
        "version": 1,
        "config": config,
        "start": start,
        "es": es,
        "np_random": np.random.get_state(),
        "generation": 0,
        "hall": [start, check_weights(DEFAULT_M5S1)],
        "history": [],
        "heldout": [],
        "elapsed": 0.0,
        "games_played": 0,
    }


def save_checkpoint(folder: Path, state: dict) -> None:
    state["np_random"] = np.random.get_state()
    data = pickle.dumps(state)
    tmp = folder / (CHECKPOINT + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, folder / CHECKPOINT)
    copies = folder / "checkpoints"
    copies.mkdir(exist_ok=True)
    (copies / f"gen-{state['generation']:04d}.pkl").write_bytes(data)


def load_checkpoint(folder: Path) -> dict:
    state = pickle.loads((folder / CHECKPOINT).read_bytes())
    np.random.set_state(state["np_random"])
    return state


def log(folder: Path, text: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)


def run_generation(state: dict, runner: Runner, rules) -> dict:
    """Ask CMA-ES for candidates, play their games, tell it the fitness."""
    config, start, es = state["config"], state["start"], state["es"]
    gen = state["generation"]
    began = time.perf_counter()
    zs = es.ask()
    candidates = [decode(z, start) for z in zs]
    best = decode(es.mean, start)
    plan = generation_games(gen, config["games"])
    jobs = []
    for c, weights in enumerate(candidates):
        for i, (kind, seed, seat) in enumerate(plan):
            jobs.append(((c, i), weights, seat, seed, opponents(kind, seed, best, state["hall"]), rules))
    results = runner.play(jobs)
    fitness = []
    by_kind = {kind: [] for kind in dict.fromkeys(MIX)}
    for c in range(len(candidates)):
        mine = [r for r in results if r[0][0] == c]
        fitness.append(float(np.mean([r[1] for r in mine])))
        for r in mine:
            by_kind[plan[r[0][1]][0]].append(r[1])
    es.tell(zs, [-f for f in fitness])
    seconds = time.perf_counter() - began
    entry = {
        "generation": gen,
        "candidates": len(candidates),
        "games": len(results),
        "best_fitness": max(fitness),
        "mean_fitness": float(np.mean(fitness)),
        "fitness": fitness,
        "by_table": {k: float(np.mean(v)) for k, v in by_kind.items() if v},
        "rounds": float(np.mean([r[3] for r in results])),
        "draws": int(sum(r[4] for r in results)),
        "draw_rate": float(np.mean([r[4] for r in results])),
        "sigma": float(es.sigma),
        "seconds": seconds,
        "games_per_second": len(results) / seconds if seconds > 0 else None,
    }
    state["history"].append(entry)
    state["games_played"] += len(results)
    state["generation"] = gen + 1
    return entry


def heldout_check(state: dict, runner: Runner, rules, folder: Path, label: str | None = None, scheduled: bool = True) -> dict:
    """Measure the current best on the held-out tables. A scheduled check
    (every ``heldout_every`` generations) also adds it to the hall of fame;
    the extra check when a run stops doesn't, so stopping and resuming
    trains exactly as running straight through. (The starting weights are
    in the hall of fame from the start.)"""
    gen = state["generation"]
    weights = state["start"] if gen == 0 and label == "start" else decode(state["es"].mean, state["start"])
    result = evaluate_heldout(runner, weights, state["config"], rules)
    entry = {"generation": gen, "label": label or f"gen-{gen:04d}", **result, "weights": weights}
    state["heldout"].append(entry)
    if label != "start" and scheduled:
        state["hall"].append(weights)
    (folder / "weights").mkdir(exist_ok=True)
    save_weights(weights, folder / "weights" / f"{entry['label']}.json", name=entry["label"])
    return entry


def describe_heldout(entry: dict) -> str:
    parts = []
    for kind, t in entry["tables"].items():
        lo, hi = t["placement_score_ci95"]
        parts.append(f"{kind} {t['placement_score']:+.2f} ({lo:+.2f} to {hi:+.2f}), win {t['win_rate']:.1%}, draws {t['draws']}")
    return f"held-out {entry['label']}: " + "; ".join(parts) + f" ({entry['seconds']:.0f} s)"


def should_stop(state: dict, folder: Path, session_start: float) -> str | None:
    config = state["config"]
    if config.get("generations") is not None and state["generation"] >= config["generations"]:
        return f"{config['generations']} generations done"
    elapsed = state["elapsed"] + (time.perf_counter() - session_start)
    if elapsed >= config["hours"] * 3600:
        return f"{config['hours']:g} hours used"
    if (folder / STOP_FILE).exists():
        return f"{STOP_FILE} file found"
    return None


def evolve(
    folder: Path, config: dict | None = None, resume: bool = False, hours: float | None = None, generations: int | None = None
) -> dict:
    """Run (or carry on with) the evolution in ``folder``; returns the final
    state. On resuming, ``hours`` and ``generations`` can change when to stop."""
    folder = Path(folder)
    if resume:
        state = load_checkpoint(folder)
        if hours is not None:
            state["config"]["hours"] = hours
        if generations is not None:
            state["config"]["generations"] = generations
    else:
        if (folder / CHECKPOINT).exists():
            raise FileExistsError(f"{folder} already holds a run: use --resume, or another --name")
        folder.mkdir(parents=True, exist_ok=True)
        state = new_state(config)
        (folder / "config.json").write_text(json.dumps(state["config"], indent=1) + "\n")
    config = state["config"]
    rules = rules_for(config)
    session_start = time.perf_counter()
    runner = Runner(config["workers"])
    try:
        if not state["heldout"]:
            entry = heldout_check(state, runner, rules, folder, label="start")
            log(folder, describe_heldout(entry))
            draw_chart(folder, state)
            state["elapsed"] += time.perf_counter() - session_start
            session_start = time.perf_counter()
            save_checkpoint(folder, state)
        while (reason := should_stop(state, folder, session_start)) is None:
            entry = run_generation(state, runner, rules)
            with open(folder / "history.jsonl", "a") as f:
                f.write(json.dumps({k: v for k, v in entry.items()}) + "\n")
            log(
                folder,
                f"generation {entry['generation']}: best {entry['best_fitness']:+.2f}, mean {entry['mean_fitness']:+.2f}, "
                f"tables {', '.join(f'{k} {v:+.2f}' for k, v in entry['by_table'].items())}; "
                f"{entry['rounds']:.1f} rounds a game, {entry['draw_rate']:.1%} draws, sigma {entry['sigma']:.3f}; "
                f"{entry['games']} games in {entry['seconds']:.0f} s ({entry['games_per_second']:.1f}/s)",
            )
            if state["generation"] % config["heldout_every"] == 0:
                held = heldout_check(state, runner, rules, folder)
                log(folder, describe_heldout(held))
                with open(folder / "heldout.jsonl", "a") as f:
                    f.write(json.dumps({k: v for k, v in held.items() if k != "weights"}) + "\n")
            draw_chart(folder, state)
            state["elapsed"] += time.perf_counter() - session_start
            session_start = time.perf_counter()
            save_checkpoint(folder, state)
        log(folder, f"stopping: {reason}")
        if state["heldout"][-1]["generation"] != state["generation"]:
            held = heldout_check(state, runner, rules, folder, scheduled=False)
            log(folder, describe_heldout(held))
            with open(folder / "heldout.jsonl", "a") as f:
                f.write(json.dumps({k: v for k, v in held.items() if k != "weights"}) + "\n")
            state["elapsed"] += time.perf_counter() - session_start
            session_start = time.perf_counter()
            save_checkpoint(folder, state)
        draw_chart(folder, state)
        write_summary(folder, state, reason)
    finally:
        runner.close()
    return state


# ---- The chart and the summary ---------------------------------------------------------------


def draw_chart(folder: Path, state: dict) -> None:
    """progress.svg: training fitness (best and mean of each generation) and
    the held-out placement scores with 95% intervals, by generation."""
    history, heldout = state["history"], state["heldout"]
    width, height, left, right, top, bottom = 760, 420, 60, 170, 30, 50
    pw, ph = width - left - right, height - top - bottom
    gens = max([h["generation"] + 1 for h in history] + [e["generation"] for e in heldout] + [1])
    values = [h["best_fitness"] for h in history] + [h["mean_fitness"] for h in history]
    for e in heldout:
        for t in e["tables"].values():
            values += t["placement_score_ci95"]
    lo = math.floor(min(values + [0]) - 0.5)
    hi = math.ceil(max(values + [0]) + 0.5)

    def x(g):
        return left + pw * g / gens

    def y(v):
        return top + ph * (hi - v) / (hi - lo)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{left}" y="18" font-size="14">Evolving the champion ({state["config"]["name"]}): placement score by generation</text>',
    ]
    for v in range(lo, hi + 1):
        if (hi - lo) > 12 and v % 2:
            continue
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{"#999" if v == 0 else "#e5e5e5"}"/>')
        out.append(f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:+d}</text>')
    step = max(1, gens // 10)
    for g in range(0, gens + 1, step):
        out.append(f'<text x="{x(g):.1f}" y="{top + ph + 18}" text-anchor="middle">{g}</text>')
    out.append(f'<text x="{left + pw / 2}" y="{height - 10}" text-anchor="middle">generation</text>')

    def line(points, colour, dash=""):
        if len(points) >= 2:
            d = " ".join(f"{x(g):.1f},{y(v):.1f}" for g, v in points)
            out.append(f'<polyline points="{d}" fill="none" stroke="{colour}" stroke-width="2" {dash}/>')
        for g, v in points:
            out.append(f'<circle cx="{x(g):.1f}" cy="{y(v):.1f}" r="2.5" fill="{colour}"/>')

    line([(h["generation"] + 1, h["best_fitness"]) for h in history], "#c8a2d6", 'stroke-dasharray="4 3"')
    line([(h["generation"] + 1, h["mean_fitness"]) for h in history], "#7b4fa0")
    colours = {"sparring": "#1f77b4", "greedy": "#d95f02"}
    for kind, colour in colours.items():
        points = []
        for e in heldout:
            t = e["tables"].get(kind)
            if t:
                g, (a, b) = e["generation"], t["placement_score_ci95"]
                out.append(f'<line x1="{x(g):.1f}" x2="{x(g):.1f}" y1="{y(a):.1f}" y2="{y(b):.1f}" stroke="{colour}" stroke-width="1.5"/>')
                points.append((g, t["placement_score"]))
        line(points, colour)
    legend = [
        ("#c8a2d6", "training: best candidate"),
        ("#7b4fa0", "training: mean candidate"),
        ("#1f77b4", "held out: sparring tables"),
        ("#d95f02", "held out: v 5 GreedyBots"),
    ]
    for i, (colour, text) in enumerate(legend):
        ly = top + 10 + 20 * i
        out.append(f'<line x1="{left + pw + 12}" x2="{left + pw + 32}" y1="{ly}" y2="{ly}" stroke="{colour}" stroke-width="2"/>')
        out.append(f'<text x="{left + pw + 38}" y="{ly + 4}">{text}</text>')
    out.append(
        f'<text x="{left + pw + 12}" y="{top + 105}" font-size="11" fill="#555">held out: 95% intervals;</text>'
        f'<text x="{left + pw + 12}" y="{top + 120}" font-size="11" fill="#555">training tables differ</text>'
        f'<text x="{left + pw + 12}" y="{top + 135}" font-size="11" fill="#555">each generation</text>'
    )
    out.append("</svg>")
    (folder / "progress.svg").write_text("\n".join(out) + "\n")


def _fmt(t: dict) -> str:
    lo, hi = t["placement_score_ci95"]
    wlo, whi = t["win_rate_ci95"]
    return (
        f"{t['placement_score']:+.2f} ({lo:+.2f} to {hi:+.2f}) | {t['win_rate']:.1%} ({wlo:.1%} to {whi:.1%}) | "
        f"{t['average_position']:.2f} | {t['average_rounds']:.1f} | {t['draws']} of {t['games']}"
    )


def write_summary(folder: Path, state: dict, reason: str) -> None:
    """SUMMARY.md and best-weights.json."""
    config, history, heldout = state["config"], state["history"], state["heldout"]
    start_entry = heldout[0]
    best_entry = max(heldout, key=lambda e: (e["score"], -e["generation"]))
    final_entry = heldout[-1]
    best = best_entry["weights"]
    save_weights(
        best,
        folder / "best-weights.json",
        name="champion",
        about=f"Evolved by training/evolve.py, run {config['name']}: the weights with the best held-out placement score ({best_entry['label']}).",
    )
    start = state["start"]
    scale = scales(start)
    changes = sorted(
        ((abs(best[n] - start[n]) / s, n, start[n], best[n]) for n, s in zip(FEATURE_NAMES, scale)),
        reverse=True,
    )
    hours = state["elapsed"] / 3600
    lines = [
        f"# Evolution run `{config['name']}`",
        "",
        f"Stopped because: {reason}. {state['generation']} generations in {hours:.2f} hours, "
        f"{state['games_played']:,} training games (population {config['popsize']}, {config['games']} games per candidate "
        f"per generation, step size {config['sigma']} to start, {config['workers']} workers). "
        f"Finished {datetime.now(timezone.utc).isoformat(timespec='seconds')} on {platform.platform()}.",
        "",
        "Nothing from this run has been promoted or committed. To make the best weights the champion, copy "
        "`best-weights.json` to `models/champion.json` (after checking them).",
        "",
        "## Held-out tables",
        "",
        f"Seeds from 0, never used in training: the sparring tables ({config['heldout_seeds']} seeds x 6 seats, as "
        f"`eval/league.py --candidate`) and five GreedyBots ({config['heldout_greedy_seeds']} seeds x 6 seats, as "
        "`eval/tournament.py`). Placement score (chance 0) with 95% interval, win rate (chance 16.7%) with 95% "
        "interval, average finishing position, rounds a game, draws.",
        "",
        "| Weights | Table | Placement score | Win rate | Position | Rounds | Draws |",
        "|---|---|---|---|---|---|---|",
    ]
    shown = [start_entry] + [e for e in (best_entry, final_entry) if e is not start_entry]
    shown = list({id(e): e for e in shown}.values())
    for e in shown:
        tag = "start (hand-set DEFAULT_M5S2)" if e is start_entry else e["label"]
        if e is best_entry and e is not start_entry:
            tag += " (best)"
        if e is final_entry and e is not start_entry:
            tag += " (final)"
        for kind, t in e["tables"].items():
            lines.append(f"| {tag} | {kind} | {_fmt(t)} |")
    lines += [
        "",
        f"Best: **{best_entry['label']}**, chosen as the highest average of the two held-out scores "
        f"({best_entry['score']:+.2f}, against {start_entry['score']:+.2f} for the starting weights). Choosing the best of "
        f"{len(heldout)} checks on the same held-out games flatters it a little; confirm it on fresh seeds "
        "(e.g. `eval/league.py --candidate weights:runs/evolve-" + config["name"] + "/best-weights.json --seeds 168 --first-seed 2000`).",
        "",
        "Every held-out check:",
        "",
        "| Check | Generation | Sparring | v GreedyBots | Average |",
        "|---|---|---|---|---|",
    ]
    for e in heldout:
        s, g = (e["tables"].get(kind, {}).get("placement_score") for kind in ("sparring", "greedy"))
        s, g = ("–" if v is None else f"{v:+.2f}" for v in (s, g))
        lines.append(f"| {e['label']} | {e['generation']} | {s} | {g} | {e['score']:+.2f} |")
    lines += [
        "",
        "## Training",
        "",
        "| Generation | Best | Mean | Rounds | Draws | Step size | Minutes |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in history:
        lines.append(
            f"| {h['generation']} | {h['best_fitness']:+.2f} | {h['mean_fitness']:+.2f} | {h['rounds']:.1f} | "
            f"{h['draw_rate']:.1%} | {h['sigma']:.3f} | {h['seconds'] / 60:.1f} |"
        )
    lines += [
        "",
        "Training fitness is each candidate's mean placement score at that generation's tables (which change every "
        "generation, and include self-play against the current best), so it isn't comparable between generations; the "
        "held-out scores are. See `progress.svg`.",
        "",
        "## Weights that changed most",
        "",
        "In steps of the search (the change over max(|start|, 0.5)), best weights against the starting weights:",
        "",
        "| Feature | Group | Start | Best | Change in steps |",
        "|---|---|---|---|---|",
    ]
    for steps, name, a, b in changes[:20]:
        lines.append(f"| {name} | {FEATURE_GROUPS[name]} | {a:+.3f} | {b:+.3f} | {steps:.2f} |")
    lines += [
        "",
        "## Best weights",
        "",
        "Also in `best-weights.json`, in the weights file format (`bots.heuristic_bot.load_weights`):",
        "",
        "```json",
        json.dumps({name: round(best[name], 6) for name in FEATURE_NAMES}, indent=1),
        "```",
        "",
    ]
    (folder / "SUMMARY.md").write_text("\n".join(lines))


# ---- Command line ----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="the run's name: files go in runs/evolve-<name>/")
    parser.add_argument("--resume", action="store_true", help="carry on from the run's last checkpoint")
    parser.add_argument("--hours", type=float, help="stop after this many hours in all (default 6)")
    parser.add_argument("--generations", type=int, help="or stop after this many generations")
    parser.add_argument("--popsize", type=int, help="candidates per generation (default 16)")
    parser.add_argument("--games", type=int, help="games per candidate per generation, best a multiple of 48 (default 576)")
    parser.add_argument("--sigma", type=float, help="starting step size (default 0.2)")
    parser.add_argument("--seed", type=int, help="the search's random seed")
    parser.add_argument("--heldout-every", type=int, help="generations between held-out checks (default 3)")
    parser.add_argument("--heldout-seeds", type=int, help="held-out sparring seeds (default 112)")
    parser.add_argument("--heldout-greedy-seeds", type=int, help="held-out GreedyBot seeds (default 100)")
    parser.add_argument("--workers", type=int, help=f"processes (default {DEFAULT_WORKERS}, at most 6 on my Mac)")
    parser.add_argument("--max-rounds", type=int, help="a shorter draw limit (for quick tests only)")
    args = parser.parse_args()
    folder = ROOT / "runs" / f"evolve-{args.name}"
    if args.resume:
        log(folder, f"resuming run {args.name}")
        evolve(folder, resume=True, hours=args.hours, generations=args.generations)
        return
    config = default_config(
        args.name,
        hours=args.hours,
        generations=args.generations,
        popsize=args.popsize,
        games=args.games,
        sigma=args.sigma,
        seed=args.seed,
        heldout_every=args.heldout_every,
        heldout_seeds=args.heldout_seeds,
        heldout_greedy_seeds=args.heldout_greedy_seeds,
        workers=args.workers,
        max_rounds=args.max_rounds,
    )
    log(folder, f"starting run {args.name}: {json.dumps(config)}")
    evolve(folder, config)


if __name__ == "__main__":
    main()
