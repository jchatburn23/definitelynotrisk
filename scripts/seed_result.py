"""Print the result of one random 6-player game, to check the web page.

Plays game number SEED the way scripts/random_games.py and the web page do:
the default RuleSet, the engine's rng ``default_rng(SEED)`` and six
RandomBots from ``random_bots(SEED, 6)``. The page
(http://127.0.0.1:8000/?seed=SEED) must show the same winner and finishing
order.

With ``--bots greedy`` or ``--bots heuristic``, seats 1 to 5 are GreedyBots
or HeuristicBots instead and seat 0 is still a RandomBot, every seat seeded
as before (``bridge.seat_bots``): the game the page's check mode plays with
``?bots=greedy&check=1``, a RandomBot making your moves. ``--bots mixed``
seats the five personalities, in the order the deal sets
(``bridge.seat_kinds``).

Then it times the same batch of games the page times (seeds 0 to 19), for
moves per second. It uses web/bridge.py's functions, so the Mac and the
browser run the very same Python.

Run it from the project folder:

    python scripts/seed_result.py            # seed 0
    python scripts/seed_result.py 7          # seed 7
    python scripts/seed_result.py --json     # JSON, in the form the page shows
    python scripts/seed_result.py 0 --bots heuristic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # engine and bots
sys.path.insert(0, str(ROOT / "web"))  # bridge.py, the page's Python

import numpy as np  # noqa: E402
from bridge import TABLE_KINDS, game_result, seat_bots, seat_kinds, speed_test, versions  # noqa: E402

from bots.random_bot import random_bots  # noqa: E402
from engine.game import play_game  # noqa: E402
from engine.rules import RuleSet  # noqa: E402

SPEED_FIRST_SEED = 0
SPEED_GAMES = 20  # web/app.js times the same batch


def seed_result(seed: int, bots: str = "random") -> dict:
    """Game ``seed`` with a RandomBot in seat 0 and ``bots`` in the others
    (all RandomBots by default, exactly as in random_games.py)."""
    rules = RuleSet()
    n = rules.num_players
    players = random_bots(seed, n) if bots == "random" else seat_bots(seed, seat_kinds(seed, 0, bots, "random", n))
    state, moves = play_game(rules, players, np.random.default_rng(seed))
    return game_result(seed, state, moves)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seed", type=int, nargs="?", default=0, help="game number (default 0)")
    parser.add_argument("--speed-games", type=int, default=SPEED_GAMES, help="games to time (default 20; 0 skips)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.add_argument("--bots", default="random", choices=TABLE_KINDS, help="the bots in seats 1 to 5 (default random)")
    args = parser.parse_args()

    result = seed_result(args.seed, args.bots)
    speed = json.loads(speed_test(SPEED_FIRST_SEED, args.speed_games)) if args.speed_games > 0 else None
    if speed:
        speed["moves_per_second"] = round(speed["moves"] / speed["seconds"])
    info = json.loads(versions())

    if args.json:
        print(json.dumps({"result": result, "speed": speed, "versions": info}))
        return
    others = {"greedy": "GreedyBots", "heuristic": "HeuristicBots", "mixed": "mixed personalities"}.get(args.bots)
    table = f", a RandomBot in seat 0 v 5 {others}" if others else ""
    print(f"Seed {result['seed']}{table} (Python {info['python']}, numpy {info['numpy']})")
    if result["winner"] is None:
        print(f"Draw after {result['rounds']} rounds")
    else:
        print(f"Winner: player {result['winner']}")
    print(f"Finishing order: {', '.join(map(str, result['finishing_order']))}")
    print(f"Turn order: {', '.join(map(str, result['turn_order']))}")
    print(f"Length: {result['rounds']} rounds, {result['turns']} turns, {result['moves']:,} moves")
    if speed:
        print(
            f"Speed: {speed['games']} games (seeds {SPEED_FIRST_SEED} to {SPEED_FIRST_SEED + speed['games'] - 1}), "
            f"{speed['moves']:,} moves in {speed['seconds']:.2f} s = {speed['moves_per_second']:,} moves/s"
        )


if __name__ == "__main__":
    main()
