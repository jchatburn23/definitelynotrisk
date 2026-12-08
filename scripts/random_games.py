"""Play many random 6-player games to shake out engine bugs and measure speed.

Game ``i`` uses seed ``i``: the engine's rng (setup and dice) is
``default_rng(i)``, and each seat's RandomBot gets its own rng from
``SeedSequence(i)``. So any game can be replayed exactly from its number.

The first games are played one at a time in this process, to time one core
on its own. The rest are shared out over 6 worker processes (``--workers``;
on my Mac, batches of games use at most 6). Each finished game is checked,
and a summary is saved as JSON.

Run it from the project folder:

    python scripts/random_games.py                 # 10,000 games
    python scripts/random_games.py --games 200     # a quick timing run
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `engine` and `bots` import from the project folder

import numpy as np  # noqa: E402

from bots.random_bot import random_bots  # noqa: E402
from engine.game import finishing_order, play_game, winner  # noqa: E402
from engine.map_classic import NUM_TERRITORIES  # noqa: E402
from engine.rules import RuleSet  # noqa: E402

RULES = RuleSet()  # the app's 6-player FFA


def check_finished_game(state) -> None:
    """Raise AssertionError if a finished game isn't in a sound state."""
    n = state.num_players
    assert state.phase == "game_over", f"phase is {state.phase!r}"
    assert (state.armies >= 1).all(), "a territory has no armies"
    assert ((state.owners >= 0) & (state.owners < n)).all(), "a territory has an invalid owner"
    for p in state.eliminated:
        assert not (state.owners == p).any(), f"knocked-out player {p} still owns territory"
        assert state.hands[p] == (), f"knocked-out player {p} still holds cards"
    deck = sorted(sum(state.hands, ()) + state.draw_pile)
    full_deck = [] if state.rules.card_mode == "none" else list(range(NUM_TERRITORIES + state.rules.wild_cards))
    assert deck == full_deck, "cards don't add up to the full deck"
    champion = winner(state)
    if champion is None:
        assert state.round == state.rules.max_rounds, "a draw before the round limit"
    else:
        assert len(state.eliminated) == n - 1, "a winner but not everyone else knocked out"
    assert sorted(finishing_order(state)) == list(range(n)), "finishing order isn't every player once"


def play_one(seed: int) -> dict:
    """Play and check game number ``seed``. Never raises: errors are returned."""
    start = time.perf_counter()
    try:
        state, moves = play_game(RULES, random_bots(seed, RULES.num_players), np.random.default_rng(seed))
        check_finished_game(state)
        return {
            "seed": seed,
            "winner": winner(state),
            "rounds": state.round,
            "turns": state.turn,
            "moves": moves,
            "seconds": time.perf_counter() - start,
        }
    except Exception:
        return {"seed": seed, "error": traceback.format_exc(), "seconds": time.perf_counter() - start}


def summarise(results: list[dict], one_core: dict, all_cores: dict, workers: int) -> dict:
    ok = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]
    wins = sum(r["winner"] is not None for r in ok)

    def stats(key):
        values = [r[key] for r in ok]
        longest = max(ok, key=lambda r: r[key]) if ok else None
        return {
            "average": round(sum(values) / len(values), 1) if values else None,
            "longest": longest[key] if longest else None,
            "longest_seed": longest["seed"] if longest else None,
        }

    return {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rules": "RuleSet() defaults: 6-player FFA, fixed cards, Balanced Blitz, max_rounds 200",
        "players": "6 x RandomBot",
        "games": len(results),
        "errors": len(errors),
        "error_examples": [{"seed": r["seed"], "error": r["error"]} for r in errors[:5]],
        "wins": wins,
        "draws": len(ok) - wins,
        "draw_rate": round((len(ok) - wins) / len(ok), 4) if ok else None,
        "rounds": stats("rounds"),
        "turns": stats("turns"),
        "moves": stats("moves"),
        "games_per_second_one_core": round(one_core["games"] / one_core["seconds"], 1) if one_core["games"] else None,
        "games_per_second_all_cores": round(all_cores["games"] / all_cores["seconds"], 1) if all_cores["games"] else None,
        "timing": {
            "one_core": {"games": one_core["games"], "seconds": round(one_core["seconds"], 2)},
            "all_cores": {"games": all_cores["games"], "seconds": round(all_cores["seconds"], 2), "workers": workers},
        },
        "machine": {
            "cpus": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=10_000, help="how many games (default 10,000)")
    parser.add_argument("--one-core-games", type=int, default=50, help="games timed on one core first (default 50)")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1), help="processes for the rest (default 6: on my Mac, batches of games use at most 6)")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "random_games.json", help="where to save the summary")
    args = parser.parse_args()

    seeds = list(range(args.games))
    first, rest = seeds[: args.one_core_games], seeds[args.one_core_games :]

    start = time.perf_counter()
    results = [play_one(seed) for seed in first]
    one_core = {"games": len(first), "seconds": time.perf_counter() - start}
    print(f"{len(first)} games on one core in {one_core['seconds']:.1f} s", flush=True)

    start = time.perf_counter()
    with multiprocessing.Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(play_one, rest, chunksize=20), start=1):
            results.append(result)
            if i % 1000 == 0 or i == len(rest):
                print(f"{i} of {len(rest)} games on {args.workers} cores, {time.perf_counter() - start:.1f} s", flush=True)
    all_cores = {"games": len(rest), "seconds": time.perf_counter() - start}

    results.sort(key=lambda r: r["seed"])
    summary = summarise(results, one_core, all_cores, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "error_examples"}, indent=2))
    print(f"Saved to {args.out}")
    if summary["errors"]:
        print(f"{summary['errors']} games had errors; see error_examples in {args.out}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
