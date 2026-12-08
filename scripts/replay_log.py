"""Replay a game log downloaded from the game page, and check it.

The page's "Download game log (JSON)" button saves the seed, the rules and
every move of the game. This script sets the same game up from the seed,
applies every move with the engine's ``step()``, and checks that it ends in
exactly the state, and with the result, that the log recorded. Same seed plus
same moves must give the same game (ground rule 3).

Run it from the project folder:

    python scripts/replay_log.py ~/Downloads/game-0.json
    python scripts/replay_log.py game.json --quiet       # only the verdict

It exits with status 0 if the replay matches the log, and 1 if it doesn't
or a move is refused (it says which).

Logs saved before 2026-12-08 (version 1) may not replay: the rule for
trading after a knockout was fixed then. The script says so when that's the
likely reason (``OLD_LOG_VERSIONS`` in web/bridge.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # engine and bots
sys.path.insert(0, str(ROOT / "web"))  # bridge.py, which writes and reads the logs

from bridge import ReplayError, check_log  # noqa: E402


def describe_seat(log: dict, seat: int) -> str:
    return "you" if seat == log.get("human_seat") else f"Bot {seat}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path, help="a game log saved from the game page")
    parser.add_argument("--quiet", action="store_true", help="print only whether it matches")
    args = parser.parse_args(argv)

    try:
        log = json.loads(args.log.read_text())
    except (OSError, ValueError) as err:
        print(f"Couldn't read {args.log}: {err}")
        return 1
    try:
        check = check_log(log)
    except ReplayError as err:
        print(f"The replay failed: {err}")
        return 1
    except Exception as err:  # a log broken in a way the checks didn't foresee
        print(f"The replay failed: the log is broken or from another version ({type(err).__name__}: {err})")
        return 1

    ok = check["same_state"] and check["same_result"]
    if not args.quiet:
        made = log.get("made_with") or {}
        print(f"Game log: seed {log['seed']}, you in seat {log.get('human_seat')}, {check['actions']:,} moves")
        if made:
            print(f"Made with commit {made.get('commit', 'unknown')}, Pyodide {made.get('pyodide', '?')}")
        r = check["result"]
        if r is None:
            print("The log stops before the end of the game.")
        elif r["winner"] is None:
            print(f"Replayed: a draw after {r['rounds']} rounds")
        else:
            print(f"Replayed: {describe_seat(log, r['winner'])} won in round {r['rounds']}")
        if r is not None:
            print("Finishing order: " + ", ".join(describe_seat(log, p) for p in r["finishing_order"]))
        print(f"Same final state as the log: {'yes' if check['same_state'] else 'NO'}")
        print(f"Same result as the log: {'yes' if check['same_result'] else 'NO'}")
    print("The replay matches the log." if ok else "The replay does NOT match the log.")
    if check["note"]:
        print(check["note"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
