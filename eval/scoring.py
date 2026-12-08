"""The placement score: the headline measure of how well a bot does (CLAUDE.md
section 7).

The AI's goal is the best finishing place it can get in 6-player FFA at any
table, not only wins. Each game gives points by finishing place (section
4.4, so a draw's order counts too):

    1st +12, 2nd +4, 3rd +1, 4th -2, 5th -5, 6th -10

The points add up to 0, so a bot no better than the others at its table
scores 0 on average (chance). Winning counts most, and finishing low is
punished: a bot that survives to 3rd scores more than one that wins a
little more often but is often knocked out first.

``PLACEMENT_POINTS`` is the one place the table lives, so it's easy to
change. ``placement_score`` gives the average with its 95% confidence
interval (mean +/- 1.96 standard errors, like the average finishing
position in eval/tournament.py). It's only defined for 6 players.

Run it on saved runs to work out their placement scores without replaying
any game:

    python eval/scoring.py runs/tournament-greedy-vs-random.json runs/league-m4s4.json

It reads eval/tournament.py's and eval/league.py's JSON and eval/style.py's
(one tournament per candidate). numpy only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so `eval` imports when run as a script

import numpy as np  # noqa: E402

#: Points for finishing 1st, 2nd, ... 6th in a 6-player game.
PLACEMENT_POINTS: tuple[int, ...] = (12, 4, 1, -2, -5, -10)

#: z for a two-sided 95% confidence interval.
_Z95 = 1.959963984540054


def placement_points(position: int, num_players: int = 6) -> int | None:
    """Points for finishing in ``position`` (1 is first); None if the table
    isn't for ``num_players`` players."""
    if num_players != len(PLACEMENT_POINTS):
        return None
    if not 1 <= position <= num_players:
        raise ValueError(f"position must be 1 to {num_players}, not {position}")
    return PLACEMENT_POINTS[position - 1]


def placement_score(positions, num_players: int = 6) -> tuple[float, float, float] | None:
    """``(mean, low, high)``: the average placement score of games finished
    in ``positions`` and its 95% confidence interval; None with no games or
    a table that isn't for ``num_players`` players."""
    points = [placement_points(p, num_players) for p in positions]
    if not points or points[0] is None:
        return None
    x = np.asarray(points, dtype=float)
    mean = float(x.mean())
    if len(x) == 1:
        return mean, mean, mean
    half = _Z95 * float(x.std(ddof=1)) / np.sqrt(len(x))
    return mean, mean - half, mean + half


def score_fields(positions, num_players: int = 6) -> dict:
    """``{"placement_score", "placement_score_ci95"}`` for a summary."""
    got = placement_score(positions, num_players)
    if got is None:
        return {"placement_score": None, "placement_score_ci95": [None, None]}
    return {"placement_score": got[0], "placement_score_ci95": [got[1], got[2]]}


def format_score(mean: float | None, low: float | None = None, high: float | None = None) -> str:
    """"+2.41 (+1.93 to +2.89)", or "–" when there's no score."""
    if mean is None:
        return "–"
    if low is None:
        return f"{mean:+.2f}"
    return f"{mean:+.2f} ({low:+.2f} to {high:+.2f})"


# ---- Saved runs ----------------------------------------------------------------------


def scores_in_run(data: dict) -> list[tuple[str, int, tuple]]:
    """``(bot, games, (mean, low, high))`` for each bot a saved run reports:
    a tournament's candidate, every bot of a league, every candidate of a
    style run."""
    if "runs" in data:  # eval/style.py: one tournament per candidate
        return [row for run in data["runs"].values() for row in scores_in_run(run)]
    n = data["rules"]["num_players"]
    if "pool" in data:  # eval/league.py
        rows = []
        for name in dict.fromkeys(name for g in data["results"] for name in g["seats"]):
            positions = [
                g["finishing_order"].index(p) + 1 for g in data["results"] for p in range(n) if g["seats"][p] == name
            ]
            rows.append((name, len(positions), placement_score(positions, n)))
        return rows
    positions = [g["position"] for g in data["results"]]
    return [(data["matchup"], len(positions), placement_score(positions, n))]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="saved tournament, league or style JSON files")
    args = parser.parse_args()
    for path in args.runs:
        data = json.loads(Path(path).read_text())
        print(path)
        for bot, games, score in scores_in_run(data):
            shown = format_score(*score) if score else "– (not a 6-player table)"
            print(f"  {bot}: {games:,} games, placement score {shown}")


if __name__ == "__main__":
    main()
