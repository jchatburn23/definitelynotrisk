"""eval/scoring.py: the placement score, the headline measure (CLAUDE.md
section 7), and working it out from saved runs."""

import json

import numpy as np
import pytest

from engine.rules import RuleSet
from eval.league import run_league
from eval.scoring import PLACEMENT_POINTS, format_score, placement_points, placement_score, scores_in_run, score_fields
from eval.tournament import Z95, run_tournament


def test_the_table_is_my_brief_and_sums_to_zero():
    assert PLACEMENT_POINTS == (12, 4, 1, -2, -5, -10)
    assert sum(PLACEMENT_POINTS) == 0  # chance scores 0
    assert list(PLACEMENT_POINTS) == sorted(PLACEMENT_POINTS, reverse=True)
    assert [placement_points(p) for p in range(1, 7)] == list(PLACEMENT_POINTS)


def test_other_table_sizes_have_no_score_and_positions_are_checked():
    assert placement_points(1, num_players=4) is None and placement_score([1, 2], num_players=4) is None
    with pytest.raises(ValueError):
        placement_points(7)
    assert placement_score([]) is None


def test_the_score_is_the_mean_with_a_95_percent_interval():
    positions = [1, 1, 2, 6, 3, 4]
    points = np.array([12, 12, 4, -10, 1, -2], dtype=float)
    mean, low, high = placement_score(positions)
    half = Z95 * points.std(ddof=1) / np.sqrt(len(points))
    assert mean == pytest.approx(points.mean()) and (low, high) == pytest.approx((mean - half, mean + half))
    assert placement_score([2]) == (4.0, 4.0, 4.0)
    assert format_score(2.414, 1.93, 2.891) == "+2.41 (+1.93 to +2.89)" and format_score(None) == "–"
    assert score_fields([1, 6]) == {"placement_score": 1.0, "placement_score_ci95": list(placement_score([1, 6])[1:])}


def test_the_tournament_records_each_games_points_and_their_average():
    s = run_tournament("greedy", "greedy", seeds=[0, 1, 2], workers=1)
    assert s["placement_score"] == pytest.approx(np.mean([PLACEMENT_POINTS[g["position"] - 1] for g in s["results"]]))
    assert all(g["points"] == PLACEMENT_POINTS[g["position"] - 1] for g in s["results"])


def test_scores_come_back_from_saved_runs(tmp_path):
    t = run_tournament("greedy", "random", seeds=[0], workers=1)
    (path := tmp_path / "t.json").write_text(json.dumps(t))
    (name, games, score), = scores_in_run(json.loads(path.read_text()))
    assert name == "GreedyBot v 5 RandomBots" and games == 6 and score[0] == pytest.approx(t["placement_score"])
    league = run_league([0], rules=RuleSet(max_rounds=6), workers=1, resamples=10)
    rows = {name: score for name, _, score in scores_in_run(league)}
    for b in league["bots"]:
        if b["games"]:
            assert rows[b["bot"]][0] == pytest.approx(b["placement_score"])
    # A league's six bots' points add up to 0 in every game.
    assert sum(b["placement_score"] * b["games"] for b in league["bots"] if b["games"]) == pytest.approx(0, abs=1e-9)
