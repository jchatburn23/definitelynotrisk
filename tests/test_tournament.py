"""eval/tournament.py: confidence intervals, seat rotation and seeding."""

import math

import numpy as np
import pytest

from bots.greedy_bot import GreedyBot
from bots.random_bot import RandomBot, random_bots
from engine.game import play_game, winner
from engine.rules import RuleSet
from eval.tournament import Z95, make_players, mean_interval, play_one, run_tournament, wilson_interval

# ---- Wilson interval ---------------------------------------------------------------------

# Newcombe (1998), "Two-sided confidence intervals for the single proportion:
# comparison of seven methods", Statistics in Medicine 17: 857-872, Table II,
# method 3 (Wilson score interval without continuity correction).
NEWCOMBE = [
    (81, 263, 0.2553, 0.3662),
    (15, 148, 0.0624, 0.1605),
    (0, 20, 0.0000, 0.1611),
    (1, 29, 0.0061, 0.1718),
]


@pytest.mark.parametrize("wins, games, low, high", NEWCOMBE)
def test_wilson_matches_published_values(wins, games, low, high):
    lo, hi = wilson_interval(wins, games)
    assert lo == pytest.approx(low, abs=5e-5) and hi == pytest.approx(high, abs=5e-5)


def test_wilson_closed_forms_at_the_edges():
    z2 = Z95**2
    for n in (1, 10, 600):
        assert wilson_interval(0, n) == pytest.approx((0.0, z2 / (n + z2)))
        assert wilson_interval(n, n) == pytest.approx((n / (n + z2), 1.0))
    lo, hi = wilson_interval(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=5e-5)
    assert lo + hi == pytest.approx(1.0)  # symmetric around 1/2


@pytest.mark.parametrize("wins, games", [(1, 6), (17, 100), (500, 3000), (2950, 3000)])
def test_wilson_bounds_are_where_the_score_test_is_just_significant(wins, games):
    """Each bound p solves (wins/games - p)^2 = z^2 p (1 - p) / games."""
    p_hat = wins / games
    for p in wilson_interval(wins, games):
        assert (p_hat - p) ** 2 == pytest.approx(Z95**2 * p * (1 - p) / games, rel=1e-9)


def test_wilson_needs_sensible_counts():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(4, 3)


def test_mean_interval():
    mean, lo, hi = mean_interval([1, 2, 3, 4, 5, 6])
    half = Z95 * math.sqrt(3.5) / math.sqrt(6)  # sample variance of 1..6 is 3.5
    assert mean == 3.5 and (lo, hi) == pytest.approx((3.5 - half, 3.5 + half))
    assert mean_interval([2]) == (2.0, 2.0, 2.0)


# ---- Seats and seeds ---------------------------------------------------------------------


def without_timing(summary):
    return [{k: v for k, v in g.items() if k != "seconds"} for g in summary["results"]]


def test_the_candidate_plays_once_from_every_seat_of_every_seed():
    s = run_tournament("greedy", "random", seeds=[3, 4], workers=1)
    assert s["games"] == 12
    for seed in (3, 4):
        games = [g for g in s["results"] if g["seed"] == seed]
        assert sorted(g["seat"] for g in games) == list(range(6))
        # The same deal and turn order in each, so it plays from every turn position once too.
        assert sorted(g["turn_position"] for g in games) == list(range(1, 7))
    assert [b["games"] for b in s["by_seat"]] == [2] * 6
    assert [b["games"] for b in s["by_turn_position"]] == [2] * 6
    assert sum(b["wins"] for b in s["by_seat"]) == sum(b["wins"] for b in s["by_turn_position"]) == s["wins"]


def test_the_candidate_sits_in_its_seat_and_the_field_everywhere_else():
    for seat in range(6):
        players = make_players("greedy", "random", seed=5, seat=seat)
        assert [type(p) for p in players] == [GreedyBot if p == seat else RandomBot for p in range(6)]


def rng_states(players):
    return [p.rng.bit_generator.state for p in players]


def test_the_seeds_dont_depend_on_the_candidate():
    for seat in range(6):
        with_greedy = rng_states(make_players("greedy", "random", seed=8, seat=seat))
        with_random = rng_states(make_players("random", "random", seed=8, seat=seat))
        assert with_greedy == with_random
    # Each seat of each game gets its own rng.
    every = [str(s) for seat in range(6) for s in rng_states(make_players("random", "random", seed=8, seat=seat))]
    assert len(set(every)) == 36


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_a_randombot_in_seat_0_against_randombots_is_random_games_game_seed(seed):
    rules = RuleSet()
    state, moves = play_game(rules, random_bots(seed, 6), np.random.default_rng(seed))
    game = play_one(("random", "random", seed, 0, rules))
    assert (game["winner"], game["rounds"], game["moves"]) == (winner(state), state.round, moves)


def test_the_same_seeds_give_the_same_results_on_any_number_of_cores():
    one = run_tournament("greedy", "random", seeds=range(2), workers=1)
    again = run_tournament("greedy", "random", seeds=range(2), workers=1)
    two = run_tournament("greedy", "random", seeds=range(2), workers=2)
    assert without_timing(one) == without_timing(again) == without_timing(two)
    for key in ("wins", "draws", "average_position", "average_rounds"):
        assert one[key] == again[key] == two[key]


def test_draws_are_counted_and_still_give_a_finishing_position():
    s = run_tournament("random", "random", seeds=[0], rules=RuleSet(max_rounds=2), workers=1)
    assert s["games"] == 6 and s["draws"] == 6 and s["wins"] == 0 and s["draw_rate"] == 1.0
    assert sorted(g["position"] for g in s["results"]) != [1] * 6
    assert all(1 <= g["position"] <= 6 and g["winner"] is None for g in s["results"])


def test_the_summary_adds_up():
    s = run_tournament("greedy", "greedy", seeds=[2, 9], workers=1)
    results = s["results"]
    assert s["wins"] == sum(g["won"] for g in results) and s["draws"] == sum(g["draw"] for g in results)
    assert s["win_rate"] == s["wins"] / 12
    assert s["win_rate_ci95"] == list(wilson_interval(s["wins"], 12))
    assert s["average_position"] == pytest.approx(np.mean([g["position"] for g in results]))
    for g in results:
        assert g["won"] == (g["winner"] == g["seat"]) and g["won"] == (g["position"] == 1 and not g["draw"])
    assert s["matchup"] == "GreedyBot v 5 GreedyBots"
    assert s["chance_win_rate"] == pytest.approx(1 / 6) and s["chance_average_position"] == 3.5


def test_unknown_bots_are_refused():
    with pytest.raises(ValueError, match="unknown bot"):
        run_tournament("clever", "random", seeds=[0], workers=1)


# ---- Weights files and the placement score -------------------------------------------------


def test_a_weights_file_plays_exactly_like_the_bot_with_those_weights(tmp_path):
    from bots.heuristic_bot import DEFAULT_M4, save_weights

    path = tmp_path / "m4_copy.json"
    save_weights(DEFAULT_M4, path, "m4_copy")
    rules = RuleSet(max_rounds=15)
    named = run_tournament("heuristic_m4", "greedy", seeds=[3], rules=rules, workers=1)
    from_file = run_tournament(f"weights:{path}", "greedy", seeds=[3], rules=rules, workers=1)
    assert [g["position"] for g in from_file["results"]] == [g["position"] for g in named["results"]]
    assert from_file["matchup"] == "HeuristicBot (m4_copy) v 5 GreedyBots"
    with pytest.raises((ValueError, OSError)):
        run_tournament(f"weights:{tmp_path / 'missing.json'}", "greedy", seeds=[0], workers=1)


def test_the_summary_leads_with_the_placement_score():
    from eval.scoring import placement_score

    s = run_tournament("greedy", "random", seeds=[4], workers=1)
    mean, low, high = placement_score([g["position"] for g in s["results"]])
    assert s["placement_score"] == mean and s["placement_score_ci95"] == [low, high]
    from eval.tournament import report

    assert "Placement score" in report(s).splitlines()[1]
