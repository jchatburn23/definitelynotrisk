"""eval/league.py: lineups, seats and seeds, the Bradley-Terry rating, and
results that repeat exactly on any number of workers."""

import itertools
from collections import Counter

import numpy as np
import pytest

from engine.rules import RuleSet
from eval.league import (
    ANCHOR,
    ANCHOR_RATING,
    CANDIDATE_TAG,
    POOL,
    SPARRING,
    bradley_terry,
    elo_ratings,
    league_table,
    lineups,
    make_league_players,
    pairwise,
    run_league,
    seat_names,
)
from eval.tournament import BOTS, DEFAULT_WORKERS, make_players

SHORT = RuleSet(max_rounds=6)  # short games: these tests are about the bookkeeping


def test_the_pool_is_the_nine_bots_and_every_lineup_is_six_different_ones():
    assert POOL == (
        "random", "greedy", "turtle", "heuristic",
        "heuristic_aggressive", "heuristic_turtle", "heuristic_good_neighbour",
        "heuristic_leader_basher", "heuristic_opportunist",
    )  # fmt: skip
    table = lineups(POOL)
    assert len(table) == 84 and len(set(table)) == 84
    assert all(len(set(lineup)) == 6 for lineup in table)


def test_84_seeds_in_a_row_seat_every_bot_and_every_pair_equally_often():
    for first in (0, 10000):
        tables = [seat_names(seed, 0) for seed in range(first, first + 84)]
        assert Counter(b for t in tables for b in t) == {b: 56 for b in POOL}
        pairs = Counter(frozenset(p) for t in tables for p in itertools.combinations(t, 2))
        assert len(pairs) == 36 and set(pairs.values()) == {35}


def test_each_seed_rotates_its_lineup_through_every_seat():
    rotations = [seat_names(5, r) for r in range(6)]
    for seat in range(6):
        assert sorted(r[seat] for r in rotations) == sorted(rotations[0])
    assert rotations[1] == rotations[0][-1:] + rotations[0][:-1]


def rng_states(players):
    return [p.rng.bit_generator.state for p in players]


def test_league_games_are_seeded_like_tournament_games():
    for seed, rotation in ((0, 0), (7, 3), (90, 5)):
        league = make_league_players(seed, rotation)
        tournament = make_players("random", "random", seed, rotation)
        assert rng_states(league) == rng_states(tournament)
        assert [type(p) for p in league] == [type(BOTS[n][0](np.random.default_rng(0))) for n in seat_names(seed, rotation)]


def test_pairwise_counts_who_finished_above_whom():
    game = {"seats": ["random", "greedy", "turtle", "heuristic", "heuristic_turtle", "heuristic_aggressive"], "finishing_order": [3, 1, 0, 5, 4, 2]}
    wins = pairwise([game], POOL)
    assert wins.sum() == 15
    i = POOL.index
    assert wins[i("heuristic"), i("greedy")] == 1 and wins[i("greedy"), i("heuristic")] == 0
    assert wins[i("turtle")].sum() == 0 and wins[:, i("turtle")].sum() == 5  # last: below everyone
    assert wins[i("heuristic")].sum() == 5


def test_bradley_terry_recovers_known_strengths():
    p = np.array([1.0, 2.0, 4.0, 0.5])
    wins = np.array([[0 if i == j else 1000 * p[i] / (p[i] + p[j]) for j in range(4)] for i in range(4)])
    est = bradley_terry(wins, prior=0)
    assert est / est[0] == pytest.approx(p / p[0], rel=1e-9)
    assert float(np.exp(np.log(est).mean())) == pytest.approx(1.0)


def test_the_prior_keeps_a_bot_that_never_finishes_above_anyone_finite():
    wins = np.array([[0, 10, 10], [5, 0, 5], [0, 0, 0]], dtype=float)
    est = bradley_terry(wins)
    assert np.all(np.isfinite(est)) and est[2] > 0 and est[2] < est[1] < est[0]


def test_elo_scale_and_anchor():
    pool = ["a", ANCHOR, "c"]
    r = elo_ratings(np.array([1.0, 10.0, 100.0]), pool)
    assert r == pytest.approx([ANCHOR_RATING - 400, ANCHOR_RATING, ANCHOR_RATING + 400])
    assert elo_ratings(np.array([1.0, 100.0]), ["a", "c"]) == pytest.approx([ANCHOR_RATING - 400, ANCHOR_RATING + 400])


def without_timing(s):
    keep = {k: v for k, v in s.items() if k not in ("date", "seconds", "workers", "games_per_second")}
    keep["results"] = [{k: v for k, v in g.items() if k != "seconds"} for g in s["results"]]
    return keep


def test_league_results_repeat_exactly_on_any_number_of_workers():
    one = run_league([0, 1], rules=SHORT, workers=1, resamples=50)
    again = run_league([0, 1], rules=SHORT, workers=1, resamples=50)
    two = run_league([0, 1], rules=SHORT, workers=2, resamples=50)
    assert without_timing(one) == without_timing(again) == without_timing(two)


def test_the_league_summary_adds_up():
    s = run_league([3], rules=SHORT, workers=1, resamples=20)
    assert s["games"] == 6 and s["lineups"] == 84
    played = {b["bot"]: b for b in s["bots"]}
    lineup = set(seat_names(3, 0))
    for name in POOL:
        assert played[name]["games"] == (6 if name in lineup else 0)
    for b in s["bots"]:
        if b["games"]:
            assert b["wins"] + b["draws"] <= b["games"]
            lo, hi = b["rating_ci95"]
            assert lo - 1e-6 <= b["rating"] <= hi + 1e-6
            assert b["style"]["games"] == b["games"]
    assert sum(b["wins"] for b in s["bots"]) == s["games"] - s["draws"]
    assert [b["rating"] for b in s["bots"]] == sorted((b["rating"] for b in s["bots"]), reverse=True)
    assert played[ANCHOR]["rating"] == pytest.approx(ANCHOR_RATING)
    assert sum(sum(row.values()) for row in s["finished_above"].values()) == 15 * s["games"]
    table = league_table(s)
    assert table.count("\n") == len(POOL) + 1


def test_bad_pools_are_refused():
    with pytest.raises(ValueError, match="unknown bot"):
        lineups(("random", "greedy", "turtle", "heuristic", "heuristic_turtle", "clever"))
    with pytest.raises(ValueError, match="only be in the pool once"):
        lineups(("random",) * 6)
    with pytest.raises(ValueError, match="at least 6"):
        lineups(("random", "greedy"))


def test_six_workers_by_default():
    import os

    assert DEFAULT_WORKERS == min(6, os.cpu_count() or 1) <= 6


# ---- A candidate at every table (tuning the champion) ----------------------------------


def test_the_sparring_partners_and_the_candidates_lineups():
    assert SPARRING == (
        "greedy",
        "turtle",
        "heuristic_m4",
        "heuristic_aggressive",
        "heuristic_turtle",
        "heuristic_good_neighbour",
        "heuristic_leader_basher",
        "heuristic_opportunist",
    )
    table = lineups(SPARRING, candidate="heuristic")
    assert len(table) == 56 and all(lineup[0] == "heuristic" and len(set(lineup)) == 6 for lineup in table)
    seen = Counter(name for lineup in table for name in lineup[1:])
    assert set(seen) == set(SPARRING) and set(seen.values()) == {35}


def test_the_candidate_sits_in_the_rotations_seat_with_the_same_seeding():
    for rotation in range(6):
        names = seat_names(7, rotation, SPARRING, candidate="heuristic")
        assert names[rotation] == "heuristic" and names.count("heuristic") == 1
    league = make_league_players(7, 2, SPARRING, candidate="heuristic")
    tournament = make_players("heuristic", "greedy", 7, 2)
    assert league[2].rng.integers(1 << 30) == tournament[2].rng.integers(1 << 30)


def test_a_candidate_that_is_also_a_sparring_partner_is_reported_apart():
    s = run_league([0, 1], SPARRING, rules=SHORT, workers=1, resamples=20, candidate="heuristic_m4")
    assert s["candidate"] == "heuristic_m4" and s["games"] == 12 and s["lineups"] == 56
    played = {b["bot"]: b for b in s["bots"]}
    me = played[CANDIDATE_TAG + "heuristic_m4"]
    assert me["games"] == 12 and me["name"] == "HeuristicBot (M4 weights)"
    assert all(g["seats"][g["rotation"]] == CANDIDATE_TAG + "heuristic_m4" for g in s["results"])
    copy = played["heuristic_m4"]
    assert copy["name"] == "HeuristicBot (M4 weights) (sparring)"
    assert copy["games"] == sum(g["seats"].count("heuristic_m4") for g in s["results"])
    assert sum(b["games"] for b in s["bots"]) == 6 * s["games"]
    assert me["placement_score"] is not None and me["style"]["games"] == 12
