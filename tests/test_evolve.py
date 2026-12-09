"""training/evolve.py: weights survive the trip between a vector and JSON,
games are seated as eval/league.py seats them, a tiny run is deterministic
for its seed, and stopping and resuming trains exactly as running straight
through."""

import json

import numpy as np
import pytest

from bots.features import FEATURE_NAMES
from bots.heuristic_bot import DEFAULT_M5S2, check_weights, weights_from_json, weights_to_json
from eval.league import SPARRING, seat_names
from training import evolve as ev


def test_weights_survive_a_round_trip_between_the_vector_and_json():
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.normal(size=len(FEATURE_NAMES)) * 3
        weights = ev.from_vector(x)
        assert np.array_equal(ev.to_vector(weights_from_json(weights_to_json(weights))), x)
        assert np.array_equal(ev.to_vector(weights), x)
    start = check_weights(DEFAULT_M5S2)
    assert ev.decode(np.zeros(len(FEATURE_NAMES)), start) == start
    z = rng.normal(size=len(FEATURE_NAMES))
    assert np.allclose(ev.encode(ev.decode(z, start), start), z)
    with pytest.raises(ValueError):
        ev.from_vector([1.0, 2.0])


def test_a_step_moves_each_weight_by_its_own_size():
    start = check_weights(DEFAULT_M5S2)
    s = ev.scales(start)
    i, j = FEATURE_NAMES.index("expected_losses"), FEATURE_NAMES.index("continent_income")
    assert s[i] == abs(DEFAULT_M5S2["expected_losses"]) and s[j] == ev.MIN_SCALE


def test_held_out_games_are_seated_as_the_league_seats_them():
    jobs = ev.heldout_jobs(DEFAULT_M5S2, seeds=3, greedy_seeds=1, rules=None)
    assert len(jobs) == 3 * 6 + 6
    for key, weights, seat, seed, others, _ in jobs:
        if key[0] != "sparring":
            continue
        names = seat_names(seed, seat, SPARRING, 6, "random")  # any bot outside the pool stands for the candidate
        assert names[seat] == "random"
        for p in range(6):
            if p != seat:
                assert others[(p - seat) % 6 - 1] == names[p]


def test_every_candidate_meets_the_same_tables_in_a_generation():
    plan = ev.generation_games(3, 16)
    assert plan == ev.generation_games(3, 16)
    assert all(seed >= ev.TRAIN_SEED for _, seed, _ in plan)
    assert {kind for kind, _, _ in plan} == {"self", "hall", "sparring", "greedy"}
    # Every kind of table meets every seat once in 48 games.
    full = ev.generation_games(0, 48)
    for kind in set(ev.MIX):
        seats = sorted(seat for k, _, seat in full if k == kind)
        assert seats == sorted(list(range(6)) * ev.MIX.count(kind))
    hall = [{"a": 1}, {"b": 2}, {"c": 3}]
    assert ev.opponents("hall", 1_000_005, {}, hall) == ev.opponents("hall", 1_000_005, {}, hall)
    assert ev.opponents("self", 5, {"x": 1}, hall) == [{"x": 1}] * 5
    # A generation's sparring games go through every lineup in turn.
    plan = ev.generation_games(5, 480)
    sparring = [tuple(ev.opponents(kind, seed, {}, hall)) for kind, seed, _ in plan if kind == "sparring"]
    assert len(sparring) == 240 and len(set(sparring[:56])) == 56


def tiny(name, **changes):
    small = dict(popsize=4, games=4, generations=2, heldout_every=1, heldout_seeds=1, heldout_greedy_seeds=0, workers=1, max_rounds=25)
    return ev.default_config(name, **{**small, **changes})


def outcome(state):
    return {
        "mean": state["es"].mean.tolist(),
        "sigma": state["es"].sigma,
        "fitness": [h["fitness"] for h in state["history"]],
        "rounds": [h["rounds"] for h in state["history"]],
        "hall": [json.dumps(w, sort_keys=True) for w in state["hall"]],
        "generation": state["generation"],
    }


@pytest.fixture(scope="module")
def straight(tmp_path_factory):
    folder = tmp_path_factory.mktemp("evolve") / "straight"
    return ev.evolve(folder, tiny("straight")), folder


def test_a_tiny_run_is_deterministic_for_its_seed(straight, tmp_path):
    state, folder = straight
    again = ev.evolve(tmp_path / "again", tiny("again"))
    assert outcome(again) == outcome(state)
    assert state["generation"] == 2 and len(state["history"]) == 2
    assert len(state["history"][0]["fitness"]) == 4
    for name in ("checkpoint.pkl", "history.jsonl", "heldout.jsonl", "progress.svg", "SUMMARY.md", "best-weights.json", "config.json"):
        assert (folder / name).exists(), name
    assert "<svg" in (folder / "progress.svg").read_text()
    assert "Held-out tables" in (folder / "SUMMARY.md").read_text()
    different = ev.evolve(tmp_path / "other", tiny("other", seed=7))
    assert outcome(different)["mean"] != outcome(state)["mean"]


def test_stopping_and_resuming_gives_the_same_result(straight, tmp_path):
    state, _ = straight
    folder = tmp_path / "resumed"
    first = ev.evolve(folder, tiny("resumed", generations=1))
    assert first["generation"] == 1
    resumed = ev.evolve(folder, resume=True, generations=2)
    assert outcome(resumed) == outcome(state)


def test_a_stop_file_stops_the_run_after_the_generation_in_hand(tmp_path):
    folder = tmp_path / "stopped"
    folder.mkdir()
    (folder / ev.STOP_FILE).write_text("")
    state = ev.evolve(folder, tiny("stopped", generations=5))
    assert state["generation"] == 0
    assert "STOP file found" in (folder / "SUMMARY.md").read_text()
