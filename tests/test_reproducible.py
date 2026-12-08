"""The same seed gives the same game on every computer (ground rule 3).

Each game below is fingerprinted: the SHA-256 of its finishing order, number
of rounds and number of moves. The fingerprints were made on the Mac (Apple
Silicon, Python 3.12, numpy 2.x) and are stored here, so running these tests
on another computer (Linux, Windows, another numpy) checks that the bots and
the engine make exactly the same decisions there.

The games use ``eval/tournament.py``'s seeding, with the candidate in seat 0:
the engine's rng is ``default_rng(seed)`` and the bots' rngs come from
``SeedSequence(seed).spawn(36)`` (``make_players``).

Bot decisions use win chances rounded to 12 decimal places and treat scores
within 1e-9 as ties; without that, about half the GreedyBot games below came
out differently on an x86 Linux machine.
"""

import hashlib
import json

import numpy as np
import pytest

from engine.game import finishing_order, play_game
from engine.rules import RuleSet
from eval.tournament import make_players


def game_summary(candidate: str, field: str, seed: int) -> dict:
    """Play game (seed, seat 0) and return what the fingerprint covers."""
    rules = RuleSet()
    players = make_players(candidate, field, seed, 0, rules.num_players)
    state, moves = play_game(rules, players, np.random.default_rng(seed))
    return {"finishing_order": [int(p) for p in finishing_order(state)], "rounds": int(state.round), "moves": int(moves)}


def fingerprint(summary: dict) -> str:
    return hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()


# (candidate, field, seed) -> fingerprint, made on the Mac on 2026-12-08.
# A failing test prints the game's finishing order, rounds and moves.
FINGERPRINTS = {
    # GreedyBot mirror
    ("greedy", "greedy", 0): "8dc33a31a5b5ba270823da9ab9e2c7eabf3ff916e91c37d768ba46bf217c306a",
    ("greedy", "greedy", 1): "3ea1ef4330f074006084dd492c9c096ba257728ade1b6fc1b6c2f6fdad8255b2",
    ("greedy", "greedy", 2): "7178254c48f1e6a6c621f8c999b530eb5957e91cd8f97f29fa05f580d22d5e26",
    ("greedy", "greedy", 3): "c2ed73ea8b2964aa36c3fec1cb0b4491b1817eb1834332663c484b9a9c1ed5c5",
    ("greedy", "greedy", 4): "24efff4974ac0bfe2f232929f6c1225e3aa4fb677aab8a681179b1c5d4c90a08",
    ("greedy", "greedy", 5): "a0024f871b80e44a1d17db42dfaa082855d9bc5b996131953a679e8a24bd7ce7",
    # HeuristicBot v 5 GreedyBots
    ("heuristic", "greedy", 0): "ff2d07205774ad0df7a3dbd0a5c87be4970158cea2543a81d7a9c2cd618f05e6",
    ("heuristic", "greedy", 1): "e47e131d4ae1d14cedcee6a556fb491de1b79919211c3b29feb8cf8b410f18d3",
    ("heuristic", "greedy", 2): "37001f6f9696694a1b6eb8ca0a630341e881929cb9d8b2b4b80101b20c4b7f2d",
    ("heuristic", "greedy", 3): "4280f6a5100ddc8d4077e912be9d07f1b87de54fccc43bdd814890aac00ebab9",
    ("heuristic", "greedy", 4): "818d2c2ed3f9edbc9ad82e7dc175fe52d18d4c2b2615aa0a7374d1fe92795993",
    ("heuristic", "greedy", 5): "a3549e854c0dbb7867fa630ae9c4f331393e5c882a503d54e53d99c97446beab",
    # HeuristicBot mirror
    ("heuristic", "heuristic", 0): "742600c7627a3be8ebb6555ee0800248adcf32c1261521492106086c41014a8b",
    ("heuristic", "heuristic", 1): "3ed67c34d4fca41d2240e809a00cdb9b29c3a3be4f0cc9224d2401b8f3c881c6",
}


@pytest.mark.parametrize("candidate, field, seed", list(FINGERPRINTS), ids=lambda x: str(x))
def test_game_matches_its_fingerprint(candidate, field, seed):
    summary = game_summary(candidate, field, seed)
    assert fingerprint(summary) == FINGERPRINTS[candidate, field, seed], (
        f"{candidate} v 5 {field}, seed {seed} played differently here: {summary}"
    )


def test_the_fingerprints_are_different_games():
    # A sanity check that the fingerprints aren't all the same game.
    assert len(set(FINGERPRINTS.values())) == len(FINGERPRINTS)
