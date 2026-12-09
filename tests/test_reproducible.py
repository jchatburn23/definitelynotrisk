"""The same seed gives the same game on every computer (ground rule 3).

Each game below is fingerprinted: the SHA-256 of its finishing order, number
of rounds and number of moves. The fingerprints were made on the Mac (Apple
Silicon, Python 3.12, numpy 2.x) and are stored here, so running these tests
on another computer (Linux, Windows, another numpy) checks that the bots and
the engine make exactly the same decisions there.

The games use ``eval/tournament.py``'s seeding and bot names, with the
candidate in seat 0: the engine's rng is ``default_rng(seed)`` and the bots'
rngs come from ``SeedSequence(seed).spawn(36)`` (``make_players``).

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
# "heuristic" is the champion (DEFAULT: the evolved weights in
# models/champion.json, since M5 step 3), "heuristic_m5s2" the hand-set M5
# step 2 weights (DEFAULT_M5S2), whose fingerprints were first made for
# "heuristic" and still match, "heuristic_m5s1" the M5
# step 1 champion (DEFAULT_M5S1), whose fingerprints were first made for
# "heuristic" and still match, and "heuristic_m4" the
# weights at the end of M4 (DEFAULT_M4), whose fingerprints were first made
# for "heuristic" and still match.
# heuristic_v1 is HeuristicBot with the M4 step 2 weights (DEFAULT_V1): these
# are the fingerprints first made for "heuristic" before M4 step 3 retuned
# DEFAULT, and they still match, so the old games are unchanged.
FINGERPRINTS = {
    # GreedyBot mirror
    ("greedy", "greedy", 0): "8dc33a31a5b5ba270823da9ab9e2c7eabf3ff916e91c37d768ba46bf217c306a",
    ("greedy", "greedy", 1): "3ea1ef4330f074006084dd492c9c096ba257728ade1b6fc1b6c2f6fdad8255b2",
    ("greedy", "greedy", 2): "7178254c48f1e6a6c621f8c999b530eb5957e91cd8f97f29fa05f580d22d5e26",
    ("greedy", "greedy", 3): "c2ed73ea8b2964aa36c3fec1cb0b4491b1817eb1834332663c484b9a9c1ed5c5",
    ("greedy", "greedy", 4): "24efff4974ac0bfe2f232929f6c1225e3aa4fb677aab8a681179b1c5d4c90a08",
    ("greedy", "greedy", 5): "a0024f871b80e44a1d17db42dfaa082855d9bc5b996131953a679e8a24bd7ce7",
    # HeuristicBot (v1 weights) v 5 GreedyBots
    ("heuristic_v1", "greedy", 0): "ff2d07205774ad0df7a3dbd0a5c87be4970158cea2543a81d7a9c2cd618f05e6",
    ("heuristic_v1", "greedy", 1): "e47e131d4ae1d14cedcee6a556fb491de1b79919211c3b29feb8cf8b410f18d3",
    ("heuristic_v1", "greedy", 2): "37001f6f9696694a1b6eb8ca0a630341e881929cb9d8b2b4b80101b20c4b7f2d",
    ("heuristic_v1", "greedy", 3): "4280f6a5100ddc8d4077e912be9d07f1b87de54fccc43bdd814890aac00ebab9",
    ("heuristic_v1", "greedy", 4): "818d2c2ed3f9edbc9ad82e7dc175fe52d18d4c2b2615aa0a7374d1fe92795993",
    ("heuristic_v1", "greedy", 5): "a3549e854c0dbb7867fa630ae9c4f331393e5c882a503d54e53d99c97446beab",
    # HeuristicBot (v1 weights) mirror
    ("heuristic_v1", "heuristic_v1", 0): "742600c7627a3be8ebb6555ee0800248adcf32c1261521492106086c41014a8b",
    ("heuristic_v1", "heuristic_v1", 1): "3ed67c34d4fca41d2240e809a00cdb9b29c3a3be4f0cc9224d2401b8f3c881c6",
    # HeuristicBot (DEFAULT_M4: the weights retuned in M4 step 3) v 5 GreedyBots
    ("heuristic_m4", "greedy", 0): "d4503a6c5e4e7e808443740f29a563478c17c01675e6608e2d81c32a840e4cde",
    ("heuristic_m4", "greedy", 1): "155ca8fd1d0679ad134a05f23617cff32e87db90159252efa722875f92f9d597",
    ("heuristic_m4", "greedy", 2): "f51f6046a73b04e0a0889b5882932d6996889bec71cb87edde3c45b587b53bc5",
    ("heuristic_m4", "greedy", 3): "095fba73d03f33d6c4f8203532fc23a67d7485dbbfff6c3e12eab5acb738ea43",
    ("heuristic_m4", "greedy", 4): "802a98a85f92c41822a82b71573e537c29f2fce3a45d21a3cabc25dc06b3b347",
    ("heuristic_m4", "greedy", 5): "9b09b7ece1ba519732c8da8b3c166c0de35897312dd21022d430e2b0c21ab177",
    # HeuristicBot (DEFAULT_M4) mirror
    ("heuristic_m4", "heuristic_m4", 0): "e732043b01d6937f57c8b73639764684b11b2ae69606d14cd9396fa429a7d8fc",
    ("heuristic_m4", "heuristic_m4", 1): "fa2370096f65e5d32b1a02dcdd3b9e1d109a4930ef86513f7f3ee9fc218840c4",
    # TurtleBot v 5 HeuristicBots (DEFAULT_M4), and v 5 GreedyBots
    ("turtle", "heuristic_m4", 0): "a04926ecf449170f6f80c2311fbf682a0dc50d45d1ffeae9bbe83079e68b2961",
    ("turtle", "heuristic_m4", 1): "8b211104044954317c3943e66515f6e554fc25fd8ff59cc29084432001f112af",
    ("turtle", "greedy", 0): "d41505120c11e8b7ca2f31dd155ae81671198f8116f62b0b121613ee5a0cf65e",
    ("turtle", "greedy", 1): "e4b5aad7a4eaeb217cbf926b4a02b0e4274d58cb9c101f597988d90ddd5ac23f",
    # The M5 step 1 champion (DEFAULT_M5S1) v 5 GreedyBots, its mirror, and
    # TurtleBot v 5 of them: made for "heuristic" in M5 step 1, and still matching
    ("heuristic_m5s1", "greedy", 0): "5dbc4c61037857a40a3740dc30857aa5f48efe4400f4a2885ad9c0c8dc781a1e",
    ("heuristic_m5s1", "greedy", 1): "874ece8dde38da6f30e390bbb80240af4a7b9dce9bcdae82340ecc9eb039abf8",
    ("heuristic_m5s1", "greedy", 2): "2792861b0221d4a357c502eb1f20212e8715b92ae0d316da3e3d3e7d2d6f27e1",
    ("heuristic_m5s1", "greedy", 3): "bb0d13bb47064a253a36c51a4d9d7ffddb0bec566d55572c2054f8f2c7173e76",
    ("heuristic_m5s1", "greedy", 4): "82c7fc719a0f80a8b46676beb5a6d51b8e19ebfca6f88d373e657a7a50d403ff",
    ("heuristic_m5s1", "greedy", 5): "a28ea24276eb15e67056fadf1f8120533dc6ceeedde2391025b5a7cd6c4f8c01",
    ("heuristic_m5s1", "heuristic_m5s1", 0): "59b9c25587cba130b7cfdd51e05197cdae87c9cdd116d75060891addddf1e5e4",
    ("heuristic_m5s1", "heuristic_m5s1", 1): "a1363000b27279e50d8adfb2dccddccc035ba1a6e3bacc233b46c07fea059bdb",
    ("turtle", "heuristic_m5s1", 0): "e908a580e31af9bc4deccfdf58c0829aa3dc9351b889e867d77a09686dbfc7ed",
    ("turtle", "heuristic_m5s1", 1): "8c487ad7133f37e4fd70f4369878de1f535690fa61f36a8021eb9e8eace4fc02",
    # The M5 step 2 hand-set weights (DEFAULT_M5S2) v 5 GreedyBots, their
    # mirror, and TurtleBot v 5 of them: made for "heuristic" in M5 step 2,
    # and still matching under their own name.
    ("heuristic_m5s2", "greedy", 0): "9f59a6c665fef1bc8fa2a57430150a838d72ea4eacf65dd27933c84720a79b4e",
    ("heuristic_m5s2", "greedy", 1): "d63e8688a469584b33f148c0d5eb8c6b7fcf91b21cf8e649826c83b70c66847b",
    ("heuristic_m5s2", "greedy", 2): "5aacf343306c71a0a9748189ab8da1f3ebb233b13a53b6c1c6e1b7f6bfd22b37",
    ("heuristic_m5s2", "greedy", 3): "c5d9722ff7a0cf397eb5ef487dbd9e88a8db6b5747a9ee02ad1ac78c8ac04348",
    ("heuristic_m5s2", "greedy", 4): "b90299b7e8fa196c547087c5cf3c2dd4c9d8280e34e0f100e3e0b821aef62840",
    ("heuristic_m5s2", "greedy", 5): "7ea513940db5846b76c9bed9366c0e7b1f7a28e59a5e4ed829032f851a2d5c92",
    ("heuristic_m5s2", "heuristic_m5s2", 0): "ec22a65d4fab0cef050780ad74cc37a5337813c4db52d3a963e9af7382757e93",
    ("heuristic_m5s2", "heuristic_m5s2", 1): "3dcd546b8b2a632b7158de38762aed9a89fdf17273244af9a2ede92c1f1cd720",
    ("turtle", "heuristic_m5s2", 0): "749e2e69b853a2b59893b4819b45adb80873c7cec3d882d6718e47fdb03a5670",
    ("turtle", "heuristic_m5s2", 1): "78ec6ac618ef58e3bbe0ca8350ac1310e815469c80e738bf20b747239d142fb4",
    # The champion (DEFAULT since M5 step 3: evolved, models/champion.json)
    # v 5 GreedyBots, its mirror (both games draw at 200 rounds), and
    # TurtleBot v 5 of them. Made on the Mac on 2026-12-09.
    ("heuristic", "greedy", 0): "c67366d39f91fd4475905a3faaaf8e2cd82488e128b72cc3d11818e41b72afb7",
    ("heuristic", "greedy", 1): "4e50f00c3ef5436cdb158c6535dc44640c6c7894753acf02f4f36f16ca74862b",
    ("heuristic", "greedy", 2): "78564d424541cffb75f1eda1a21cc44626a04e849702ef80f1c719ea8a5af842",
    ("heuristic", "greedy", 3): "b1ff637f6d0f72154fc7a04f64325a16f1d93ae60cbe107248c4576b62d61c65",
    ("heuristic", "greedy", 4): "94aef8c766044ad33c4ba7b467c8b5a7a19f59097c60898cc20ccb803b5902cf",
    ("heuristic", "greedy", 5): "b0af3d69b814f1be36a8e2777e4d1e809f5131f1acfe58cc8e9c297b6f4b8c12",
    ("heuristic", "heuristic", 0): "af0d95722c87409bdb16e8cd72c62260dc16467ef1eca83718c91ddab5ebcc6a",
    ("heuristic", "heuristic", 1): "32bcb6ebf1422ca696e7c31691becd5e5effe208989a8df70e40c98aae5282f6",
    ("turtle", "heuristic", 0): "3328045f867bb28fed6f34908d1e7181635e48d5c8dcb48df597b0edb4153977",
    ("turtle", "heuristic", 1): "ab6b709d0b13c115c50e60f9873f62234f5fd32996e416f94b035eaa2231ee4f",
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
