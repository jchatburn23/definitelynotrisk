"""The personality bots (bots/personalities.py): their weights files, legal
moves, and on fixed seeds the style numbers moving the way each personality
says (eval/style.py)."""

import json

import numpy as np
import pytest
from positions import is_legal

from bots.heuristic_bot import DEFAULT_M4, WEIGHTS_FORMAT, HeuristicBot, check_weights, default_bot, weights_from_json
from bots.personalities import (
    FOLDER,
    PERSONALITIES,
    load_personality,
    personality_bot,
    personality_weights,
    weights_path,
    write_files,
)
from engine.game import new_game, observers, step
from engine.rules import RuleSet
from eval.tournament import BOTS, run_tournament
from scripts.build_web import collect_files

NAMES = list(PERSONALITIES)


def test_there_are_the_five_personalities_from_my_brief():
    assert NAMES == ["aggressive", "turtle", "good_neighbour", "leader_basher", "opportunist"]
    assert [p.label for p in PERSONALITIES.values()] == ["Aggressive", "Turtle", "Good neighbour", "Leader-basher", "Opportunist"]


@pytest.mark.parametrize("name", NAMES)
def test_each_file_loads_and_is_default_with_its_changes(name):
    weights = load_personality(name)
    assert weights == personality_weights(name)
    # Frozen sparring partners: the M4 weights with their changes, whatever DEFAULT becomes.
    assert weights == check_weights({**DEFAULT_M4, **PERSONALITIES[name].changes})
    data = json.loads(weights_path(name).read_text())
    assert data["format"] == WEIGHTS_FORMAT and data["name"] == name
    assert data["label"] == PERSONALITIES[name].label and data["about"] == PERSONALITIES[name].about
    assert weights_from_json(weights_path(name).read_text()) == weights


@pytest.mark.parametrize("name", NAMES)
def test_each_differs_from_default_where_it_says_and_nowhere_else(name):
    weights = load_personality(name)
    changed = {k for k in weights if weights[k] != DEFAULT_M4.get(k, 0.0)}
    assert changed and changed == set(PERSONALITIES[name].changes)
    about = PERSONALITIES[name].about
    assert "\n" not in about and len(about) <= 120  # a change you can explain in one line


def test_the_files_are_up_to_date(tmp_path):
    for path in write_files(tmp_path):
        assert path.read_text() == (FOLDER / path.name).read_text(), f"run `python -m bots.personalities` ({path.name})"
    assert sorted(p.name for p in FOLDER.glob("*.json")) == sorted(f"{n}.json" for n in NAMES)


def test_the_web_page_gets_the_files():
    assert {f"models/personalities/{n}.json" for n in NAMES} <= set(collect_files())


def test_a_personality_bot_is_a_named_heuristicbot():
    bot = personality_bot("turtle", np.random.default_rng(0))
    assert isinstance(bot, HeuristicBot) and bot.name == "Turtle" and bot.weights == load_personality("turtle")
    assert default_bot(np.random.default_rng(0)).name is None
    with pytest.raises(ValueError, match="unknown personality 'clever'"):
        personality_bot("clever", np.random.default_rng(0))


def test_the_tournament_knows_every_personality():
    for name, p in PERSONALITIES.items():
        assert BOTS[f"heuristic_{name}"][1] == f"HeuristicBot ({p.label})"
        assert BOTS[f"heuristic_{name}"][0](np.random.default_rng(0)).name == p.label


@pytest.mark.parametrize("seed, rules", [(0, RuleSet(max_rounds=60)), (1, RuleSet(max_rounds=60, dice_mode="true_random"))])
def test_every_move_is_legal(seed, rules):
    """The five personalities and a DEFAULT bot at one table."""
    bots = [default_bot(np.random.default_rng(seed))] + [personality_bot(n, np.random.default_rng(seed + i)) for i, n in enumerate(NAMES)]
    watching = observers(bots)
    rng = np.random.default_rng(seed)
    state = new_game(rules, rng)
    seen = {n: 0 for n in NAMES}
    while state.phase != "game_over":
        bot = bots[state.current_player]
        action = bot.choose_action(state)
        assert is_legal(state, action), (bot.name, state.phase, action)
        if bot.name:
            seen[NAMES[[PERSONALITIES[n].label for n in NAMES].index(bot.name)]] += 1
        after = step(state, action, rng)
        for observe in watching:
            observe(state, action, after)
        state = after
    assert all(seen.values()), seen


# ---- Style: on fixed seeds the numbers move the way each personality says ------------

#: Each bot plays these deals against five bots with the M4 weights (which
#: the personalities are built on), from every seat (12 games each), stopped
#: at round 40 to keep the tests quick.
STYLE_SEEDS = [40000, 40001]
STYLE_RULES = RuleSet(max_rounds=40)


@pytest.fixture(scope="module")
def styles():
    bots = ["heuristic_m4", "heuristic_aggressive", "heuristic_turtle", "heuristic_good_neighbour", "heuristic_leader_basher"]
    styles = {b: run_tournament(b, "heuristic_m4", STYLE_SEEDS, rules=STYLE_RULES, workers=1)["style"] for b in bots}
    styles["heuristic"] = styles.pop("heuristic_m4")  # the base the personalities change
    return styles


def test_aggressive_attacks_more_per_turn_than_turtle(styles):
    assert styles["heuristic_aggressive"]["attacks_per_turn"] > styles["heuristic"]["attacks_per_turn"]
    assert styles["heuristic_turtle"]["attacks_per_turn"] < styles["heuristic"]["attacks_per_turn"]
    assert styles["heuristic_aggressive"]["attacks_per_turn"] > 1.5 * styles["heuristic_turtle"]["attacks_per_turn"]


def test_leader_basher_goes_for_the_leader_more_than_default(styles):
    assert styles["heuristic_leader_basher"]["leader_ratio"] > styles["heuristic"]["leader_ratio"]


def test_good_neighbour_breaks_fewer_bonuses_spares_truce_partners_and_hits_back_more(styles):
    good, default = styles["heuristic_good_neighbour"], styles["heuristic"]
    assert good["bonus_breaks_per_game"] < default["bonus_breaks_per_game"]
    assert good["truce_attack_share"] < default["truce_attack_share"]
    assert good["hit_back_rate"] > default["hit_back_rate"]
