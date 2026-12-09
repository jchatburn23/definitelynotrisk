"""M5 step 3: the evolved champion. Its weights come from
models/champion.json, wherever "heuristic" is used (tournaments, the league,
the page); the hand-set M5 step 2 weights keep their own name
(``heuristic_m5s2``), evolution still starts from them, and the strong
tables put a bot against five of each."""

import json

import numpy as np
import pytest

from bots.features import FEATURE_NAMES
from bots.heuristic_bot import CHAMPION_FILE, DEFAULT, DEFAULT_M5S2, WEIGHTS_FORMAT, HeuristicBot, check_weights, default_bot, load_weights
from eval import tournament
from scripts.build_web import collect_files
from training import evolve as ev
from web import bridge


def test_the_champion_is_read_from_models_champion_json():
    assert CHAMPION_FILE.name == "champion.json" and CHAMPION_FILE.parent.name == "models"
    assert DEFAULT == load_weights(CHAMPION_FILE)
    assert list(DEFAULT) == list(FEATURE_NAMES)  # every feature, in order
    data = json.loads(CHAMPION_FILE.read_text())
    assert data["format"] == WEIGHTS_FORMAT and data["name"] == "champion" and "gen-0018" in data["about"]


def test_the_champion_is_not_the_hand_set_weights():
    assert DEFAULT != check_weights(DEFAULT_M5S2)
    assert HeuristicBot(DEFAULT, np.random.default_rng(0)).m5s2  # it weighs the M5 step 2 features


def test_heuristic_is_the_champion_everywhere():
    rng = np.random.default_rng(0)
    assert default_bot(rng).weights == DEFAULT
    assert tournament.make_bot("heuristic", rng).weights == DEFAULT
    assert bridge.BOT_KINDS["heuristic"][0](rng).weights == DEFAULT
    assert bridge.MIXED_AUTOPLAY == "heuristic"
    # The hand-set M5 step 2 weights keep a name of their own.
    assert tournament.make_bot("heuristic_m5s2", rng).weights == check_weights(DEFAULT_M5S2)
    assert tournament.bot_name("heuristic_m5s2") == "HeuristicBot (M5 step 2 hand-set)"


def test_the_web_page_gets_the_champion():
    assert "models/champion.json" in collect_files()


def test_evolution_still_starts_from_the_hand_set_weights():
    state = ev.new_state(ev.default_config("test"))
    assert state["start"] == check_weights(DEFAULT_M5S2)


# ---- The strong tables ----------------------------------------------------------------


def test_the_strong_tables_are_the_champion_and_the_one_before():
    assert tournament.STRONG == ("heuristic", "heuristic_m5s2")
    for name in tournament.STRONG:
        tournament.check_bot(name)


def test_run_strong_plays_one_tournament_per_strong_table():
    # Cheap stand-ins for the strong bots: the plumbing is what's tested.
    fields = ("random", "greedy")
    results = tournament.run_strong("random", [0], workers=1, fields=fields)
    assert list(results) == list(fields)
    for field, summary in results.items():
        assert summary["field"] == field and summary["candidate"] == "random" and summary["games"] == 6
        alone = tournament.run_tournament("random", field, [0], workers=1)
        assert [g["position"] for g in summary["results"]] == [g["position"] for g in alone["results"]]


@pytest.mark.parametrize(
    "text, safe",
    [("heuristic", "heuristic"), ("weights:runs/evolve-overnight/best-weights.json", "weights-runs-evolve-overnight-best-weights.json"), (":/", "bot")],
)
def test_file_names_are_safe(text, safe):
    assert tournament.file_name(text) == safe
