"""The Python side of the web page: the only Python the page runs besides
engine/ and bots/.

app.js loads this file into Pyodide after the files in web/py/. It holds the
game, asks the bots for their moves, and hands JavaScript plain JSON to show.
It never decides a rule: every move goes through ``engine.game.step``
(CLAUDE.md ground rule 1).

``RandomGame(seed)`` plays exactly the game that ``scripts/seed_result.py``
and game number ``seed`` in ``scripts/random_games.py`` play: the default
RuleSet, the engine's rng ``default_rng(seed)`` and six RandomBots from
``random_bots(seed, 6)``. tests/test_build_web.py checks that it matches
``play_game`` move for move.
"""

from __future__ import annotations

import json
import platform
import time

import numpy as np

from bots.random_bot import random_bots
from engine.game import finishing_order, new_game, play_game, step, winner
from engine.map_classic import CONTINENT_NAMES, NUM_TERRITORIES, TERRITORY_CONTINENT, TERRITORY_IDS, TERRITORY_NAMES
from engine.rules import RuleSet

MAX_MOVES = 1_000_000  # the same safety net as play_game


def versions() -> str:
    """Python and numpy versions, as JSON."""
    return json.dumps({"python": platform.python_version(), "numpy": np.__version__})


def territories() -> str:
    """The 42 territories in index order, as JSON: id, display name and
    continent. The pages take every name from here, so no map data is
    written into them (CLAUDE.md section 9)."""
    return json.dumps(
        [
            {"id": TERRITORY_IDS[i], "name": TERRITORY_NAMES[i], "continent": CONTINENT_NAMES[TERRITORY_CONTINENT[i]]}
            for i in range(NUM_TERRITORIES)
        ]
    )


class RandomGame:
    """A 6-player game of RandomBots, played one round at a time so the page
    can show progress. ``seconds`` counts only time spent in Python."""

    def __init__(self, seed: int) -> None:
        start = time.perf_counter()
        self.seed = int(seed)
        self.rules = RuleSet()
        self.bots = random_bots(self.seed, self.rules.num_players)
        self.rng = np.random.default_rng(self.seed)
        self.state = new_game(self.rules, self.rng)
        self.moves = 0
        self.seconds = time.perf_counter() - start

    def over(self) -> bool:
        return self.state.phase == "game_over"

    def start_frame(self) -> str:
        """The board after setup, before anyone moves, as a JSON frame for round 0."""
        return json.dumps(self._frame(0))

    def play_round(self) -> str:
        """Play until the next round starts or the game ends. Returns a JSON
        frame for the round just played: the board at its end."""
        start = time.perf_counter()
        state = self.state
        this_round = state.round
        while state.phase != "game_over" and state.round == this_round:
            state = step(state, self.bots[state.current_player].choose_action(state), self.rng)
            self.moves += 1
            if self.moves >= MAX_MOVES:
                raise RuntimeError(f"the game didn't end within {MAX_MOVES} moves")
        self.state = state
        self.seconds += time.perf_counter() - start
        return json.dumps(self._frame(this_round))

    def _frame(self, round_number: int) -> dict:
        """The board now: players left; territories and armies for each seat;
        and each territory's owner and armies, in territory index order."""
        state = self.state
        return {
            "round": round_number,
            "players_left": state.num_players - len(state.eliminated),
            "territories": [int(x) for x in state.territory_counts()],
            "armies": [int(x) for x in state.army_counts()],
            "owners": [int(x) for x in state.owners],
            "territory_armies": [int(x) for x in state.armies],
            "over": self.over(),
        }

    def result(self) -> str:
        """The finished game's result as JSON, in the same form as
        ``scripts/seed_result.py --json``."""
        if not self.over():
            raise ValueError("the game isn't over yet")
        return json.dumps(game_result(self.seed, self.state, self.moves))


def game_result(seed: int, state, moves: int) -> dict:
    """What the browser and Python must agree on for one game."""
    return {
        "seed": seed,
        "winner": winner(state),
        "finishing_order": finishing_order(state),
        "turn_order": list(state.turn_order),
        "rounds": state.round,
        "turns": state.turn,
        "moves": moves,
    }


def speed_test(first_seed: int, games: int) -> str:
    """Play games ``first_seed`` to ``first_seed + games - 1`` with
    ``play_game``. Returns JSON with the moves, the seconds they took (only
    the play, not the bookkeeping) and every game's result, so the browser
    and Python can be compared game by game."""
    rules = RuleSet()
    moves = 0
    seconds = 0.0
    results = []
    for seed in range(first_seed, first_seed + games):
        start = time.perf_counter()
        state, n = play_game(rules, random_bots(seed, rules.num_players), np.random.default_rng(seed))
        seconds += time.perf_counter() - start
        moves += n
        results.append(game_result(seed, state, n))
    return json.dumps({"games": games, "moves": moves, "seconds": seconds, "results": results})
