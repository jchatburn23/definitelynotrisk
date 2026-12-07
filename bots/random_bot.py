"""RandomBot: picks uniformly at random from the legal actions.

The simplest baseline (CLAUDE.md section 6, stage 0), and a way to play
huge numbers of games to shake out engine bugs. All its randomness comes
from the rng passed in (ground rule 3). Python and numpy only, so it can
run in the browser.
"""

from __future__ import annotations

import numpy as np

from engine.actions import legal_actions
from engine.state import GameState


class RandomBot:
    """Chooses every action uniformly at random from ``legal_actions(state)``."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def choose_action(self, state: GameState):
        actions = legal_actions(state)
        return actions[int(self.rng.integers(len(actions)))]
