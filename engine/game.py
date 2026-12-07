"""The engine's public interface (CLAUDE.md section 5.1).

Written so far:

- ``new_game(rules, rng) -> GameState``: random setup (section 4.4).
- ``reinforcements(state, player)``: armies for the start of a turn (section 4.2).

Still to come in M2:

- ``step(state, action, rng) -> GameState`` (never changes the old state)
- ``is_terminal(state)`` and ``winner(state)``
- ``observation(state, player) -> numpy array``, for the learning code

``GameState.to_json()`` and ``GameState.from_json()`` in state.py handle the
web page, saved games and replays.

All randomness comes from the ``numpy.random.Generator`` passed in, so the
same seed and the same actions always give the same game (ground rule 3).
"""

from __future__ import annotations

import numpy as np

from engine.cards import new_deck
from engine.map_classic import CONTINENT_BONUS, CONTINENT_MASK, NUM_TERRITORIES
from engine.rules import RuleSet
from engine.state import GameState


def new_game(rules: RuleSet, rng: np.random.Generator) -> GameState:
    """Set up a new game at random, like the app's auto setup.

    1. The turn order is shuffled.
    2. The 42 territories are shuffled and dealt one at a time in turn
       order, so everyone gets the same number, give or take one. With 4
       or 5 players 42 doesn't split evenly, and the first two players in
       turn order get one extra.
    3. Every territory gets 1 army. Each player's other starting armies are
       then placed one at a time on their own territories, each army on a
       territory picked at random.
    4. The deck is shuffled.

    The first player's turn then starts. Nobody holds cards yet, so it
    starts at the reinforce phase.
    """
    if rules.neutral_player:
        raise NotImplementedError("the neutral player isn't built yet")
    n = rules.num_players

    turn_order = tuple(int(p) for p in rng.permutation(n))

    owners = np.empty(NUM_TERRITORIES, dtype=np.int64)
    deal_order = rng.permutation(NUM_TERRITORIES)
    owners[deal_order] = np.array(turn_order)[np.arange(NUM_TERRITORIES) % n]

    armies = np.ones(NUM_TERRITORIES, dtype=np.int64)
    for player in range(n):
        mine = np.flatnonzero(owners == player)
        extra = rules.starting_armies_each - len(mine)
        armies[mine] += rng.multinomial(extra, np.full(len(mine), 1 / len(mine)))

    return GameState(
        rules=rules,
        owners=owners,
        armies=armies,
        turn_order=turn_order,
        current_player=turn_order[0],
        phase="reinforce",
        turn=1,
        hands=((),) * n,
        draw_pile=new_deck(rules, rng),
        sets_traded=0,
        captured_this_turn=False,
        eliminated=(),
    )


def reinforcements(state: GameState, player: int) -> int:
    """Armies ``player`` gets at the start of a turn, before any card trade.

    ``max(3, territories // 3)``, plus the bonus for each continent the
    player owns all of (section 4.2). Call it at the start of the turn:
    continent bonuses count continents owned then.
    """
    owned = state.owners == player
    base = max(3, int(owned.sum()) // 3)
    # A continent is whole if none of its territories belongs to anyone else.
    whole = ~(CONTINENT_MASK & ~owned).any(axis=1)
    return base + int(CONTINENT_BONUS[whole].sum())
