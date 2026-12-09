"""Hand-made positions and helpers shared by the bot tests
(test_memory.py, test_features.py, test_heuristic_bot.py, test_style.py,
test_personalities.py, ...)."""

import numpy as np

from engine.actions import Attack, MoveIn, Place, legal_actions
from engine.game import new_game, step
from engine.map_classic import TERRITORY_INDEX as T
from engine.rules import RuleSet


def board(mine, others=None, phase="attack", rules=None, rest=1, **fields):
    """Player 0's turn in ``phase``. ``mine`` is {territory id: armies} for
    player 0, ``others`` is {territory id: (player, armies)}, and every other
    territory belongs to player ``rest`` with 1 army. Turn order 0, 1, 2, ...;
    nobody holds cards and no armies are left to place. Any other GameState
    field can be set by keyword."""
    rules = RuleSet() if rules is None else rules
    state = new_game(rules, np.random.default_rng(0)).copy()
    state.owners[:] = rest
    state.armies[:] = 1
    for tid, armies in mine.items():
        state.owners[T[tid]], state.armies[T[tid]] = 0, armies
    for tid, (player, armies) in (others or {}).items():
        state.owners[T[tid]], state.armies[T[tid]] = player, armies
    state.turn_order = tuple(range(rules.num_players))
    state.current_player = 0
    state.phase = phase
    state.armies_to_place = 0
    state.hands = ((),) * rules.num_players
    for field, value in fields.items():
        setattr(state, field, value)
    return state


def share_out(ids_by_player: dict, armies: int = 3, rules=None):
    """A whole board: ``ids_by_player`` is {player: [territory ids]}, every
    territory in exactly one list, each with ``armies``. Player 0's attack."""
    rules = RuleSet() if rules is None else rules
    state = board({}, rules=rules)
    placed = []
    for player, ids in ids_by_player.items():
        for tid in ids:
            state.owners[T[tid]], state.armies[T[tid]] = player, armies
            placed.append(tid)
    assert sorted(placed) == sorted(T), "every territory exactly once"
    return state


def scramble(state, keep: int, rng):
    """A copy of ``state`` with every card that isn't in player ``keep``'s
    hand shuffled between the other hands and the draw pile. Each hand keeps
    its size, so only hidden information changes."""
    hidden = [c for p, hand in enumerate(state.hands) if p != keep for c in hand] + list(state.draw_pile)
    hidden = [int(c) for c in rng.permutation(np.array(hidden, dtype=np.int64))] if hidden else []
    hands = []
    for p, hand in enumerate(state.hands):
        if p == keep:
            hands.append(hand)
        else:
            hands.append(tuple(hidden[: len(hand)]))
            hidden = hidden[len(hand) :]
    new = state.copy()
    new.hands = tuple(hands)
    new.draw_pile = tuple(hidden)
    return new


def watched_step(state, action, rng, *watchers):
    """``step``, then show the move to each watcher (a Memory or a bot)."""
    after = step(state, action, rng)
    for watcher in watchers:
        watcher.observe(state, action, after)
    return after


def is_legal(state, action) -> bool:
    """One of ``legal_actions``, or a move step() accepts that legal_actions
    doesn't list: the first half of a split placement (some of the armies on
    a territory the player owns; legal_actions lists only 1 and all), a blitz
    committing fewer troops than all (a card grab) or a move-in between the
    fewest and all but one (legal_actions lists the fewest, half and all but
    one)."""
    legal = legal_actions(state)
    if action in legal:
        return True
    if isinstance(action, Place):
        return (
            state.phase == "reinforce"
            and state.owners[action.territory] == state.current_player
            and 1 <= action.armies < state.armies_to_place
        )
    if isinstance(action, Attack):
        return (
            action.blitz
            and action.commit is not None
            and 1 <= action.commit < int(state.armies[action.source])
            and any(isinstance(a, Attack) and a.blitz and (a.source, a.target) == (action.source, action.target) for a in legal)
        )
    if isinstance(action, MoveIn) and state.phase == "move_in":
        source, _, fewest = state.pending_move_in
        return fewest <= action.armies <= int(state.armies[source]) - 1
    return False
