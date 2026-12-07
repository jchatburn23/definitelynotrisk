"""Actions as JSON: action_to_dict and action_from_dict in engine/actions.py.

The web page sends the human's moves as JSON and game logs store every move
that way, so each action must survive the trip unchanged, and anything
malformed must be refused with a message that says what's wrong.
"""

import json

import numpy as np
import pytest

from bots.random_bot import random_bots
from engine.actions import (
    ACTION_JSON_TYPES,
    Attack,
    EndAttack,
    Fortify,
    IllegalActionError,
    MoveIn,
    Place,
    SkipFortify,
    SkipTrade,
    TradeCards,
    action_from_dict,
    action_to_dict,
)
from engine.game import new_game, step
from engine.rules import RuleSet

EXAMPLES = [
    (TradeCards((3, 7, 42)), {"type": "trade", "cards": [3, 7, 42]}),
    (SkipTrade(), {"type": "skip_trade"}),
    (Place(11, 3), {"type": "place", "territory": 11, "armies": 3}),
    (Attack(11, 9), {"type": "attack", "source": 11, "target": 9, "blitz": True, "commit": None, "dice": None}),
    (Attack(11, 9, commit=4), {"type": "attack", "source": 11, "target": 9, "blitz": True, "commit": 4, "dice": None}),
    (Attack(11, 9, blitz=False, dice=2), {"type": "attack", "source": 11, "target": 9, "blitz": False, "commit": None, "dice": 2}),
    (EndAttack(), {"type": "end_attack"}),
    (MoveIn(5), {"type": "move_in", "armies": 5}),
    (Fortify(1, 4, 6), {"type": "fortify", "source": 1, "target": 4, "armies": 6}),
    (SkipFortify(), {"type": "skip_fortify"}),
]


@pytest.mark.parametrize("action, data", EXAMPLES, ids=lambda x: type(x).__name__ if not isinstance(x, dict) else "")
def test_every_action_type_to_json_and_back(action, data):
    assert action_to_dict(action) == data
    text = json.dumps(action_to_dict(action))
    back = action_from_dict(json.loads(text))
    assert back == action and type(back) is type(action)


def test_the_examples_cover_every_action_type():
    assert {type(a) for a, _ in EXAMPLES} == set(ACTION_JSON_TYPES)


def test_an_attacks_optional_fields_can_be_left_out():
    assert action_from_dict({"type": "attack", "source": 0, "target": 1}) == Attack(0, 1)
    assert action_from_dict({"type": "attack", "source": 0, "target": 1, "blitz": False}) == Attack(0, 1, blitz=False)


def test_numpy_numbers_become_plain_numbers():
    data = action_to_dict(Fortify(np.int64(1), np.int64(4), np.int64(6)))
    assert data == {"type": "fortify", "source": 1, "target": 4, "armies": 6}
    assert all(type(v) is int for k, v in data.items() if k != "type")
    assert action_to_dict(Attack(0, 1, blitz=np.bool_(False), dice=np.int32(2)))["blitz"] is False
    assert action_to_dict(TradeCards((np.int64(1), 2, 3)))["cards"] == [1, 2, 3]
    json.dumps(data)


@pytest.mark.parametrize(
    "data, message",
    [
        (None, "must be a JSON object"),
        ([1, 2], "must be a JSON object"),
        ("place", "must be a JSON object"),
        ({}, "unknown action type None"),
        ({"type": "nuke"}, "unknown action type 'nuke'"),
        ({"type": 3}, "unknown action type 3"),
        ({"type": "Place", "territory": 1, "armies": 1}, "unknown action type 'Place'"),
        ({"type": "place", "territory": 1}, "place needs armies"),
        ({"type": "place"}, "place needs territory, armies"),
        ({"type": "place", "territory": 1, "armies": 1, "colour": "red"}, "place doesn't take 'colour'"),
        ({"type": "end_attack", "now": True}, "end_attack doesn't take 'now' .it takes: no other fields."),
        ({"type": "attack", "source": 1}, "attack needs target"),
        ({"type": "trade"}, "trade needs cards"),
        ({"type": "move_in", "count": 3}, "move_in doesn't take 'count'"),
    ],
)
def test_malformed_action_json_is_refused_clearly(data, message):
    with pytest.raises(IllegalActionError, match=message):
        action_from_dict(data)


@pytest.mark.parametrize(
    "data, message",
    [
        ({"type": "place", "territory": "brazil", "armies": 1}, "must be a whole number, not 'brazil'"),
        ({"type": "place", "territory": 1.0, "armies": 1}, "must be a whole number, not 1.0"),
        ({"type": "place", "territory": True, "armies": 1}, "must be a whole number, not True"),
        ({"type": "place", "territory": 99, "armies": 1}, "there's no territory 99"),
        ({"type": "place", "territory": None, "armies": 1}, "must be a whole number, not None"),
        ({"type": "place", "territory": [1], "armies": 1}, "must be a whole number"),
    ],
)
def test_wrong_values_get_through_the_shape_check_and_step_refuses_them(data, message):
    """action_from_dict checks the shape; step() checks the values, once, in the engine."""
    state = new_game(RuleSet(), np.random.default_rng(0))
    action = action_from_dict(data)
    with pytest.raises(IllegalActionError, match=message):
        step(state, action, np.random.default_rng(0))


def test_every_move_of_a_random_game_survives_json():
    rules = RuleSet()
    rng = np.random.default_rng(4)
    state = new_game(rules, rng)
    bots = random_bots(4, 6)
    seen = set()
    while state.phase != "game_over":
        action = bots[state.current_player].choose_action(state)
        back = action_from_dict(json.loads(json.dumps(action_to_dict(action))))
        assert back == action
        seen.add(type(action))
        state = step(state, back, rng)
    assert seen >= {Place, Attack, EndAttack, MoveIn, Fortify, SkipFortify}
