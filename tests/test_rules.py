"""Tests for the RuleSet (CLAUDE.md sections 4 and 4.6, ground rule 5)."""

import dataclasses

import pytest

from engine.rules import RuleSet


def test_defaults_copy_the_apps_6_player_game():
    rules = RuleSet()
    assert rules.num_players == 6
    assert rules.card_mode == "fixed"
    assert rules.territory_card_bonus is True
    assert rules.wild_cards == 2
    assert rules.fortify_mode == "connected"
    assert rules.dice_mode == "balanced"
    assert rules.setup_mode == "random"
    assert rules.starting_armies is None
    assert rules.neutral_player is False
    assert rules.defender_always_max is True
    assert rules.max_rounds == 200


@pytest.mark.parametrize("n, armies", [(2, 40), (3, 35), (4, 30), (5, 25), (6, 20)])
def test_starting_armies_default_to_the_classic_numbers(n, armies):
    assert RuleSet(num_players=n).starting_armies_each == armies


def test_starting_armies_follow_the_player_count_after_replace():
    rules = dataclasses.replace(RuleSet(num_players=6), num_players=3)
    assert rules.starting_armies_each == 35


def test_starting_armies_can_be_set():
    assert RuleSet(num_players=2, starting_armies=50).starting_armies_each == 50


def test_a_ruleset_cannot_be_changed():
    rules = RuleSet()
    with pytest.raises(dataclasses.FrozenInstanceError):
        rules.num_players = 2


@pytest.mark.parametrize(
    "settings",
    [
        {"num_players": 1},
        {"num_players": 7},
        {"card_mode": "bogus"},
        {"fortify_mode": "anywhere"},
        {"dice_mode": "loaded"},
        {"setup_mode": "manual"},
        {"wild_cards": -1},
        {"max_rounds": 0},
        {"num_players": 6, "starting_armies": 6},  # 7 territories each need 7
        {"num_players": 2, "starting_armies": 20},  # 21 territories each need 21
        {"num_players": 6, "neutral_player": True},
    ],
)
def test_invalid_values_are_rejected(settings):
    with pytest.raises(ValueError):
        RuleSet(**settings)


@pytest.mark.parametrize(
    "settings",
    [
        {"num_players": "6"},
        {"num_players": 6.0},
        {"num_players": True},
        {"wild_cards": 2.5},
        {"starting_armies": "20"},
        {"territory_card_bonus": "yes"},
        {"neutral_player": 0},
        {"defender_always_max": 1},
    ],
)
def test_values_of_the_wrong_type_are_rejected(settings):
    with pytest.raises(TypeError):
        RuleSet(**settings)


def test_the_smallest_possible_starting_armies_are_allowed():
    assert RuleSet(num_players=6, starting_armies=7).starting_armies_each == 7
    assert RuleSet(num_players=4, starting_armies=11).starting_armies_each == 11


def test_replace_checks_the_new_values_too():
    with pytest.raises(ValueError):
        dataclasses.replace(RuleSet(), card_mode="bogus")
