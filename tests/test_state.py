"""Tests for setup, game state, cards and reinforcements (M2 step 2).

Covers CLAUDE.md sections 4.2 (reinforcements), 4.3 (the deck) and 4.4
(random setup) for every player count from 2 to 6. Expected numbers are
typed in here, not taken from the code under test.
"""

from collections import Counter

import numpy as np
import pytest

from engine import cards
from engine import map_classic as m
from engine.game import new_game, reinforcements
from engine.rules import RuleSet
from engine.state import JSON_VERSION, GameState

PLAYER_COUNTS = [2, 3, 4, 5, 6]
SEEDS = range(20)
STARTING_ARMIES = {2: 40, 3: 35, 4: 30, 5: 25, 6: 20}  # section 4.4


def game(num_players=6, seed=0, **rules):
    return new_game(RuleSet(num_players=num_players, **rules), np.random.default_rng(seed))


# --- Random setup (section 4.4) ---------------------------------------------


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_every_territory_is_owned_with_at_least_1_army(n):
    for seed in SEEDS:
        state = game(n, seed)
        assert state.owners.shape == (42,) and state.armies.shape == (42,)
        assert set(state.owners.tolist()) == set(range(n))
        assert (state.armies >= 1).all()


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_each_players_armies_add_up_to_their_starting_armies(n):
    for seed in SEEDS:
        state = game(n, seed)
        assert state.army_counts().tolist() == [STARTING_ARMIES[n]] * n


def test_starting_armies_can_be_set():
    state = game(2, starting_armies=50)
    assert state.army_counts().tolist() == [50, 50]


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_territory_counts_differ_by_at_most_1(n):
    for seed in SEEDS:
        counts = game(n, seed).territory_counts()
        assert counts.sum() == 42
        assert counts.max() - counts.min() <= 1


@pytest.mark.parametrize("n, each", [(2, 21), (3, 14), (6, 7)])
def test_territories_split_exactly_when_42_divides_evenly(n, each):
    assert game(n).territory_counts().tolist() == [each] * n


@pytest.mark.parametrize("n", [4, 5])
def test_the_first_two_players_get_the_extra_territories(n):
    for seed in SEEDS:
        state = game(n, seed)
        counts = state.territory_counts()
        in_turn_order = [counts[p] for p in state.turn_order]
        assert in_turn_order == [42 // n + 1] * 2 + [42 // n] * (n - 2)


def test_starting_armies_are_spread_at_random():
    # Over many games, every territory sometimes gets extra armies, some
    # are left with just 1, and stacks vary in size.
    sizes = Counter()
    got_extra = np.zeros(42, dtype=bool)
    for seed in range(200):
        state = game(6, seed)
        sizes.update(state.armies.tolist())
        got_extra |= state.armies > 1
    assert got_extra.all()
    assert sizes[1] > 0
    assert len(sizes) >= 5


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_the_game_starts_at_the_first_players_reinforce_phase(n):
    state = game(n)
    assert sorted(state.turn_order) == list(range(n))
    assert state.current_player == state.turn_order[0]
    assert state.phase == "reinforce"
    assert state.turn == 1
    assert state.round == 1
    assert state.armies_to_place == reinforcements(state, state.current_player)
    assert state.hands == ((),) * n
    assert state.sets_traded == 0
    assert state.captured_this_turn is False
    assert state.eliminated == ()


def test_turn_order_is_random():
    first = Counter(game(6, seed).turn_order[0] for seed in range(300))
    assert set(first) == set(range(6))


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_same_seed_gives_the_same_game_and_different_seeds_differ(n):
    assert game(n, seed=1) == game(n, seed=1)
    assert game(n, seed=1).to_json() == game(n, seed=1).to_json()
    assert game(n, seed=1) != game(n, seed=2)


def test_the_neutral_player_is_not_built_yet():
    with pytest.raises(NotImplementedError):
        game(2, neutral_player=True)


# --- The deck (section 4.3) -------------------------------------------------


def symbol_counts(pile):
    return Counter(cards.SYMBOL_NAMES[cards.card_symbol(c)] for c in pile)


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_the_deck_has_14_of_each_symbol_plus_2_wilds(n):
    pile = game(n).draw_pile
    assert len(pile) == 44
    assert sorted(pile) == list(range(44))
    assert symbol_counts(pile) == {"infantry": 14, "cavalry": 14, "artillery": 14, "wild": 2}


@pytest.mark.parametrize("wilds", [0, 1, 3])
def test_the_number_of_wild_cards_can_be_set(wilds):
    pile = game(wild_cards=wilds).draw_pile
    assert len(pile) == 42 + wilds
    assert symbol_counts(pile)["wild"] == wilds


def test_there_is_no_deck_without_cards():
    assert game(card_mode="none").draw_pile == ()


def test_the_symbol_pattern_is_the_documented_one():
    # Territory i shows symbol i % 3: infantry, cavalry, artillery, ...
    assert cards.card_symbol(m.TERRITORY_INDEX["alaska"]) == cards.INFANTRY
    assert cards.card_symbol(m.TERRITORY_INDEX["northwest_territory"]) == cards.CAVALRY
    assert cards.card_symbol(m.TERRITORY_INDEX["greenland"]) == cards.ARTILLERY
    assert cards.card_symbol(m.TERRITORY_INDEX["eastern_australia"]) == cards.ARTILLERY  # index 41
    assert cards.card_symbol(42) == cards.WILD and cards.is_wild(43)
    assert not cards.is_wild(41)


def test_the_deck_is_shuffled():
    piles = {game(seed=seed).draw_pile for seed in range(10)}
    assert len(piles) == 10


# --- copy() and JSON --------------------------------------------------------


def mid_game_state():
    """A state with every field away from its starting value."""
    state = game(6, seed=5).copy()
    state.owners[:3] = state.turn_order[2]
    state.armies[7] = 99
    state.current_player = state.turn_order[2]
    state.phase = "attack"
    state.turn = 14
    state.round = 3
    state.armies_to_place = 6
    state.hands = ((0, 13, 42), (), (5,), (), (7, 8, 9, 10), ())
    state.draw_pile = state.draw_pile[9:] + (1, 2)
    state.sets_traded = 3
    state.captured_this_turn = True
    state.eliminated = (state.turn_order[5],)
    return state


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_json_round_trip_gives_an_identical_state(n):
    state = game(n, seed=3)
    again = GameState.from_json(state.to_json())
    assert again == state
    assert again.to_json() == state.to_json()
    assert again.owners.dtype == state.owners.dtype == np.int64
    assert again.armies.dtype == state.armies.dtype == np.int64


def test_json_round_trip_of_a_mid_game_state():
    state = mid_game_state()
    again = GameState.from_json(state.to_json())
    assert again == state
    assert again.hands == state.hands and again.eliminated == state.eliminated


def test_json_keeps_non_default_rules():
    rules = RuleSet(num_players=3, card_mode="progressive", wild_cards=0, starting_armies=40, max_rounds=80)
    state = new_game(rules, np.random.default_rng(0))
    assert GameState.from_json(state.to_json()).rules == rules


def test_json_from_another_version_is_rejected():
    text = game().to_json().replace(f'"version":{JSON_VERSION}', '"version":99')
    assert '"version":99' in text
    with pytest.raises(ValueError):
        GameState.from_json(text)


def test_states_that_differ_in_any_field_are_not_equal():
    state = mid_game_state()
    other = state.copy()
    other.sets_traded += 1
    assert other != state
    other = state.copy()
    other.armies[0] += 1
    assert other != state


def test_copy_is_equal_and_independent():
    state = mid_game_state()
    twin = state.copy()
    assert twin == state
    twin.owners[0] = (twin.owners[0] + 1) % 6
    twin.armies[0] += 5
    twin.turn += 1
    assert state == mid_game_state()  # the original is unchanged
    assert twin.owners is not state.owners and twin.armies is not state.armies


# --- Reinforcements (section 4.2) -------------------------------------------


def state_where_player_0_owns(territory_ids):
    """A 6-player state where player 0 owns exactly these territories."""
    state = game(6).copy()
    state.owners[:] = 1
    state.owners[[m.TERRITORY_INDEX[t] for t in territory_ids]] = 0
    return state


NORTH_AMERICA = [m.TERRITORY_IDS[i] for i in m.CONTINENT_TERRITORIES[m.CONTINENT_INDEX["north_america"]]]
EUROPE = [m.TERRITORY_IDS[i] for i in m.CONTINENT_TERRITORIES[m.CONTINENT_INDEX["europe"]]]
ASIA = [m.TERRITORY_IDS[i] for i in m.CONTINENT_TERRITORIES[m.CONTINENT_INDEX["asia"]]]
AUSTRALIA = ["indonesia", "new_guinea", "western_australia", "eastern_australia"]


@pytest.mark.parametrize("owned", [0, 1, 5, 8])
def test_fewer_than_9_territories_gives_3(owned):
    state = state_where_player_0_owns(NORTH_AMERICA[:owned])
    assert reinforcements(state, 0) == 3


def test_9_territories_gives_3_and_12_gives_4():
    # 8 of North America's 9 plus 1 or 4 of Europe's 7: no whole continent.
    assert reinforcements(state_where_player_0_owns(NORTH_AMERICA[:8] + EUROPE[:1]), 0) == 3
    assert reinforcements(state_where_player_0_owns(NORTH_AMERICA[:8] + EUROPE[:4]), 0) == 4


def test_owning_australia_adds_2():
    state = state_where_player_0_owns(AUSTRALIA + NORTH_AMERICA[:8])  # 12 territories
    assert reinforcements(state, 0) == 4 + 2


def test_owning_asia_adds_7():
    state = state_where_player_0_owns(ASIA)  # 12 territories
    assert reinforcements(state, 0) == 4 + 7


def test_owning_australia_alone_gives_3_plus_2():
    assert reinforcements(state_where_player_0_owns(AUSTRALIA), 0) == 3 + 2


def test_owning_the_whole_map_gives_14_plus_24():
    state = state_where_player_0_owns(m.TERRITORY_IDS)
    assert reinforcements(state, 0) == 42 // 3 + 24


def test_continents_held_by_other_players_give_them_nothing_extra():
    state = state_where_player_0_owns(ASIA)
    # Player 1 owns the other 30 territories, including 5 whole continents.
    assert reinforcements(state, 1) == 30 // 3 + 5 + 2 + 5 + 3 + 2
