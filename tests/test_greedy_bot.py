"""GreedyBot (bots/greedy_bot.py): legal moves only, and each of its rules.

Whole games check that every move it makes is one ``legal_actions`` lists,
under the default rules and others, and that its attacks follow the win-chance
thresholds. Small boards check each rule on its own.
"""

import numpy as np
import pytest

from bots.greedy_bot import ATTACK_CHANCE, CARD_CHANCE, TIE, GreedyBot, top_items
from bots.random_bot import RandomBot
from engine import map_classic as m
from engine.actions import Attack, EndAttack, Fortify, MoveIn, Place, SkipFortify, TradeCards, legal_actions
from engine.battle import attacker_win_chance
from engine.game import new_game, step
from engine.rules import RuleSet
from eval.tournament import run_tournament

T = m.TERRITORY_INDEX


# ---- Whole games ------------------------------------------------------------------------


def greedy_moves(seed, kinds, rules=RuleSet()):
    """Play one game; yield (state, action) for every GreedyBot move.
    ``kinds`` is one letter per seat: "g" for GreedyBot, "r" for RandomBot."""
    rng = np.random.default_rng(seed)
    bots = [
        (GreedyBot if k == "g" else RandomBot)(np.random.default_rng(s))
        for k, s in zip(kinds, np.random.SeedSequence(seed).spawn(len(kinds)))
    ]
    state = new_game(rules, rng)
    while state.phase != "game_over":
        action = bots[state.current_player].choose_action(state)
        if kinds[state.current_player] == "g":
            yield state, action
        state = step(state, action, rng)


GAMES = [
    (0, "gggggg", RuleSet()),
    (1, "gggggg", RuleSet()),
    (2, "grrrrr", RuleSet()),
    (3, "rgrgrg", RuleSet()),
    (4, "gggggg", RuleSet(fortify_mode="adjacent")),
    (5, "gggggg", RuleSet(dice_mode="true_random")),
    (6, "gggggg", RuleSet(card_mode="progressive", territory_card_bonus=False)),
    (7, "ggg", RuleSet(num_players=3)),
    (8, "gg", RuleSet(num_players=2)),
]


@pytest.mark.parametrize("seed, kinds, rules", GAMES)
def test_every_move_is_one_legal_actions_lists(seed, kinds, rules):
    phases = set()
    for state, action in greedy_moves(seed, kinds, rules):
        assert action in legal_actions(state), (state.phase, action)
        phases.add(state.phase)
    assert {"reinforce", "attack", "move_in", "fortify", "trade"} <= phases


@pytest.mark.parametrize("seed, kinds, rules", GAMES[:4])
def test_attacks_follow_the_win_chance_thresholds(seed, kinds, rules):
    for state, action in greedy_moves(seed, kinds, rules):
        if state.phase != "attack":
            continue
        me, owners, armies = state.current_player, state.owners, state.armies
        chances = [
            attacker_win_chance(int(armies[s]) - 1, int(armies[t]))
            for s in range(m.NUM_TERRITORIES)
            if owners[s] == me and armies[s] >= 2
            for t in m.NEIGHBOURS[s]
            if owners[t] != me
        ]
        best = max(chances, default=0.0)
        if isinstance(action, Attack):
            assert action.blitz and action.commit == armies[action.source] - 1
            chance = attacker_win_chance(int(action.commit), int(armies[action.target]))
            if best >= ATTACK_CHANCE:
                assert chance >= ATTACK_CHANCE
            else:  # the one easy capture for a card
                assert not state.captured_this_turn and CARD_CHANCE <= chance == best
        else:
            assert isinstance(action, EndAttack)
            assert best < ATTACK_CHANCE
            assert state.captured_this_turn or best < CARD_CHANCE


@pytest.mark.parametrize("seed, kinds, rules", GAMES[:4])
def test_it_always_places_every_army_at_once(seed, kinds, rules):
    for state, action in greedy_moves(seed, kinds, rules):
        if state.phase == "reinforce":
            assert action == Place(action.territory, state.armies_to_place)


def test_it_trades_whenever_it_can():
    for state, action in greedy_moves(1, "gggggg"):
        if state.phase == "trade":
            assert isinstance(action, TradeCards)


def test_the_same_rng_gives_the_same_game():
    first = [(s.to_json(), a) for s, a in greedy_moves(9, "gggggg")]
    again = [(s.to_json(), a) for s, a in greedy_moves(9, "gggggg")]
    assert first == again


def test_greedybot_beats_randombots():
    summary = run_tournament("greedy", "random", seeds=range(2), workers=1)
    assert summary["games"] == 12
    assert summary["wins"] >= 8, summary["wins"]  # chance would be 2
    assert summary["average_position"] < 2.0


# ---- Small boards: one rule at a time ---------------------------------------------------


def board(mine, others=None, phase="attack", rules=RuleSet(), **state_fields):
    """Player 0's turn in ``phase``. ``mine`` is {territory id: armies} for
    player 0; ``others`` is {territory id: (player, armies)}; every other
    territory belongs to player 1 with 1 army. Turn order 0, 1, 2, ..."""
    state = new_game(rules, np.random.default_rng(0)).copy()
    state.owners[:] = 1
    state.armies[:] = 1
    for tid, armies in mine.items():
        state.owners[T[tid]], state.armies[T[tid]] = 0, armies
    for tid, (player, armies) in (others or {}).items():
        state.owners[T[tid]], state.armies[T[tid]] = player, armies
    state.turn_order = tuple(range(rules.num_players))
    state.current_player = 0
    state.phase = phase
    state.hands = ((),) * rules.num_players
    for field, value in state_fields.items():
        setattr(state, field, value)
    return state


def choose(state, seed=0):
    action = GreedyBot(np.random.default_rng(seed)).choose_action(state)
    assert action in legal_actions(state), action
    return action


# Card ids are territory indices; territory i shows symbol i % 3 (I, C, A). 42 is wild.
ALASKA, NORTHWEST, GREENLAND, ALBERTA, ONTARIO = 0, 1, 2, 3, 4  # I, C, A, I, C
WESTERN_US = 6  # I


def test_it_trades_the_best_paying_set_counting_the_territory_bonus():
    hand = (ALASKA, ALBERTA, WESTERN_US, NORTHWEST, GREENLAND)  # III = 4; three I + C + A sets = 10
    state = board({"alberta": 1}, phase="trade", armies_to_place=3)
    state.hands = (hand,) + ((),) * 5
    # Only the set with Alberta, which player 0 owns, pays 10 + 2.
    assert choose(state) == TradeCards((ALBERTA, NORTHWEST, GREENLAND))


def test_ties_between_sets_are_broken_by_the_rng():
    hand = (ALASKA, ALBERTA, WESTERN_US, NORTHWEST, GREENLAND)
    state = board({"peru": 1}, phase="trade", armies_to_place=3)
    state.hands = (hand,) + ((),) * 5
    picks = {choose(state, seed) for seed in range(20)}
    assert picks == {TradeCards(s) for s in [(ALASKA, NORTHWEST, GREENLAND), (ALBERTA, NORTHWEST, GREENLAND),
                                             (WESTERN_US, NORTHWEST, GREENLAND)]}  # fmt: skip



def test_scores_within_1e_9_count_as_a_tie():
    # A sure win can come out as 1.0 on one computer and 0.9999999999999999
    # on another; both must tie, so the rng breaks the tie the same way.
    assert top_items([(1.0, "a"), (0.9999999999999999, "b"), (0.99, "c")]) == ["a", "b"]
    assert top_items([(0.5, "a"), (0.5 - TIE / 2, "b"), (0.5 - 2 * TIE, "c")]) == ["a", "b"]
    assert top_items([(3, "a"), (2, "b")]) == ["a"]


def test_tuple_scores_tie_number_by_number():
    options = [
        ((True, 0, 1.0), "a"),
        ((True, 0, 0.9999999999999999), "b"),  # ties with a
        ((True, 0, 0.9), "c"),  # loses on the last number
        ((False, 5, 1.0), "d"),  # loses on the first
    ]
    assert top_items(options) == ["a", "b"]
    # A near-tie on an early number doesn't decide; the next number does.
    assert top_items([((1.0, 1), "a"), ((1.0 - 1e-15, 2), "b")]) == ["b"]


def test_it_places_everything_where_it_can_best_attack_its_target_continent():
    # 3 of Australia's 4: the target. New Guinea and Western Australia border
    # Eastern Australia (2 armies); Western Australia has more armies.
    mine = {"indonesia": 9, "new_guinea": 3, "western_australia": 5, "alaska": 20}
    state = board(mine, {"eastern_australia": (2, 2)}, phase="reinforce", armies_to_place=7)
    assert choose(state) == Place(T["western_australia"], 7)


def test_under_pressure_it_places_everything_on_the_threatened_border():
    # It owns Australia, and Siam's 10 armies can take Indonesia (2).
    mine = {"indonesia": 2, "new_guinea": 1, "western_australia": 1, "eastern_australia": 1, "peru": 30}
    state = board(mine, {"siam": (3, 10)}, phase="reinforce", armies_to_place=4)
    assert attacker_win_chance(9, 2) >= 0.5
    assert choose(state) == Place(T["indonesia"], 4)
    # With Siam weak there's no pressure: it builds up to attack instead.
    state.armies[T["siam"]] = 1
    assert choose(state) != Place(T["indonesia"], 4)


def test_it_prefers_knocking_a_player_out_and_more_so_one_holding_cards():
    # Peru (3 armies) is player 2's only territory and Japan (3) player 3's.
    # From Brazil (10) it could also hit North Africa (1 army), which is weaker.
    mine = {"brazil": 10, "kamchatka": 10}
    others = {"peru": (2, 3), "japan": (3, 3), "north_africa": (1, 1)}
    state = board(mine, others)
    state.hands = ((), (), (5,), (8, 11), (), ())
    assert choose(state) == Attack(T["kamchatka"], T["japan"], blitz=True, commit=9)
    state.hands = ((), (), (5, 8, 11), (), (), ())
    assert choose(state) == Attack(T["brazil"], T["peru"], blitz=True, commit=9)
    # With no cards either way, the target continent decides: South America
    # (it owns 1 of 4) over Asia (1 of 12).
    state.hands = ((),) * 6
    assert {choose(state, seed) for seed in range(10)} == {Attack(T["brazil"], T["peru"], blitz=True, commit=9)}


def test_it_prefers_its_target_continent_then_weak_territories():
    # Target: South America (it owns 3 of 4). Argentina (4 armies) is in it;
    # North Africa (1 army) isn't. Both are likely wins from Brazil (12).
    mine = {"brazil": 12, "venezuela": 1, "peru": 1}
    state = board(mine, {"argentina": (1, 4), "north_africa": (1, 1)})
    assert attacker_win_chance(11, 4) >= ATTACK_CHANCE
    assert choose(state) == Attack(T["brazil"], T["argentina"], blitz=True, commit=11)
    # Out of the target continent, the weakest goes first.
    others = {"iceland": (1, 3), "scandinavia": (1, 2), "western_europe": (1, 2), "northern_europe": (1, 1)}
    state = board({"great_britain": 12}, others)
    target = GreedyBot(np.random.default_rng(0)).target_continent(state.owners.tolist(), 0)
    assert target == m.CONTINENT_INDEX["europe"]
    assert choose(state) == Attack(T["great_britain"], T["northern_europe"], blitz=True, commit=11)


def easy_chance_board(captured):
    """Player 0's only attack has a win chance between 0.6 and 0.7."""
    for a, d in [(a, d) for a in range(1, 30) for d in range(1, 30)]:
        if CARD_CHANCE <= attacker_win_chance(a, d) < ATTACK_CHANCE:
            break
    state = board({"argentina": a + 1}, {"peru": (1, d), "brazil": (1, 50)}, captured_this_turn=captured)
    return state, a, d


def test_with_no_capture_yet_it_takes_one_easy_attack_for_a_card():
    state, a, _ = easy_chance_board(captured=False)
    assert choose(state) == Attack(T["argentina"], T["peru"], blitz=True, commit=a)


def test_after_a_capture_it_stops_below_the_attack_threshold():
    state, _, _ = easy_chance_board(captured=True)
    assert choose(state) == EndAttack()


def test_it_ends_its_attacks_when_nothing_is_likely_enough():
    state = board({"argentina": 3}, {"peru": (1, 5), "brazil": (1, 5)})
    assert choose(state) == EndAttack()


def test_move_in_all_but_one_when_the_source_is_safe():
    # Argentina took Peru; its only other neighbour, Brazil, is its own.
    state = board({"argentina": 9, "brazil": 2, "peru": 0}, phase="move_in", pending_move_in=(T["argentina"], T["peru"], 3))
    assert choose(state) == MoveIn(8)


def test_move_in_about_half_when_the_source_still_borders_an_enemy():
    state = board({"brazil": 9, "peru": 0}, phase="move_in", pending_move_in=(T["brazil"], T["peru"], 3))
    assert choose(state) == MoveIn(4)  # 9 // 2: 5 stay in Brazil


def south_america_fortify(rules=RuleSet()):
    """Player 0 owns South America and Central America. Interior: Venezuela,
    Peru, Argentina. Borders: Central America (threat 9 + 1 - 1 = 9) and
    Brazil (threat 3 - 1 = 2). Argentina is the biggest interior stack."""
    mine = {"central_america": 1, "venezuela": 2, "peru": 3, "brazil": 1, "argentina": 7}
    others = {"western_united_states": (2, 9), "eastern_united_states": (2, 1), "north_africa": (3, 3)}
    return board(mine, others, phase="fortify", rules=rules)


def test_it_fortifies_its_biggest_interior_stack_to_its_most_threatened_border():
    assert choose(south_america_fortify()) == Fortify(T["argentina"], T["central_america"], 6)


def test_with_adjacent_fortify_it_only_reaches_neighbouring_borders():
    state = south_america_fortify(RuleSet(fortify_mode="adjacent"))
    assert choose(state) == Fortify(T["argentina"], T["brazil"], 6)


def test_it_skips_fortify_with_no_interior_stack():
    state = south_america_fortify()
    for tid in ("venezuela", "peru", "argentina"):
        state.armies[T[tid]] = 1
    assert choose(state) == SkipFortify()
