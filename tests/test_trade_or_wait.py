"""Trade now or wait (M5 step 1): the deck's odds (bots/deck.py), the public
pile in Memory, and the trade features (bots/features.py) moving the right
way in hand-made hands, using only what the player can see."""

import itertools

import numpy as np
import pytest
from positions import T, board, scramble

from bots.deck import (
    best_set,
    deck_size,
    forced_trade_armies,
    next_card_odds,
    symbol_counts,
    ten_or_wild_chance,
    unseen_counts,
)
from bots.features import Context, as_dict, dense
from bots.heuristic_bot import DEFAULT, DEFAULT_M5S2, HeuristicBot, default_bot
from bots.memory import Memory
from engine.actions import SkipTrade, TradeCards
from engine.cards import fixed_value, valid_sets
from engine.game import new_game, observers, step
from engine.rules import RuleSet

# Card ids: territory i shows symbol i % 3 (infantry, cavalry, artillery); 42 and 43 are wild.
INF, CAV, ART, WILD = (0, 3, 6, 9, 12), (1, 4, 7, 10, 13), (2, 5, 8, 11, 14), (42, 43)


def trade_position(hand, mine=None, others=None, to_place=3, rules=None):
    """Player 0's trade phase holding ``hand``; player 0 owns ``mine``
    (Peru with 2 if not given), so none of the cards' territories."""
    state = board(mine or {"peru": 2}, others, phase="trade", rules=rules, armies_to_place=to_place)
    state.hands = (tuple(hand),) + ((),) * (state.num_players - 1)
    return state


def margin(state, cards, weights=DEFAULT):
    """How much more the bot scores trading ``cards`` than skipping."""
    bot = HeuristicBot(weights, np.random.default_rng(0))
    scores = {type(a): s for s, a, _, _ in bot.options(state) if isinstance(a, SkipTrade) or a.cards == tuple(cards)}
    return scores[TradeCards] - scores[SkipTrade]


# ---- The deck's odds ---------------------------------------------------------------------


def test_best_set_pays_what_the_engine_pays_for_every_small_hand():
    reps = {0: INF, 1: CAV, 2: ART, 3: WILD}
    for counts in itertools.product(range(6), range(6), range(6), range(3)):
        if sum(counts) > 6:
            continue
        hand = [c for s in range(4) for c in reps[s][: counts[s]]]
        assert best_set(counts)[0] == max((fixed_value(s) for s in valid_sets(hand)), default=0), counts


def test_the_unseen_cards_are_the_deck_less_my_hand_and_the_traded_cards_in_the_pile():
    rules = RuleSet()
    assert deck_size(rules) == 44 and deck_size(RuleSet(card_mode="none")) == 0
    assert unseen_counts(rules, ()) == (14, 14, 14, 2)
    assert unseen_counts(rules, (INF[0], CAV[0], CAV[1])) == (13, 12, 14, 2)
    assert unseen_counts(rules, (INF[0],), (ART[0], ART[1], WILD[0])) == (13, 14, 12, 1)


def test_infantry_cavalry_cavalry_needs_artillery_or_a_wild_for_a_10():
    # The hand from my brief. It isn't a set yet, so there's nothing to trade:
    # one more card makes a 10 if it's artillery (14 unseen) or a wild (2) of 41.
    hand = (INF[0], CAV[0], CAV[1])
    odds = next_card_odds(RuleSet(), hand, (), 41)
    assert odds == pytest.approx((13 / 41, 12 / 41, 14 / 41, 2 / 41))
    assert ten_or_wild_chance(symbol_counts(hand), odds) == pytest.approx(16 / 41)
    # Three infantry can't become a 10 with one card: only a wild counts.
    three = (INF[0], INF[1], INF[2])
    assert ten_or_wild_chance(symbol_counts(three), next_card_odds(RuleSet(), three, (), 41)) == pytest.approx(2 / 41)


def test_traded_cards_waiting_in_the_pile_change_the_odds_and_the_last_ones_are_certain():
    hand = (INF[0], CAV[0], CAV[1])
    known = (ART[0], ART[1], ART[2])  # a traded set of artillery at the bottom
    odds = next_card_odds(RuleSet(), hand, known, 30)
    assert odds[2] + odds[3] == pytest.approx((11 + 2) / 38)
    # Only known cards left in the pile: the next card is the first of them.
    assert next_card_odds(RuleSet(), hand, known, 3) == (0.0, 0.0, 1.0, 0.0)
    assert next_card_odds(RuleSet(), hand, (INF[3],) + known, 4) == (1.0, 0.0, 0.0, 0.0)
    assert next_card_odds(RuleSet(), hand, known, 0) == (0.0, 0.0, 0.0, 0.0)


def test_forced_trades_after_a_knockout_pay_the_best_sets_until_fewer_than_5():
    rules = RuleSet()
    assert forced_trade_armies(rules, (INF[0], CAV[0]), 2, 0) == 0  # 4 cards: no trade
    # 4 cards of mine + 1 taken: one trade of the best set; a 10 needs artillery or a wild.
    hand = (INF[0], CAV[0], CAV[1], CAV[2])
    unseen = unseen_counts(rules, hand)
    p10 = (unseen[2] + unseen[3]) / sum(unseen)
    assert forced_trade_armies(rules, hand, 1, 0) == pytest.approx(10 * p10 + 6 * (1 - p10))
    # Progressive cards pay the next sets' values.
    assert forced_trade_armies(RuleSet(card_mode="progressive"), hand, 1, 2) == 8
    assert forced_trade_armies(RuleSet(card_mode="none"), hand, 1, 0) == 0


# ---- The pile in memory --------------------------------------------------------------------


@pytest.mark.parametrize("seed", [2, 9])
def test_memory_knows_which_traded_cards_are_still_in_the_pile(seed):
    """In a whole game, the cards Memory lists are always exactly the bottom
    of the real draw pile, and it never lists more than the pile holds.
    Played by the hand-set M5 step 2 weights, whose games trade enough for
    the pile to come round (six evolved champions can sit out 200 rounds
    without trading much)."""
    bots = [HeuristicBot(DEFAULT_M5S2, np.random.default_rng(s)) for s in np.random.SeedSequence(seed).spawn(6)]
    watching = observers(bots)
    rng = np.random.default_rng(seed)
    state = new_game(RuleSet(), rng)
    memory = Memory(6)
    popped = 0
    while state.phase != "game_over":
        action = bots[state.current_player].choose_action(state)
        after = step(state, action, rng)
        for observe in watching:
            observe(state, action, after)
        before_known = len(memory.pile_known)
        memory.observe(state, action, after)
        popped += len(memory.pile_known) < before_known
        known = memory.pile_known
        assert len(known) <= len(after.draw_pile)
        assert list(after.draw_pile[len(after.draw_pile) - len(known) :]) == known
        state = after
    assert popped > 0, "the pile should have come round to the traded cards"


# ---- The trade features ---------------------------------------------------------------------


def test_waiting_is_worth_more_with_better_odds_of_a_10():
    # Three cavalry (6) plus an infantry: artillery or a wild next makes a 10.
    good = trade_position((INF[0], CAV[0], CAV[1], CAV[2]))
    f = as_dict(dense(Context(good, 0).trade_terms((CAV[0], CAV[1], CAV[2]))))
    assert f["wait_for_ten"] == pytest.approx(16 / 40 * (10 - 6) / 10)
    assert f["forced_next_turn"] == 1
    # Three artillery (8) with nothing else: only a wild helps, and it adds less.
    poor = trade_position((ART[0], ART[1], ART[2]))
    g = as_dict(dense(Context(poor, 0).trade_terms((ART[0], ART[1], ART[2]))))
    assert g["wait_for_ten"] == pytest.approx(2 / 41 * (10 - 8) / 10)
    assert g["forced_next_turn"] == 0
    # A set that pays 10 already has nothing to wait for.
    ten = trade_position((INF[0], CAV[0], ART[0]))
    assert as_dict(dense(Context(ten, 0).trade_terms((INF[0], CAV[0], ART[0]))))["wait_for_ten"] == 0
    # DEFAULT leans towards waiting with the first hand and trades the second.
    assert margin(good, (CAV[0], CAV[1], CAV[2])) < 0 < margin(poor, (ART[0], ART[1], ART[2]))
    assert HeuristicBot(DEFAULT, np.random.default_rng(0)).choose_action(good) == SkipTrade()


def test_a_wild_isnt_spent_on_a_4_when_one_more_card_makes_a_10():
    state = trade_position((INF[0], INF[1], WILD[0]))
    f = as_dict(dense(Context(state, 0).trade_terms((INF[0], INF[1], WILD[0]))))
    # Cavalry, artillery or the other wild next: a 10.
    assert f["wait_for_ten"] == pytest.approx((14 + 14 + 1) / 41 * (10 - 4) / 10)
    assert HeuristicBot(DEFAULT, np.random.default_rng(0)).choose_action(state) == SkipTrade()


def test_a_threatened_continent_leans_towards_trading():
    # Four cards, three cavalry (6): with nothing threatened DEFAULT waits.
    hand = (INF[0], CAV[0], CAV[1], CAV[2])
    australia = {"indonesia": 4, "new_guinea": 1, "western_australia": 1, "eastern_australia": 1}
    safe = trade_position(hand, australia, to_place=5)
    threatened = trade_position(hand, australia, {"siam": (1, 14)}, to_place=5)
    cavalry = (CAV[0], CAV[1], CAV[2])
    assert as_dict(dense(Context(safe, 0).trade_terms(cavalry)))["trade_defends"] == 0
    cut = as_dict(dense(Context(threatened, 0).trade_terms(cavalry)))["trade_defends"]
    ctx = Context(threatened, 0)
    indonesia = T["indonesia"]
    expected = 2 / 7 * (ctx.take_chance(indonesia, 4 + 5) - ctx.take_chance(indonesia, 4 + 5 + 6))
    assert cut == pytest.approx(expected) and cut > 0.05
    assert margin(threatened, cavalry) > margin(safe, cavalry)
    # North America is worth more: the threat there tips DEFAULT into trading.
    america = {t: 2 for t in ("alaska", "northwest_territory", "greenland", "alberta", "ontario", "quebec",
                              "western_united_states", "eastern_united_states", "central_america")}
    calm = trade_position(hand, america, to_place=8)
    attacked = trade_position(hand, america, {"kamchatka": (1, 16)}, to_place=8)
    assert margin(attacked, cavalry) > margin(calm, cavalry)
    bot = HeuristicBot(DEFAULT, np.random.default_rng(0))
    assert bot.choose_action(calm) == SkipTrade()
    assert isinstance(bot.choose_action(attacked), TradeCards)


def test_armies_that_make_a_knockout_possible_lean_towards_trading():
    # Player 2 holds only Brazil (9 armies) and 3 cards; I hold Venezuela next to it.
    hand = (INF[0], CAV[0], CAV[1], CAV[2])
    state = trade_position(hand, {"venezuela": 4}, {"brazil": (2, 9)}, to_place=3, rules=RuleSet(dice_mode="true_random"))
    state.hands = (hand, (), (20, 23, 26), (), (), ())
    cavalry = (CAV[0], CAV[1], CAV[2])
    f = as_dict(dense(Context(state, 0).trade_terms(cavalry)))
    ctx = Context(state, 0)
    without = ctx.planner.best(2, 3).chance
    with_set = ctx.planner.best(2, 3 + 6).chance
    assert f["trade_knockout"] == pytest.approx(with_set - without) and f["trade_knockout"] > 0.2
    # Nobody to knock out who holds cards: nothing to gain.
    state.hands = (hand, (), (), (), (), ())
    assert as_dict(dense(Context(state, 0).trade_terms(cavalry))).get("trade_knockout", 0) == 0


def test_the_trade_features_never_read_other_players_cards():
    """In real trade decisions (memory included), shuffling every card the
    player can't see changes none of the trade features."""
    seed = 4
    bots = [default_bot(np.random.default_rng(s)) for s in np.random.SeedSequence(seed).spawn(6)]
    watching = observers(bots)
    rng, shuffle = np.random.default_rng(seed), np.random.default_rng(1)
    state = new_game(RuleSet(), rng)
    checked = waited = 0
    while state.phase != "game_over":
        me = state.current_player
        bot = bots[me]
        if state.phase == "trade":
            fooled = scramble(state, me, shuffle)
            for cards in valid_sets(state.hands[me]):
                real = dense(Context(state, me, bot.memory).trade_terms(cards))
                assert dense(Context(fooled, me, bot.memory).trade_terms(cards)) == real
                checked += 1
        action = bot.choose_action(state)
        waited += isinstance(action, SkipTrade)
        after = step(state, action, rng)
        for observe in watching:
            observe(state, action, after)
        state = after
    assert checked > 30 and waited > 0
