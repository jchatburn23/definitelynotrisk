"""TurtleBot (bots/turtle_bot.py): legal moves only, the same game from the
same seed, and its strategy in hand-made positions: take Australia, stack
its border, attack only for a card, a knockout chain or a breakout."""

import numpy as np
import pytest
from positions import T, board

import eval.tournament as tournament
from bots.greedy_bot import GreedyBot
from bots.heuristic_bot import default_bot
from bots.random_bot import RandomBot
from bots.turtle_bot import BREAKOUT_MIN, BREAKOUT_RATIO, CARD_CHANCE, TurtleBot
from engine import battle
from engine.actions import Attack, EndAttack, MoveIn, Place, legal_actions
from engine.game import new_game, observers, play_game, step
from engine.map_classic import CONTINENT_INDEX, CONTINENT_TERRITORIES
from engine.rules import RuleSet

AUSTRALIA = ("indonesia", "new_guinea", "western_australia", "eastern_australia")


def is_legal(state, action) -> bool:
    """One of ``legal_actions``, or a blitz committing fewer troops than all
    (``step()`` accepts any commit from 1 to all but one)."""
    if action in legal_actions(state):
        return True
    return (
        isinstance(action, Attack)
        and action.blitz
        and Attack(action.source, action.target, blitz=True, commit=int(state.armies[action.source]) - 1) in legal_actions(state)
        and 1 <= action.commit < int(state.armies[action.source]) - 1
    )


GAMES = [
    (0, "tttttt", RuleSet()),
    (1, "thhhhh", RuleSet()),
    (2, "tgrhgr", RuleSet()),
    (3, "tttttt", RuleSet(fortify_mode="adjacent")),
    (4, "thhhhh", RuleSet(dice_mode="true_random")),
    (5, "tgggg", RuleSet(num_players=5, card_mode="none")),
    (6, "tt", RuleSet(num_players=2)),
    (7, "ttg", RuleSet(num_players=3, card_mode="progressive", territory_card_bonus=False)),
]


@pytest.mark.parametrize("seed, kinds, rules", GAMES)
def test_every_move_is_legal(seed, kinds, rules):
    make = {"t": TurtleBot, "h": default_bot, "g": GreedyBot, "r": RandomBot}
    bots = [make[k](np.random.default_rng(s)) for k, s in zip(kinds, np.random.SeedSequence(seed).spawn(len(kinds)))]
    watching = observers(bots)
    rng = np.random.default_rng(seed)
    state = new_game(rules, rng)
    phases = set()
    while state.phase != "game_over":
        bot = bots[state.current_player]
        action = bot.choose_action(state)
        if isinstance(bot, TurtleBot):
            assert is_legal(state, action), (state.phase, action)
            phases.add(state.phase)
        after = step(state, action, rng)
        for observe in watching:
            observe(state, action, after)
        state = after
    assert {"reinforce", "attack", "fortify"} <= phases


def test_the_same_seed_gives_the_same_game():
    def play():
        bots = [TurtleBot(np.random.default_rng(s)) for s in np.random.SeedSequence(3).spawn(6)]
        state, moves = play_game(RuleSet(), bots, np.random.default_rng(3))
        return state.to_json(), moves

    assert play() == play()


def play_turn(state, bot, rng):
    """Let ``bot`` play the rest of the current player's turn. Returns the
    state when the next turn starts and the moves it made."""
    turn, made = state.turn, []
    while state.turn == turn and state.phase != "game_over":
        action = bot.choose_action(state)
        made.append(action)
        state = step(state, action, rng)
    return state, made


def test_it_takes_australia_when_it_can():
    # Siam (20) next to Australia, held by player 2 with 1 army on each.
    state = board({"siam": 20}, {t: (2, 1) for t in AUSTRALIA}, phase="reinforce", armies_to_place=3)
    bot = TurtleBot(np.random.default_rng(0))
    assert bot.home_continent(state.owners.tolist(), state.armies.tolist(), 0) == CONTINENT_INDEX["australia"]
    first = bot.choose_action(state)
    assert first == Place(T["siam"], 3)  # where it attacks into Australia from
    after, made = play_turn(state, bot, np.random.default_rng(0))
    assert all(after.owners[t] == 0 for t in CONTINENT_TERRITORIES[CONTINENT_INDEX["australia"]])
    assert all(a.target in {T[t] for t in AUSTRALIA} for a in made if isinstance(a, Attack))


def test_it_prefers_australia_to_south_america_and_keeps_its_home():
    # A foothold in both, equally easy: Australia.
    state = board({"siam": 6, "north_africa": 6}, {"indonesia": (2, 2), "brazil": (2, 2)})
    bot = TurtleBot(np.random.default_rng(0))
    owners, armies = state.owners.tolist(), state.armies.tolist()
    assert bot.home_continent(owners, armies, 0) == CONTINENT_INDEX["australia"]
    # South America only a little easier: it keeps Australia.
    armies[T["north_africa"]] = 9
    assert bot.home_continent(owners, armies, 0) == CONTINENT_INDEX["australia"]


def holding_australia(indonesia, siam=5, **fields):
    """Player 0 holds Australia: Indonesia has ``indonesia`` armies, the rest
    1; Siam belongs to player 1 with ``siam``. Player 0 attacks."""
    mine = {"indonesia": indonesia, "new_guinea": 1, "western_australia": 1, "eastern_australia": 1}
    return board(mine, {"siam": (1, siam)}, **fields)


def test_once_it_holds_australia_it_stacks_the_border():
    state = holding_australia(10, phase="reinforce", armies_to_place=7)
    assert TurtleBot(np.random.default_rng(0)).choose_action(state) == Place(T["indonesia"], 7)


def test_it_takes_a_card_with_as_few_troops_as_will_do_and_moves_in_the_fewest():
    state = holding_australia(30, siam=1)
    bot = TurtleBot(np.random.default_rng(0))
    action = bot.choose_action(state)
    k = action.commit
    assert action == Attack(T["indonesia"], T["siam"], blitz=True, commit=k)
    assert k < 29
    assert battle.attacker_win_chance(k, 1) >= CARD_CHANCE > battle.attacker_win_chance(k - 1, 1)
    after = step(state, action, np.random.default_rng(0))
    assert after.phase == "move_in"
    fewest = after.pending_move_in[2]
    assert bot.choose_action(after) == MoveIn(fewest)


def test_with_its_card_earned_and_nothing_to_break_out_for_it_stops():
    state = holding_australia(30, siam=1, captured_this_turn=True)
    assert TurtleBot(np.random.default_rng(0)).choose_action(state) == EndAttack()
    no_cards = holding_australia(30, siam=1, rules=RuleSet(card_mode="none"))
    assert TurtleBot(np.random.default_rng(0)).choose_action(no_cards) == EndAttack()


def test_it_breaks_out_when_its_stack_dwarfs_its_neighbours():
    # Decided at the turn's first attack, before any card grab, and kept for the turn.
    stack = max(BREAKOUT_MIN, int(BREAKOUT_RATIO * 5)) + 5
    state = holding_australia(stack, siam=5)
    bot = TurtleBot(np.random.default_rng(0))
    assert bot.breakout(state)
    action = bot.choose_action(state)
    assert action == Attack(T["indonesia"], T["siam"], blitz=True, commit=stack - 1)
    rng = np.random.default_rng(0)
    after = step(state, action, rng)
    source, target, _ = after.pending_move_in
    move = bot.choose_action(after)
    assert move == MoveIn(int(after.armies[source]) - 1)  # the stack moves on
    after = step(after, move, rng)
    assert after.captured_this_turn
    nxt = bot.choose_action(after)  # still sweeping, now from Siam
    assert isinstance(nxt, Attack) and nxt.source == target and nxt.commit == int(after.armies[target]) - 1
    # A stack that doesn't dwarf its neighbour waits (after its card).
    waiting = holding_australia(BREAKOUT_MIN - 1, siam=5, captured_this_turn=True)
    assert not bot.breakout(waiting)
    assert TurtleBot(np.random.default_rng(0)).choose_action(waiting) == EndAttack()


def test_it_attacks_when_a_knockout_chain_is_on():
    # Player 2 holds only Siam (2) and 3 cards; with its own 2 that's a trade.
    mine = {"indonesia": 12, "new_guinea": 1, "western_australia": 1, "eastern_australia": 1}
    state = board(mine, {"siam": (2, 2)}, captured_this_turn=True)
    state.hands = ((0, 1), (), (5, 8, 11), (), (), ())
    bot = TurtleBot(np.random.default_rng(0))
    assert bot.choose_action(state) == Attack(T["indonesia"], T["siam"], blitz=True, commit=11)
    state.hands = ((), (), (5, 8, 11), (), (), ())  # 3 cards: no trade straight away
    assert TurtleBot(np.random.default_rng(0)).choose_action(state) == EndAttack()


def test_the_tournament_knows_turtlebot():
    assert tournament.BOTS["turtle"][1] == "TurtleBot"
    summary = tournament.run_tournament("turtle", "greedy", [0], workers=1)
    assert summary["games"] == 6 and summary["matchup"] == "TurtleBot v 5 GreedyBots"
