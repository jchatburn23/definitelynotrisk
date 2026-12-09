"""HeuristicBot (bots/heuristic_bot.py): legal moves only, the same game from
the same seed, weights saved as JSON, explain(), hidden cards never used,
every bot seeing every move (play_game, the tournament, the web bridge), and
DEFAULT's preference for attacking a runaway leader."""

import copy
import json
import math

import numpy as np
import pytest
from positions import T, board, is_legal, scramble, share_out

import eval.tournament as tournament
from bots.features import FEATURE_GROUPS, FEATURE_NAMES, board_stats
from bots.greedy_bot import GreedyBot
from bots.heuristic_bot import (
    BIG_DECISIONS,
    DEFAULT,
    WEIGHTS_FORMAT,
    HeuristicBot,
    check_weights,
    default_bot,
    describe,
    load_weights,
    save_weights,
    weights_from_json,
    weights_to_json,
)
from bots.random_bot import RandomBot
from engine.actions import Attack, Place, TradeCards, action_to_dict, legal_actions
from engine.game import new_game, observers, play_game, step, winner
from engine.rules import RuleSet
from web.bridge import BOT_KINDS, HumanGame, autoplay_game, check_log, make_bots

# ---- Whole games -----------------------------------------------------------------------


def moves(seed, kinds="hhhhhh", rules=RuleSet()):
    """Play one game, every bot observing every move; yield (state, action,
    bot) for each HeuristicBot move. ``kinds`` has one letter per seat: "h"
    HeuristicBot, "g" GreedyBot, "r" RandomBot."""
    make = {"h": default_bot, "g": GreedyBot, "r": RandomBot}
    bots = [make[k](np.random.default_rng(s)) for k, s in zip(kinds, np.random.SeedSequence(seed).spawn(len(kinds)))]
    watching = observers(bots)
    rng = np.random.default_rng(seed)
    state = new_game(rules, rng)
    while state.phase != "game_over":
        bot = bots[state.current_player]
        action = bot.choose_action(state)
        if isinstance(bot, HeuristicBot):
            yield state, action, bot
        after = step(state, action, rng)
        for observe in watching:
            observe(state, action, after)
        state = after


# Capped at 60 rounds: six champions can stall for 200 rounds with stacks in
# the thousands, which takes minutes a game without the precomputed odds
# table, and 60 rounds see every phase many times over.
GAMES = [
    (0, "hhhhhh", RuleSet(max_rounds=60)),
    (1, "hgrhgr", RuleSet(max_rounds=60)),
    (2, "hhhhhh", RuleSet(fortify_mode="adjacent", max_rounds=60)),
    (3, "hhhhhh", RuleSet(dice_mode="true_random", max_rounds=60)),
    (4, "hhhhhh", RuleSet(card_mode="progressive", territory_card_bonus=False, max_rounds=60)),
    (5, "hhh", RuleSet(num_players=3, max_rounds=60)),
    (6, "hh", RuleSet(num_players=2, max_rounds=60)),
    (7, "hgggg", RuleSet(num_players=5, card_mode="none", max_rounds=60)),
]


@pytest.mark.parametrize("seed, kinds, rules", GAMES)
def test_every_move_is_legal(seed, kinds, rules):
    phases = set()
    for state, action, _ in moves(seed, kinds, rules):
        assert is_legal(state, action), (state.phase, action)
        phases.add(state.phase)
    expected = {"reinforce", "attack", "move_in", "fortify"} | ({"trade"} if rules.card_mode != "none" else set())
    assert expected <= phases


def test_a_split_placement_puts_the_other_half_on_the_planned_territory():
    splits = 0
    for seed in (0, 8, 9):
        previous = None
        for state, action, bot in moves(seed):
            if previous is not None:
                left, first = previous
                assert isinstance(action, Place) and action.armies == left // 2 and action.territory != first
                previous = None
            elif isinstance(action, Place) and action.armies < state.armies_to_place:
                left = state.armies_to_place
                assert action.armies == left - left // 2
                previous = (left, action.territory)
                splits += 1
    assert splits > 0


def test_the_same_seed_gives_the_same_game():
    first = [(s.to_json(), a) for s, a, _ in moves(11)]
    again = [(s.to_json(), a) for s, a, _ in moves(11)]
    other = [(s.to_json(), a) for s, a, _ in moves(12)]
    assert first == again and first != other


def test_ties_are_broken_by_the_rng():
    # Five cards, so a trade is forced. Alaska, Alberta and Western United
    # States are infantry, Northwest Territory cavalry, Greenland artillery:
    # three one-of-each sets pay 10 each (no +2, as player 0 owns none of
    # them), and three infantry pay only 4.
    hand = (T["alaska"], T["alberta"], T["western_united_states"], T["northwest_territory"], T["greenland"])
    state = board({"peru": 1}, phase="trade", armies_to_place=3)
    state.hands = (hand,) + ((),) * 5
    picks = {HeuristicBot(DEFAULT, np.random.default_rng(seed)).choose_action(state) for seed in range(30)}
    assert all(isinstance(p, TradeCards) and {T["northwest_territory"], T["greenland"]} <= set(p.cards) for p in picks)
    assert len(picks) == 3


def test_heuristicbot_beats_randombots():
    summary = tournament.run_tournament("heuristic", "random", seeds=[0], workers=1)
    assert summary["matchup"] == "HeuristicBot v 5 RandomBots"
    assert summary["wins"] >= 5, summary["wins"]  # chance would be 1


# ---- Attacking the leader ----------------------------------------------------------------

MINE = ["ukraine", "scandinavia", "northern_europe", "southern_europe", "ural", "iceland"]
REST = [t for t in T if t not in MINE and t not in ("afghanistan", "middle_east")]
ATTACK_AFGHANISTAN = Attack(T["ukraine"], T["afghanistan"], blitz=True, commit=11)
ATTACK_MIDDLE_EAST = Attack(T["ukraine"], T["middle_east"], blitz=True, commit=11)
LEADER_FEATURES = ("leader_gap", "target_strength", "target_income", "target_closeness", "join_in")


def runaway_leader(leader):
    """Player ``leader`` (1 or 2) owns 12 territories, twice anyone else's 6,
    and every territory has 3 armies. Player 0's Ukraine (12) borders both
    Afghanistan (player 1) and Middle East (player 2), both in Asia: the same
    odds, 11 v 3. Changing ``leader`` swaps every other territory between
    players 1 and 2, so the board is the same except for who is ahead."""
    big, small = REST[:11], REST[11:16]
    shares = {
        0: MINE,
        1: ["afghanistan"] + (big if leader == 1 else small),
        2: ["middle_east"] + (small if leader == 1 else big),
        3: REST[16:22],
        4: REST[22:28],
        5: REST[28:34],
    }
    state = share_out(shares)
    state.armies[T["ukraine"]] = 12
    return state


@pytest.mark.parametrize("leader, target", [(1, ATTACK_AFGHANISTAN), (2, ATTACK_MIDDLE_EAST)])
def test_default_attacks_a_runaway_leader_when_the_odds_are_the_same(leader, target):
    state = runaway_leader(leader)
    territories = state.territory_counts()
    assert territories[leader] == 12 == 2 * max(territories[p] for p in range(6) if p != leader)
    assert board_stats(state.owners.tolist(), state.armies.tolist(), 6).leader == leader
    bot = HeuristicBot(DEFAULT, np.random.default_rng(0))
    action = bot.choose_action(state)
    # The champion attacks the leader; since M5 step 2 it may send only the
    # troops a card grab needs.
    assert isinstance(action, Attack) and (action.source, action.target) == (target.source, target.target)
    reasons = bot.explain(top=len(FEATURE_NAMES))["reasons"]
    assert sum(r["contribution"] for r in reasons if r["feature"] in LEADER_FEATURES) > 0.3


def test_without_the_leader_features_the_choice_no_longer_follows_the_leader():
    blind = dict(DEFAULT, **{f: 0.0 for f in LEADER_FEATURES})
    choices = {HeuristicBot(blind, np.random.default_rng(0)).choose_action(runaway_leader(p)) for p in (1, 2)}
    assert len(choices) == 1  # the same target whoever leads


# ---- Hidden information ----------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 13])
def test_other_players_cards_never_change_a_decision(seed):
    """At every decision, a copy of the bot shown the same state with every
    hidden card shuffled (other hands, the draw pile) makes the same move."""
    bots = [default_bot(np.random.default_rng(s)) for s in np.random.SeedSequence(seed).spawn(6)]
    watching = observers(bots)
    rng, shuffle = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    state = new_game(RuleSet(), rng)
    checked = 0
    while state.phase != "game_over":
        bot = bots[state.current_player]
        twin = copy.deepcopy(bot)  # before it chooses: the same rng and plans
        action = bot.choose_action(state)
        if state.draw_pile or any(state.hands[p] for p in range(6) if p != state.current_player):
            assert twin.choose_action(scramble(state, state.current_player, shuffle)) == action
            checked += 1
        after = step(state, action, rng)
        for observe in watching:
            observe(state, action, after)
        state = after
    assert checked > 300


# ---- Weights -----------------------------------------------------------------------------


def test_weights_survive_a_json_round_trip(tmp_path):
    assert weights_from_json(weights_to_json(DEFAULT)) == DEFAULT
    path = tmp_path / "default.json"
    save_weights(DEFAULT, path, name="default")
    data = json.loads(path.read_text())
    assert data["format"] == WEIGHTS_FORMAT and data["name"] == "default"
    assert list(data["weights"]) == list(FEATURE_NAMES)  # every feature, in order
    assert load_weights(path) == DEFAULT
    tweaked = dict(DEFAULT, attack=-1.234567890123, kingmaking=0.1)
    save_weights(tweaked, path)
    assert load_weights(path) == tweaked
    # Bots made from the loaded weights play exactly the same game.
    save_weights(DEFAULT, path)

    def game(weights):
        bots = [HeuristicBot(weights, np.random.default_rng(s)) for s in np.random.SeedSequence(3).spawn(6)]
        state, n = play_game(RuleSet(), bots, np.random.default_rng(3))
        return state.to_json(), n

    assert game(load_weights(path)) == game(DEFAULT)


def test_missing_weights_count_as_zero_and_bad_ones_are_refused():
    bot = HeuristicBot({"attack": -1.0}, np.random.default_rng(0))
    assert bot.weights["attack"] == -1.0 and bot.weights["win_chance"] == 0.0
    assert len(bot.weights) == len(FEATURE_NAMES)
    with pytest.raises(ValueError, match="unknown features 'clevernes'"):
        check_weights({"clevernes": 1.0})
    for bad in (math.inf, math.nan, "1", True, None):
        with pytest.raises(ValueError, match="finite number"):
            check_weights({"attack": bad})
    with pytest.raises(ValueError, match="not a weights file"):
        weights_from_json(json.dumps({"weights": DEFAULT}))
    with pytest.raises(ValueError, match="version"):
        weights_from_json(json.dumps({"format": WEIGHTS_FORMAT, "version": 99, "weights": DEFAULT}))


# ---- explain() ---------------------------------------------------------------------------


def test_explain_names_real_features_behind_the_last_big_decision():
    assert HeuristicBot(DEFAULT, np.random.default_rng(0)).explain() is None
    explained = 0
    for state, action, bot in moves(4):
        if state.phase == "attack" and len(legal_actions(state)) > 1:
            e = bot.explain()
            assert e["phase"] == "attack" and e["action"] == action_to_dict(action)
            assert e["options"] >= 2 and e["move"] == describe(action) and e["move"] in e["text"]
            assert e["runner_up"] is None or e["runner_up"] <= e["score"] + 1e-9
            contributions = [abs(r["contribution"]) for r in e["reasons"]]
            assert contributions == sorted(contributions, reverse=True) and len(e["reasons"]) <= 5
            for r in e["reasons"]:
                assert r["feature"] in FEATURE_NAMES and r["group"] == FEATURE_GROUPS[r["feature"]]
                assert r["weight"] == DEFAULT[r["feature"]]
                assert r["contribution"] == pytest.approx(r["value"] * r["weight"])
                assert r["feature"] in e["text"]
            explained += 1
        e = bot.explain()
        assert e is None or e["phase"] in BIG_DECISIONS
    assert explained > 100


# ---- Every bot sees every move --------------------------------------------------------------


def test_observers_lists_each_bot_with_observe_once():
    h = default_bot(np.random.default_rng(0))
    r = RandomBot(np.random.default_rng(0))
    found = observers([h, r, h, GreedyBot(np.random.default_rng(0))])
    assert len(found) == 1 and found[0].__self__ is h


def test_play_game_shows_every_move_to_every_bot():
    bots = [default_bot(np.random.default_rng(s)) for s in np.random.SeedSequence(2).spawn(6)]
    state, n = play_game(RuleSet(), bots, np.random.default_rng(2))
    assert all(b.memory.moves_seen == n for b in bots)
    assert len({json.dumps(b.memory.snapshot()) for b in bots}) == 1  # they all saw the same


def test_the_tournament_shows_every_move_to_every_bot(monkeypatch):
    made = []

    def recording(rng):
        bot = default_bot(rng)
        made.append(bot)
        return bot

    monkeypatch.setitem(tournament.BOTS, "heuristic", (recording, "HeuristicBot"))
    game = tournament.play_one(("heuristic", "greedy", 3, 2, RuleSet()))
    assert len(made) == 1 and made[0].memory.moves_seen == game["moves"]


def test_the_web_bridge_shows_every_move_to_every_bot_and_its_log_replays():
    game = autoplay_game(5, human_seat=1, bots="heuristic")
    assert all(isinstance(b, HeuristicBot) for b in game.bots)
    assert all(b.memory.moves_seen == len(game.actions) for b in game.bots)  # the human's seat's bot too
    v = json.loads(game.view())
    assert v["over"] and v["bots"] == {
        "kind": "heuristic",
        "name": "HeuristicBot",
        "plural": "HeuristicBots",
        "about": BOT_KINDS["heuristic"][1],
        "autoplay": "HeuristicBot",
    }
    log = json.loads(game.log())
    assert log["players"] == ["human" if p == 1 else "HeuristicBot" for p in range(6)]
    check = check_log(log)
    assert check["same_state"] and check["same_result"]
    # Through the page's interface it's the same game as six HeuristicBots playing directly.
    state, n = play_game(RuleSet(), make_bots(5, 6, "heuristic"), np.random.default_rng(5))
    assert v["result"]["winner"] == winner(state) and v["result"]["moves"] == n


def test_the_page_can_play_heuristicbots():
    game = HumanGame(0, bots="heuristic")
    assert json.loads(game.start())["ok"]
    while not game.your_turn() and not game.over():
        assert json.loads(game.bot_step())["ok"]
    assert "HeuristicBot" in open("web/index.html").read()
