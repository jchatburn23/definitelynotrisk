"""HumanGame in web/bridge.py: you against five RandomBots, all through JSON.

The page only shows what HumanGame's views say and sends the human's moves
as JSON; the engine decides everything (ground rule 1). These tests cover
each phase's view and moves, illegal moves refused with a clear message and
nothing changed, a whole game played through the JSON interface by a
RandomBot in the human's seat, and replaying the game log.
"""

import json

import numpy as np
import pytest

from bots.greedy_bot import GreedyBot
from bots.heuristic_bot import DEFAULT, HeuristicBot
from bots.personalities import PERSONALITIES, load_personality
from bots.random_bot import RandomBot, random_bots
from engine import battle
from engine import map_classic as m
from engine.actions import Attack, fortify_moves, legal_actions, move_in_choices
from engine.cards import valid_sets
from engine.game import new_game, play_game, reinforcements, winner
from engine.rules import RuleSet
from scripts import replay_log as replay_script
from scripts.seed_result import seed_result
from web import bridge
from web.bridge import (
    BOT_KINDS,
    LOG_FORMAT,
    LOG_VERSION,
    OLD_LOG_VERSIONS,
    HumanGame,
    ReplayError,
    autoplay_game,
    check_log,
    log_digest,
    make_bots,
    personality_order,
    replay_log,
    seat_bots,
)

ALASKA = m.TERRITORY_INDEX["alaska"]
NORTHWEST = m.TERRITORY_INDEX["northwest_territory"]
ALBERTA = m.TERRITORY_INDEX["alberta"]
WESTERN_US = m.TERRITORY_INDEX["western_united_states"]
KAMCHATKA = m.TERRITORY_INDEX["kamchatka"]
BRAZIL = m.TERRITORY_INDEX["brazil"]
EVENT_KINDS = {"turn", "trade", "place", "attack", "capture", "knockout", "move_in", "fortify", "card", "game_over"}


def view(game):
    return json.loads(game.view())


def act(game, **action):
    return json.loads(game.act(json.dumps(action)))


def bot_step(game):
    reply = json.loads(game.bot_step())
    assert reply["ok"], reply
    return reply


def bots_until_my_turn(game):
    events = []
    while not game.your_turn() and not game.over():
        events += bot_step(game)["events"]
    return events


def scene(phase, seed=0, armies_to_place=0):
    """A HumanGame where it's the human's (seat 0's) turn, in ``phase``,
    with turn order 0, 1, 2, ... The board is game ``seed``'s opening deal."""
    game = HumanGame(seed)
    state = game.state.copy()
    state.turn_order = tuple(range(6))
    state.current_player = 0
    state.phase = phase
    state.armies_to_place = armies_to_place
    game.state = state
    return game


def own(game, territory, seat, armies):
    game.state.owners[territory] = seat
    game.state.armies[territory] = armies


def give_cards(game, hands):
    """hands: {seat: cards}. The cards come out of the draw pile."""
    state = game.state
    held = list(state.hands)
    for seat, cards in hands.items():
        held[seat] = tuple(cards)
    state.hands = tuple(held)
    taken = {c for cards in hands.values() for c in cards}
    state.draw_pile = tuple(c for c in state.draw_pile if c not in taken)


def assert_refused(game, action_text, message):
    """The move is refused with ``message`` and nothing changes."""
    before_state, before_log = game.state.to_json(), json.dumps(game.actions)
    reply = json.loads(game.act(action_text))
    assert reply["ok"] is False
    assert set(reply) == {"ok", "error"}
    assert message in reply["error"], reply["error"]
    assert game.state.to_json() == before_state
    assert json.dumps(game.actions) == before_log


# ---- Starting and the view ---------------------------------------------------------


def test_the_opening_view():
    game = HumanGame(5)
    opening = json.loads(game.start())
    state = new_game(RuleSet(), np.random.default_rng(5))
    first = state.turn_order[0]
    whose = "Your" if first == 0 else f"Bot {first}'s"
    assert opening["ok"] is True
    assert opening["events"] == [
        {
            "kind": "turn",
            "seat": first,
            "text": f"Round 1: {whose} turn, {state.armies_to_place} armies to place",
            "territories": [],
        }
    ]
    v = opening["view"]
    assert v["owners"] == state.owners.tolist() and v["armies"] == state.armies.tolist()
    assert v["turn_order"] == list(state.turn_order) and v["current_player"] == first
    assert v["round"] == 1 and v["turn"] == 1 and v["max_rounds"] == 200 and v["moves"] == 0
    assert v["over"] is False and v["result"] is None
    assert v["dice_mode"] == "balanced"
    assert v["hand"] == []
    assert len(v["continents"]) == 6 and sum(c["bonus"] for c in v["continents"]) == 24


def test_every_bot_is_labelled_ai_and_only_the_human_is_not():
    for seat in (0, 4):
        players = view(HumanGame(1, human_seat=seat))["players"]
        assert [p["seat"] for p in players] == list(range(6))
        for p in players:
            assert p["ai"] is (p["seat"] != seat)
            assert p["name"] == ("You" if p["seat"] == seat else f"Bot {p['seat']}")
            assert p["territories"] == 7 and p["armies"] == 20 and p["cards"] == 0 and p["out"] is False
            assert p["next_turn_armies"] == 3  # 7 territories // 3 is 2, so the minimum of 3


def test_the_view_hides_the_bots_cards_and_the_draw_pile():
    game = scene("reinforce", armies_to_place=3)
    give_cards(game, {0: (5, 9), 2: (0, 1, 2, 3), 4: (42,)})
    v = view(game)
    assert [c["id"] for c in v["hand"]] == [5, 9]
    assert [p["cards"] for p in v["players"]] == [2, 0, 4, 0, 1, 0]
    assert not {"hands", "draw_pile", "sets_traded"} & set(v)
    assert set(v) == {
        "seed", "human_seat", "bots", "players", "turn_order", "current_player", "your_turn", "bot_to_move", "phase",
        "round", "max_rounds", "turn", "armies_to_place", "owners", "armies", "continents", "hand", "hand_sets",
        "set_values", "card_bonus", "must_trade_at", "dice_mode", "legal", "moves", "over", "result",
    }  # fmt: skip


def test_cards_in_hand_say_their_symbol_and_whether_you_own_the_territory():
    game = scene("reinforce", armies_to_place=3)
    own(game, ALASKA, 0, 2)
    own(game, NORTHWEST, 3, 2)
    give_cards(game, {0: (ALASKA, NORTHWEST, 42)})
    assert view(game)["hand"] == [
        {"id": ALASKA, "symbol": "infantry", "territory": ALASKA, "name": "Alaska", "yours": True},
        {"id": NORTHWEST, "symbol": "cavalry", "territory": NORTHWEST, "name": "Northwest Territory", "yours": False},
        {"id": 42, "symbol": "wild", "territory": None, "name": "Wild", "yours": False},
    ]


def test_your_hand_always_lists_its_valid_sets_and_what_each_pays():
    # Alaska (0) and Alberta (3) are infantry, Northwest Territory (1) cavalry, 42 wild.
    game = scene("attack")
    own(game, ALBERTA, 0, 2)
    own(game, ALASKA, 3, 2)
    own(game, NORTHWEST, 2, 2)
    give_cards(game, {0: (ALASKA, ALBERTA, NORTHWEST, 42)})
    v = view(game)
    assert v["legal"] is not None and "sets" not in v["legal"]  # not the trade phase
    # Alaska + Alberta + Northwest Territory is infantry, infantry, cavalry: not a set.
    assert v["hand_sets"] == [
        {"cards": [ALASKA, ALBERTA, 42], "armies": 4, "bonus_territory": ALBERTA, "bonus_armies": 2},
        {"cards": [ALASKA, NORTHWEST, 42], "armies": 10, "bonus_territory": None, "bonus_armies": 0},
        {"cards": [ALBERTA, NORTHWEST, 42], "armies": 10, "bonus_territory": ALBERTA, "bonus_armies": 2},
    ]
    # On a bot's turn too.
    game.state.current_player = 3
    assert view(game)["hand_sets"] == v["hand_sets"]


def test_a_hand_with_no_set_lists_none():
    game = scene("reinforce", armies_to_place=3)
    give_cards(game, {0: (ALASKA, ALBERTA, NORTHWEST, NORTHWEST + 3)})  # I, I, C, C: no set
    assert view(game)["hand_sets"] == []
    give_cards(game, {0: ()})
    assert view(game)["hand_sets"] == []


def test_the_key_to_set_values_and_the_trade_limit():
    v = view(HumanGame(0))
    assert v["set_values"] == [
        {"name": "3 infantry", "armies": 4},
        {"name": "3 cavalry", "armies": 6},
        {"name": "3 artillery", "armies": 8},
        {"name": "one of each", "armies": 10},
    ]
    assert v["must_trade_at"] == 5 and v["card_bonus"] == 2
    game = HumanGame(0)
    game.rules = RuleSet(card_mode="progressive", territory_card_bonus=False)
    v = view(game)
    assert v["set_values"] == [] and v["card_bonus"] == 0  # progressive values change as sets are traded


def test_in_the_trade_phase_the_hand_sets_are_the_sets_you_can_trade():
    game = trade_scene((0, 1, 2, 3, 4), owned=(2,))
    v = view(game)
    assert v["hand_sets"] == v["legal"]["sets"]
    assert [s["cards"] for s in v["hand_sets"]] == [list(s) for s in valid_sets((0, 1, 2, 3, 4))]
    assert len(v["hand_sets"]) == 4  # the one artillery (2) with each infantry and each cavalry
    assert all(s["armies"] == 10 and s["bonus_territory"] == 2 for s in v["hand_sets"])


def test_continent_owners():
    game = scene("reinforce", armies_to_place=3)
    australia = m.CONTINENT_TERRITORIES[m.CONTINENT_INDEX["australia"]]
    for t in australia:
        own(game, t, 2, 1)
    v = view(game)
    assert [c["id"] for c in v["continents"]] == list(m.CONTINENT_IDS)
    continents = {c["name"]: c for c in v["continents"]}
    assert continents["Australia"] == {
        "id": "australia", "name": "Australia", "bonus": 2, "owner": 2, "since": None, "territories": list(australia),
    }  # fmt: skip
    assert continents["Asia"]["owner"] is None and continents["Asia"]["since"] is None
    assert all(c["territories"] == list(m.CONTINENT_TERRITORIES[i]) for i, c in enumerate(v["continents"]))
    assert sum(c["bonus"] for c in v["continents"]) == 24


def test_continent_holders_follow_captures_and_say_since_when():
    # You hold all of South America but Venezuela, and take it from Central America.
    game = scene("attack")
    south = m.CONTINENT_TERRITORIES[m.CONTINENT_INDEX["south_america"]]
    for t in south:
        own(game, t, 1, 1)
    for t in south[1:]:
        own(game, t, 0, 2)
    own(game, m.TERRITORY_INDEX["central_america"], 0, 30)
    game.state.round = 7
    assert view(game)["continents"][1]["owner"] is None
    reply = act(game, type="attack", source=m.TERRITORY_INDEX["central_america"], target=south[0], blitz=True)
    assert reply["ok"] and reply["view"]["owners"][south[0]] == 0
    held = reply["view"]["continents"][1]
    assert (held["name"], held["owner"], held["since"], held["bonus"]) == ("South America", 0, 7, 2)
    # Every holder matches the board.
    for c in reply["view"]["continents"]:
        owners = {reply["view"]["owners"][t] for t in c["territories"]}
        assert c["owner"] == (owners.pop() if len(owners) == 1 else None)


def test_a_continent_dealt_whole_is_held_since_round_1(monkeypatch):
    real_new_game = bridge.new_game

    def deal_australia_to_seat_2(rules, rng):
        state = real_new_game(rules, rng)
        for t in m.CONTINENT_TERRITORIES[m.CONTINENT_INDEX["australia"]]:
            state.owners[t] = 2
        return state

    monkeypatch.setattr(bridge, "new_game", deal_australia_to_seat_2)
    continents = view(HumanGame(0))["continents"]
    assert (continents[5]["owner"], continents[5]["since"]) == (2, 1)
    assert all(c["since"] is None for c in continents if c["owner"] is None)


def test_bots_move_until_it_is_your_turn_then_wait():
    game = HumanGame(2)
    events = bots_until_my_turn(game)
    v = view(game)
    assert v["your_turn"] is True and v["bot_to_move"] is False and v["current_player"] == 0
    assert v["legal"] is not None
    assert events and events[-1] == {
        "kind": "turn", "seat": 0, "text": f"Round {v['round']}: Your turn, {v['armies_to_place']} armies to place",
        "territories": [],
    }  # fmt: skip
    reply = json.loads(game.bot_step())
    assert reply == {"ok": False, "error": "it's your turn: the bots are waiting for you"}


def test_a_bots_view_offers_the_human_nothing():
    game = HumanGame(2)
    if game.your_turn():
        pytest.skip("seat 0 plays first in this game")
    v = view(game)
    assert v["your_turn"] is False and v["bot_to_move"] is True and v["legal"] is None


# ---- Trading -------------------------------------------------------------------------


def trade_scene(hand, owned=()):
    game = scene("trade", armies_to_place=3)
    for t in owned:
        own(game, t, 0, 1)
    give_cards(game, {0: hand})
    return game


def test_trade_view_lists_each_valid_set_with_its_value_and_bonus():
    # Alaska (0), Alberta (3) and Western US (6) are all infantry: worth 4.
    game = trade_scene((ALASKA, ALBERTA, WESTERN_US), owned=(ALBERTA,))
    for t in (ALASKA, WESTERN_US):
        own(game, t, 2, 1)
    legal = view(game)["legal"]
    assert legal == {
        "sets": [{"cards": [ALASKA, ALBERTA, WESTERN_US], "armies": 4, "bonus_territory": ALBERTA, "bonus_armies": 2}],
        "can_skip": True,
        "after_knockout": False,
    }


def test_trading_through_json():
    game = trade_scene((ALASKA, ALBERTA, WESTERN_US), owned=(ALASKA,))
    before = int(game.state.armies[ALASKA])
    reply = act(game, type="trade", cards=[ALASKA, ALBERTA, WESTERN_US])
    assert reply["ok"]
    assert reply["events"] == [
        {
            "kind": "trade",
            "seat": 0,
            "text": "You trade Alaska (infantry), Alberta (infantry), Western United States (infantry) "
            "for 4 armies, +2 on Alaska",
            "territories": [ALASKA],
        }
    ]
    v = reply["view"]
    assert v["phase"] == "reinforce" and v["armies_to_place"] == 7 and v["hand"] == []
    assert v["armies"][ALASKA] == before + 2
    assert game.actions == [{"seat": 0, "action": {"type": "trade", "cards": [ALASKA, ALBERTA, WESTERN_US]}}]


def test_move_at_reads_the_log():
    game = trade_scene((ALASKA, ALBERTA, WESTERN_US))
    assert json.loads(game.move_at(0)) is None
    act(game, type="skip_trade")
    assert json.loads(game.move_at(0)) == {"seat": 0, "action": {"type": "skip_trade"}} == game.actions[0]
    assert json.loads(game.move_at(1)) is None and json.loads(game.move_at(-1)) is None


def test_skipping_an_optional_trade():
    game = trade_scene((ALASKA, ALBERTA, WESTERN_US))
    reply = act(game, type="skip_trade")
    assert reply["ok"] and reply["events"] == []
    assert reply["view"]["phase"] == "reinforce" and len(reply["view"]["hand"]) == 3


def test_a_forced_trade_cant_be_skipped():
    game = trade_scene((0, 1, 2, 3, 4))
    legal = view(game)["legal"]
    assert legal["can_skip"] is False
    assert [s["cards"] for s in legal["sets"]] == [list(s) for s in valid_sets((0, 1, 2, 3, 4))]
    assert_refused(game, '{"type": "skip_trade"}', "holds 5 cards, so must trade")
    assert_refused(game, '{"type": "trade", "cards": [0, 1, 3]}', "isn't a valid set")
    assert_refused(game, '{"type": "trade", "cards": [0, 1, 7]}', "doesn't hold card 7")


def test_previewing_trades_draws_no_random_numbers():
    game = trade_scene((0, 1, 2, 3, 4))
    rng_state = game.rng.bit_generator.state
    view(game)
    assert game.rng.bit_generator.state == rng_state


# ---- Placing -------------------------------------------------------------------------


def test_reinforce_view_and_placing():
    game = scene("reinforce", armies_to_place=5)
    mine = np.flatnonzero(game.state.owners == 0).tolist()
    assert view(game)["legal"] == {"territories": mine, "armies_to_place": 5}
    t = mine[0]
    before = int(game.state.armies[t])
    reply = act(game, type="place", territory=t, armies=2)
    assert reply["ok"]
    assert reply["events"] == [
        {"kind": "place", "seat": 0, "text": f"You place 2 on {m.TERRITORY_NAMES[t]}", "territories": [t]}
    ]
    assert reply["view"]["armies"][t] == before + 2 and reply["view"]["armies_to_place"] == 3

    enemy = int(np.flatnonzero(game.state.owners != 0)[0])
    assert_refused(game, json.dumps({"type": "place", "territory": enemy, "armies": 1}), "can't place armies on")
    assert_refused(game, json.dumps({"type": "place", "territory": t, "armies": 4}), "can place 1 to 3 armies, not 4")
    assert_refused(game, json.dumps({"type": "place", "territory": t, "armies": 0}), "can place 1 to 3 armies, not 0")
    assert act(game, type="place", territory=t, armies=3)["view"]["phase"] == "attack"


# ---- Attacking -----------------------------------------------------------------------


def attack_scene(attackers, defenders, seed=0):
    """Seat 0 holds Alaska with ``attackers`` armies, Bot 1 Kamchatka with ``defenders``."""
    game = scene("attack", seed)
    own(game, ALASKA, 0, attackers)
    own(game, KAMCHATKA, 1, defenders)
    return game


def test_attack_view_lists_every_attack_with_limits_and_balanced_blitz_chance():
    game = attack_scene(10, 3)
    legal = view(game)["legal"]
    pairs = {(a.source, a.target) for a in legal_actions(game.state) if isinstance(a, Attack)}
    assert {(o["source"], o["target"]) for o in legal["attacks"]} == pairs
    option = next(o for o in legal["attacks"] if (o["source"], o["target"]) == (ALASKA, KAMCHATKA))
    assert option == {
        "source": ALASKA,
        "target": KAMCHATKA,
        "defender": 1,
        "defenders": 3,
        "max_commit": 9,
        "max_dice": 3,
        "win_chance": battle.attacker_win_chance(9, 3, "balanced"),
    }
    for o in legal["attacks"]:
        spare = int(game.state.armies[o["source"]]) - 1
        assert o["max_commit"] == spare and o["max_dice"] == min(3, spare)
        assert o["defender"] == int(game.state.owners[o["target"]]) != 0


def test_win_chance_for_any_commit():
    game = attack_scene(10, 3)
    for commit in (1, 4, 9):
        reply = json.loads(game.win_chance(ALASKA, KAMCHATKA, commit))
        assert reply == {"ok": True, "commit": commit, "win_chance": battle.attacker_win_chance(commit, 3, "balanced")}
    assert json.loads(game.win_chance(ALASKA, KAMCHATKA, 10))["error"] == "you can commit 1 to 9 troops, not 10"
    assert json.loads(game.win_chance(ALASKA, KAMCHATKA, 0))["ok"] is False
    assert json.loads(game.win_chance(ALASKA, KAMCHATKA, True))["ok"] is False
    assert json.loads(game.win_chance(ALASKA, BRAZIL, 3))["error"] == "that isn't an attack you can make now"
    rng_state = game.rng.bit_generator.state
    game.win_chance(ALASKA, KAMCHATKA, 5)
    assert game.rng.bit_generator.state == rng_state


def test_win_chance_only_in_your_attack_phase():
    game = scene("reinforce", armies_to_place=3)
    own(game, ALASKA, 0, 10)
    own(game, KAMCHATKA, 1, 3)
    assert json.loads(game.win_chance(ALASKA, KAMCHATKA, 3))["ok"] is False


def expected_losses(attacker_dice, defender_dice):
    attacker = defender = 0
    for a, d in zip(attacker_dice, defender_dice):
        if a > d:
            defender += 1
        else:
            attacker += 1
    return attacker, defender


@pytest.mark.parametrize("dice", [1, 2, 3])
def test_a_single_roll_shows_the_dice(dice):
    for seed in range(15):
        game = attack_scene(10, 5, seed)
        reply = act(game, type="attack", source=ALASKA, target=KAMCHATKA, blitz=False, dice=dice)
        assert reply["ok"]
        event = reply["events"][0]
        assert event["kind"] == "attack" and event["blitz"] is False
        a, d = event["attacker_dice"], event["defender_dice"]
        assert len(a) == dice and len(d) == 2
        assert a == sorted(a, reverse=True) and d == sorted(d, reverse=True)
        assert all(1 <= x <= 6 for x in a + d)
        assert (event["attacker_losses"], event["defender_losses"]) == expected_losses(a, d)
        assert reply["view"]["armies"][ALASKA] == 10 - event["attacker_losses"]
        assert reply["view"]["armies"][KAMCHATKA] == 5 - event["defender_losses"]
        rolled = f"{'-'.join(map(str, a))} v {'-'.join(map(str, d))}"
        assert event["text"] == (
            f"You attack Kamchatka from Alaska, rolling {rolled}: "
            f"you lose {event['attacker_losses']}, Bot 1 loses {event['defender_losses']}"
        )
        assert game.actions[-1]["action"] == {
            "type": "attack", "source": ALASKA, "target": KAMCHATKA, "blitz": False, "commit": None, "dice": dice,
        }  # fmt: skip


def test_a_blitz_that_captures_then_the_move_in():
    game = attack_scene(30, 1)  # Balanced Blitz: 29 against 1 always wins
    reply = act(game, type="attack", source=ALASKA, target=KAMCHATKA, blitz=True, commit=6)
    assert reply["ok"]
    attack, capture = reply["events"]
    assert attack["kind"] == "attack" and attack["blitz"] is True and attack["captured"] is True
    assert attack["attacker_dice"] == [] and attack["defender_dice"] == []
    assert attack["defender_losses"] == 1
    assert capture == {
        "kind": "capture", "seat": 0, "text": "You take Kamchatka from Bot 1", "territories": [KAMCHATKA], "defender": 1,
    }  # fmt: skip
    v = reply["view"]
    assert v["phase"] == "move_in" and v["owners"][KAMCHATKA] == 0
    choices = move_in_choices(game.state)
    assert v["legal"] == {"source": ALASKA, "target": KAMCHATKA, "min": choices[0], "max": choices[-1]}
    assert v["legal"]["max"] == int(game.state.armies[ALASKA]) - 1

    most = v["legal"]["max"]
    assert_refused(game, json.dumps({"type": "move_in", "armies": most + 1}), "must move")
    assert_refused(game, json.dumps({"type": "move_in", "armies": v["legal"]["min"] - 1}), "must move")
    reply = act(game, type="move_in", armies=most)
    assert reply["events"][0]["text"] == f"You move {most} into Kamchatka"
    assert reply["view"]["phase"] == "attack"
    assert reply["view"]["armies"][ALASKA] == 1 and reply["view"]["armies"][KAMCHATKA] == most


def test_a_blitz_that_fails():
    game = attack_scene(2, 30)  # Balanced Blitz: 1 against 30 never wins
    reply = act(game, type="attack", source=ALASKA, target=KAMCHATKA)
    attack = reply["events"][0]
    assert len(reply["events"]) == 1 and attack["captured"] is False
    assert attack["attacker_losses"] == 1
    assert attack["text"] == f"You blitz Kamchatka from Alaska: you lose 1, Bot 1 loses {attack['defender_losses']}"
    assert reply["view"]["phase"] == "attack" and reply["view"]["owners"][KAMCHATKA] == 1


def test_illegal_attacks_are_refused():
    game = attack_scene(10, 3)
    assert_refused(game, json.dumps({"type": "attack", "source": ALASKA, "target": BRAZIL}), "don't share a border")
    assert_refused(game, json.dumps({"type": "attack", "source": ALASKA, "target": KAMCHATKA, "commit": 10}), "can commit 1 to 9")
    assert_refused(
        game, json.dumps({"type": "attack", "source": ALASKA, "target": KAMCHATKA, "blitz": False, "dice": 4}), "can roll 1 to 3 dice"
    )
    assert_refused(game, json.dumps({"type": "attack", "source": ALASKA, "target": KAMCHATKA, "blitz": "yes"}), "blitz must be True or False")
    assert_refused(game, json.dumps({"type": "move_in", "armies": 3}), "MoveIn isn't allowed in the attack phase")


def test_knocking_a_bot_out():
    game = attack_scene(30, 1)
    others = (game.state.owners == 1) & (np.arange(42) != KAMCHATKA)
    game.state.owners[others] = 2
    give_cards(game, {1: (4, 8)})
    events = act(game, type="attack", source=ALASKA, target=KAMCHATKA)["events"]
    assert [e["kind"] for e in events] == ["attack", "capture", "knockout"]
    assert events[2]["text"] == "You knock Bot 1 out and take their 2 cards"
    assert events[2]["defender"] == 1 and events[2]["cards"] == 2
    v = view(game)
    assert v["players"][1]["out"] is True and [c["id"] for c in v["hand"]] == [4, 8]


def test_a_bot_taking_your_territory_and_knocking_you_out():
    """What the log says when you're the one attacked. The bot's move goes in
    through the same path bot_step uses."""
    game = HumanGame(0)
    state = game.state.copy()
    state.turn_order, state.current_player, state.phase, state.armies_to_place = tuple(range(6)), 3, "attack", 0
    state.owners[state.owners == 0] = 2
    state.owners[ALASKA], state.armies[ALASKA] = 0, 1
    state.owners[KAMCHATKA], state.armies[KAMCHATKA] = 3, 30
    game.state = state
    give_cards(game, {0: (5,)})
    events = game._apply(Attack(KAMCHATKA, ALASKA))
    texts = [e["text"] for e in events]
    assert texts[0].startswith("Bot 3 blitzes Alaska from Kamchatka: Bot 3 loses ")
    assert texts[0].endswith(", you lose 1")
    assert texts[1:] == ["Bot 3 takes Alaska from you", "Bot 3 knocks you out and takes your 1 card"]
    v = view(game)
    assert v["players"][0]["out"] is True and v["hand"] == [] and v["your_turn"] is False


def test_knocking_a_bot_out_with_5_cards_means_trading_straight_away():
    game = attack_scene(30, 1)
    others = (game.state.owners == 1) & (np.arange(42) != KAMCHATKA)
    game.state.owners[others] = 2
    give_cards(game, {0: (0, 1), 1: (2, 3, 5)})  # 5 cards in all
    act(game, type="attack", source=ALASKA, target=KAMCHATKA)
    v = act(game, type="move_in", armies=3)["view"]
    assert v["phase"] == "trade" and len(v["hand"]) == 5
    assert v["legal"]["after_knockout"] is True and v["legal"]["can_skip"] is False
    assert_refused(game, '{"type": "skip_trade"}', "must trade")
    v = act(game, type="trade", cards=v["legal"]["sets"][0]["cards"])["view"]
    assert v["phase"] == "reinforce" and len(v["hand"]) == 2 and v["armies_to_place"] > 0


def test_next_turn_armies_come_from_the_engine():
    game = scene("attack")
    for t in m.CONTINENT_TERRITORIES[m.CONTINENT_INDEX["australia"]]:
        own(game, t, 2, 1)
    others = (game.state.owners == 4) & (np.arange(42) != BRAZIL)
    game.state.owners[others] = 3
    own(game, BRAZIL, 3, 1)
    game.state.eliminated = (4,)
    players = view(game)["players"]
    for p in players:
        expected = 0 if p["seat"] == 4 else reinforcements(game.state, p["seat"])
        assert p["next_turn_armies"] == expected
    assert players[2]["next_turn_armies"] == max(3, players[2]["territories"] // 3) + 2  # Australia's bonus
    assert players[4]["out"] is True and players[4]["territories"] == 0


def test_end_attack_then_fortify_view():
    game = attack_scene(10, 3)
    own(game, NORTHWEST, 0, 1)  # so Alaska has somewhere to fortify to
    reply = act(game, type="end_attack")
    assert reply["ok"] and reply["events"] == []
    v = reply["view"]
    assert v["phase"] == "fortify"
    expected = {}
    for source, target, spare in fortify_moves(game.state):
        expected.setdefault(source, {"source": source, "max": spare, "targets": []})["targets"].append(target)
    assert v["legal"] == {"moves": list(expected.values())}
    assert v["legal"]["moves"], "seat 0 should have something to fortify"


# ---- Fortifying and ending the turn -------------------------------------------------


def fortify_scene():
    """Seat 0 owns Alaska (10), Northwest Territory (1) and Alberta (1) as one
    chain, plus Brazil (1) on its own."""
    game = scene("fortify")
    game.state.owners[:] = np.arange(42) % 5 + 1
    game.state.armies[:] = 3
    for t, armies in ((ALASKA, 10), (NORTHWEST, 1), (ALBERTA, 1), (BRAZIL, 1)):
        own(game, t, 0, armies)
    return game


def test_fortifying_ends_the_turn_and_the_next_player_starts():
    game = fortify_scene()
    assert view(game)["legal"] == {"moves": [{"source": ALASKA, "max": 9, "targets": [NORTHWEST, ALBERTA]}]}
    assert_refused(game, json.dumps({"type": "fortify", "source": ALASKA, "target": BRAZIL, "armies": 3}), "aren't joined by a chain")
    assert_refused(game, json.dumps({"type": "fortify", "source": ALASKA, "target": ALBERTA, "armies": 10}), "can move 1 to 9")
    reply = act(game, type="fortify", source=ALASKA, target=ALBERTA, armies=4)
    events = reply["events"]
    assert events[0] == {
        "kind": "fortify", "seat": 0, "text": "You move 4 from Alaska to Alberta", "territories": [ALASKA, ALBERTA],
    }  # fmt: skip
    assert events[-1]["kind"] == "turn" and events[-1]["seat"] == 1
    assert events[-1]["text"].startswith("Round 1: Bot 1's turn, ")
    v = reply["view"]
    assert v["armies"][ALASKA] == 6 and v["armies"][ALBERTA] == 5
    assert v["current_player"] == 1 and v["your_turn"] is False and v["bot_to_move"] is True and v["legal"] is None


def test_skipping_fortify_draws_your_card_after_a_capture():
    game = fortify_scene()
    game.state.captured_this_turn = True
    top = game.state.draw_pile[0]
    events = act(game, type="skip_fortify")["events"]
    name = "a wild card" if top >= 42 else f"{m.TERRITORY_NAMES[top]} ({('infantry', 'cavalry', 'artillery')[top % 3]})"
    assert events[0] == {"kind": "card", "seat": 0, "text": f"You draw a card: {name}", "territories": []}
    assert [c["id"] for c in view(game)["hand"]] == [top]


# ---- Bad JSON and moves at the wrong time --------------------------------------------


@pytest.mark.parametrize(
    "text, message",
    [
        ("not json", "that isn't valid JSON"),
        ("", "that isn't valid JSON"),
        ("[1, 2]", "an action must be a JSON object"),
        ('"place"', "an action must be a JSON object"),
        ("null", "an action must be a JSON object"),
        ("{}", "unknown action type None"),
        ('{"type": "nuke"}', "unknown action type 'nuke'"),
        ('{"type": "place", "territory": 1}', "place needs armies"),
        ('{"type": "place", "territory": 1, "armies": 1, "x": 2}', "place doesn't take 'x'"),
        ('{"type": "place", "territory": "brazil", "armies": 1}', "must be a whole number, not 'brazil'"),
        ('{"type": "place", "territory": 1.5, "armies": 1}', "must be a whole number, not 1.5"),
        ('{"type": "place", "territory": 1, "armies": true}', "must be a whole number, not True"),
        ('{"type": "place", "territory": 77, "armies": 1}', "there's no territory 77"),
        ('{"type": "place", "territory": NaN, "armies": 1}', "must be a whole number, not nan"),
        ('{"type": "trade", "cards": [1, 2]}', "isn't allowed in the reinforce phase"),
        ('{"type": "end_attack"}', "EndAttack isn't allowed in the reinforce phase (allowed: Place)"),
        ('{"type": "skip_fortify"}', "SkipFortify isn't allowed in the reinforce phase"),
    ],
)
def test_bad_json_is_refused_with_a_clear_message(text, message):
    assert_refused(scene("reinforce", armies_to_place=3), text, message)


def test_no_moves_on_a_bots_turn():
    game = HumanGame(2)
    assert not game.your_turn()
    bot = game.state.current_player
    assert_refused(game, '{"type": "end_attack"}', f"it's Bot {bot}'s turn, not yours")
    assert json.loads(game.autoplay_action()) == {"ok": False, "error": "autoplay only moves for you, on your turn"}


def test_nothing_after_the_game_is_over():
    game = autoplay_game(3)
    assert_refused(game, '{"type": "end_attack"}', "the game is over")
    assert json.loads(game.bot_step()) == {"ok": False, "error": "the game is over"}
    assert json.loads(game.autoplay_action())["ok"] is False


@pytest.mark.parametrize("seed, seat", [(-1, 0), (1.5, 0), ("3", 0), (0, 6), (0, -1), (0, True)])
def test_bad_seed_or_seat(seed, seat):
    with pytest.raises(ValueError):
        HumanGame(seed, seat)


# ---- A whole game through the JSON interface ------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_a_randombot_in_your_seat_plays_exactly_game_seed(seed):
    """The page's way of playing: ask for the view, send JSON moves, step the bots."""
    game = HumanGame(seed)
    events = json.loads(game.start())["events"]
    my_moves = 0
    while True:
        v = view(game)
        if v["over"]:
            break
        if v["your_turn"]:
            move = json.loads(game.autoplay_action())["action"]
            reply = json.loads(game.act(json.dumps(move)))
            my_moves += 1
        else:
            reply = bot_step(game)
        assert reply["ok"], reply
        events += reply["events"]

    rules = RuleSet()
    state, moves = play_game(rules, random_bots(seed, rules.num_players), np.random.default_rng(seed))
    assert game.state == state
    assert v["result"] == seed_result(seed)
    assert v["moves"] == moves == len(game.actions)
    assert my_moves == game.autoplay_moves == sum(a["seat"] == 0 for a in game.actions)

    assert {e["kind"] for e in events} <= EVENT_KINDS
    assert {"turn", "place", "attack", "capture", "move_in", "card", "knockout"} <= {e["kind"] for e in events}
    assert events[-1]["kind"] == "game_over"
    for e in events:
        assert e["text"] and 0 <= e["seat"] < 6
        if e["kind"] == "card" and e["seat"] != 0:
            assert e["text"] == f"Bot {e['seat']} draws a card"  # a bot's card stays hidden


def test_autoplay_game_matches_from_another_seat():
    game = autoplay_game(1, human_seat=3)
    assert game.state.phase == "game_over"
    assert view(game)["result"] == seed_result(1)


# ---- Choosing the bots --------------------------------------------------------------


def test_the_bots_are_randombots_unless_you_choose():
    game = HumanGame(4)
    assert all(isinstance(b, RandomBot) for b in game.bots)
    assert view(game)["bots"] == {
        "kind": "random",
        "name": "RandomBot",
        "plural": "RandomBots",
        "about": BOT_KINDS["random"][1],
        "autoplay": "RandomBot",
    }
    # make_bots seeds RandomBots exactly as random_bots does.
    states = [b.rng.bit_generator.state for b in game.bots]
    assert states == [b.rng.bit_generator.state for b in random_bots(4, 6)]


def test_greedybots_are_seeded_the_same_way():
    game = HumanGame(4, bots="greedy")
    assert all(isinstance(b, GreedyBot) for b in game.bots)
    assert view(game)["bots"] == {
        "kind": "greedy",
        "name": "GreedyBot",
        "plural": "GreedyBots",
        "about": BOT_KINDS["greedy"][1],
        "autoplay": "GreedyBot",
    }
    assert [b.rng.bit_generator.state for b in game.bots] == [b.rng.bit_generator.state for b in random_bots(4, 6)]


@pytest.mark.parametrize("seed, seat", [(0, 0), (3, 2)])
def test_a_whole_game_against_greedybots_through_json_and_its_log_replays(seed, seat):
    game = autoplay_game(seed, human_seat=seat, bots="greedy")
    v = view(game)
    assert v["over"] is True and v["bots"]["name"] == "GreedyBot"
    log = json.loads(game.log())
    assert log["players"] == ["human" if p == seat else "GreedyBot" for p in range(6)]
    check = check_log(log)
    assert check["same_state"] and check["same_result"]
    # GreedyBot in every seat, through the page's interface, plays the same
    # game as six GreedyBots playing directly.
    state, moves = play_game(RuleSet(), make_bots(seed, 6, "greedy"), np.random.default_rng(seed))
    assert v["result"]["winner"] == winner(state) and v["result"]["moves"] == moves


def test_seat_bots_seeds_every_seat_as_make_bots_does_whatever_its_kind():
    mixed = seat_bots(4, ["random", "greedy", "greedy", "random", "greedy", "greedy"])
    assert [type(b) for b in mixed] == [RandomBot, GreedyBot, GreedyBot, RandomBot, GreedyBot, GreedyBot]
    assert [b.rng.bit_generator.state for b in mixed] == [b.rng.bit_generator.state for b in random_bots(4, 6)]
    with pytest.raises(ValueError, match="unknown bots 'clever'"):
        seat_bots(0, ["random", "clever"])


def test_a_randombot_can_play_your_seat_against_other_bots():
    # As in the page's check mode, so every move it makes can be clicked.
    game = HumanGame(3, human_seat=2, bots="greedy", autoplay="random")
    assert isinstance(game.bots[2], RandomBot)
    assert all(isinstance(b, GreedyBot) for p, b in enumerate(game.bots) if p != 2)
    assert view(game)["bots"]["name"] == "GreedyBot"
    assert HumanGame(3, human_seat=2, bots="greedy").bots[2].__class__ is GreedyBot  # the same kind by default
    with pytest.raises(ValueError, match="unknown bots 'clever'"):
        HumanGame(0, bots="greedy", autoplay="clever")


def test_javascripts_null_means_a_bot_of_the_same_kind(monkeypatch):
    # In the browser Pyodide passes JavaScript's null in as jsnull, not None
    # (pyodide.ffi.jsnull, which plain Python can't import): a stand-in here.
    jsnull = object()
    monkeypatch.setattr(bridge, "_JSNULL", jsnull)
    game = HumanGame(3, human_seat=2, bots="greedy", autoplay=jsnull)
    assert isinstance(game.bots[2], GreedyBot)
    assert game.autoplay_kind == "greedy"


@pytest.mark.parametrize("bots", ["random", "greedy", "heuristic", "mixed"])
def test_check_mode_game_matches_seed_result(bots):
    """The game scripts/check_browser.py compares: a RandomBot in seat 0
    against five bots, through the page's JSON interface, is the game
    seed_result plays directly, and its log replays."""
    game = autoplay_game(1, bots=bots, autoplay="random")
    assert view(game)["result"] == seed_result(1, bots)
    log = json.loads(game.log())
    check = check_log(log)
    assert check["same_state"] and check["same_result"]


def test_unknown_bots_are_refused():
    with pytest.raises(ValueError, match="unknown bots 'clever'"):
        HumanGame(0, bots="clever")


# ---- Mixed personalities ------------------------------------------------------------


def label(kind):
    return PERSONALITIES[kind.removeprefix("heuristic_")].label


@pytest.mark.parametrize("seed, seat", [(0, 0), (5, 3)])
def test_mixed_personalities_sit_one_in_each_bot_seat_in_an_order_set_by_the_deal(seed, seat):
    game = HumanGame(seed, human_seat=seat, bots="mixed")
    order = personality_order(seed)
    assert sorted(order) == sorted(f"heuristic_{name}" for name in PERSONALITIES)
    others = [b for p, b in enumerate(game.bots) if p != seat]
    assert all(isinstance(b, HeuristicBot) for b in game.bots)
    assert [b.name for b in others] == [label(kind) for kind in order]
    assert [b.weights for b in others] == [load_personality(kind.removeprefix("heuristic_")) for kind in order]
    # The bot that plays your seat when you ask is a HeuristicBot with DEFAULT weights.
    assert game.bots[seat].name is None and game.bots[seat].weights == DEFAULT
    assert game.autoplay_kind == "heuristic"
    # Every seat is seeded as at any other table.
    assert [b.rng.bit_generator.state for b in game.bots] == [b.rng.bit_generator.state for b in random_bots(seed, 6)]


def test_the_seat_order_comes_from_the_deal_and_takes_no_random_numbers_from_the_game():
    assert personality_order(3) == personality_order(3)
    assert len({tuple(personality_order(s)) for s in range(30)}) >= 20  # it really does change with the deal
    mixed, heuristic = HumanGame(7, bots="mixed"), HumanGame(7, bots="heuristic")
    assert mixed.state.to_json() == heuristic.state.to_json()
    assert mixed.rng.bit_generator.state == heuristic.rng.bit_generator.state


def test_mixed_personalities_are_labelled_and_the_log_names_each_bot():
    game = HumanGame(0, bots="mixed")
    order = personality_order(0)
    v = view(game)
    you = v["players"][0]
    assert (you["name"], you["short"], you["bot"], you["style"], you["ai"]) == ("You", "You", None, None, False)
    for p, kind in zip(range(1, 6), order):
        player = v["players"][p]
        assert player["name"] == f"Bot {p} ({label(kind)})" and player["short"] == f"Bot {p}"
        assert player["style"] == label(kind) and player["bot"] == f"HeuristicBot ({label(kind)})" and player["ai"]
    assert v["bots"] == {
        "kind": "mixed",
        "name": "HeuristicBot",
        "plural": "mixed personalities",
        "about": bridge.MIXED_ABOUT,
        "autoplay": "HeuristicBot",
    }
    assert all(p.label in bridge.MIXED_ABOUT for p in PERSONALITIES.values())
    opening = json.loads(game.start())
    first = opening["view"]["current_player"]
    if first != 0:
        assert opening["events"][0]["text"].startswith(f"Round 1: Bot {first} ({v['players'][first]['style']})'s turn")
    log = json.loads(game.log())
    assert log["players"] == ["human"] + [f"HeuristicBot ({label(kind)})" for kind in order]


def test_a_whole_game_against_mixed_personalities_and_its_log_replays():
    game = autoplay_game(1, bots="mixed")  # HeuristicBot (DEFAULT) plays your seat
    v = view(game)
    assert v["over"] is True and game.autoplay_moves > 0
    check = check_log(json.loads(game.log()))
    assert check["same_state"] and check["same_result"]


# ---- The game log -----------------------------------------------------------------


def hand_played_game(seed=2):
    """A game where the human's moves are chosen by hand, not by a bot:
    blitzes with part of the army, single rolls with fewer dice, odd
    move-ins, then autoplay to the end."""
    game = HumanGame(seed)
    turns = 0
    while not game.over() and turns < 4:
        bots_until_my_turn(game)
        if game.over():
            break
        turns += 1
        v = view(game)
        while v["your_turn"] and not v["over"]:
            legal = v["legal"]
            if v["phase"] == "trade":
                move = {"type": "trade", "cards": legal["sets"][0]["cards"]}
            elif v["phase"] == "reinforce":
                move = {"type": "place", "territory": legal["territories"][-1], "armies": 1}
            elif v["phase"] == "attack":
                options = [o for o in legal["attacks"] if o["max_commit"] >= 2]
                if not options or v["moves"] % 5 == 0:
                    move = {"type": "end_attack"}
                elif v["moves"] % 2:
                    o = options[0]
                    move = {"type": "attack", "source": o["source"], "target": o["target"], "commit": o["max_commit"] // 2 + 1}
                else:
                    o = options[-1]
                    move = {"type": "attack", "source": o["source"], "target": o["target"], "blitz": False, "dice": 1}
            elif v["phase"] == "move_in":
                move = {"type": "move_in", "armies": (legal["min"] + legal["max"]) // 2}
            else:
                move = {"type": "skip_fortify"} if not legal["moves"] else {
                    "type": "fortify", "source": legal["moves"][0]["source"],
                    "target": legal["moves"][0]["targets"][-1], "armies": 1,
                }  # fmt: skip
            reply = act(game, **move)
            assert reply["ok"], (move, reply)
            v = reply["view"]
    return game


def test_the_log_replays_to_the_same_state_mid_game():
    game = hand_played_game()
    assert not game.over()
    log = json.loads(game.log())
    assert log["format"] == LOG_FORMAT and log["version"] == LOG_VERSION == 2
    assert log["seed"] == 2 and log["human_seat"] == 0 and log["over"] is False and log["result"] is None
    assert log["players"] == ["human"] + ["RandomBot"] * 5
    assert log["autoplay_moves"] == 0
    assert log["rules"]["num_players"] == 6 and log["rules"]["dice_mode"] == "balanced"
    assert replay_log(log) == game.state
    assert check_log(log) == {
        "actions": len(game.actions), "over": False, "same_state": True, "same_result": True, "result": None, "note": None,
    }  # fmt: skip


def test_the_log_of_a_finished_game_replays_exactly():
    game = hand_played_game()
    while not game.over():  # let a bot finish the human's game
        if game.your_turn():
            game.act(json.dumps(json.loads(game.autoplay_action())["action"]))
        else:
            bot_step(game)
    log = json.loads(game.log())
    assert log["over"] is True and log["result"] == view(game)["result"]
    check = check_log(json.loads(json.dumps(log)))  # as if saved to a file and read back
    assert check["same_state"] and check["same_result"] and check["over"]
    assert check["result"] == log["result"]
    assert replay_log(log) == game.state


def test_the_log_fingerprint_is_the_same_for_the_same_game():
    a, b = autoplay_game(4), autoplay_game(4)
    assert a.log() == b.log()
    summary = json.loads(a.log_summary())
    assert summary == {"actions": len(a.actions), "sha256": log_digest(json.loads(a.log()))}
    assert len(summary["sha256"]) == 64
    assert summary["sha256"] != json.loads(autoplay_game(5).log_summary())["sha256"]
    own = json.loads(a.check_own_log())
    assert own["same_state"] and own["same_result"]


def test_a_tampered_log_is_caught():
    game = hand_played_game()
    log = json.loads(game.log())

    changed = json.loads(json.dumps(log))
    i = next(i for i, e in enumerate(changed["actions"]) if e["action"]["type"] == "place")
    changed["actions"][i]["action"]["territory"] = next(
        t for t in range(42) if replay_log({**log, "actions": log["actions"][:i]}).owners[t] != changed["actions"][i]["seat"]
    )
    with pytest.raises(ReplayError, match=f"move {i + 1} .* was refused: player .* can't place armies"):
        replay_log(changed)

    wrong_seat = json.loads(json.dumps(log))
    wrong_seat["actions"][0]["seat"] = (wrong_seat["actions"][0]["seat"] + 1) % 6
    with pytest.raises(ReplayError, match="move 1 is by seat .* but it was seat .*'s turn"):
        replay_log(wrong_seat)

    other_seed = {**log, "seed": 3}
    try:
        assert check_log(other_seed)["same_state"] is False
    except ReplayError:
        pass  # the other game's moves don't fit: caught either way

    one_less = {**log, "actions": log["actions"][:-1]}
    assert check_log(one_less)["same_state"] is False

    for broken, message in [
        ({**log, "format": "something else"}, "isn't a game log"),
        ({**log, "version": 99}, "version 99"),
        ({**log, "rules": {"num_players": 9}}, "rules or actions are missing or broken"),
        ({key: value for key, value in log.items() if key != "seed"}, "missing or broken"),
        ({**log, "actions": [["place", 1]]}, "isn't a"),
        ("not a log", "isn't a game log"),
    ]:
        with pytest.raises(ReplayError, match=message):
            replay_log(broken)


def old_rule_log():
    """A log as the engine wrote it before the knockout trading fix: in a
    GreedyBot game where a knockout left a player 5 or more cards, the log
    stops at that move-in and the player then ends their attacks, which the
    old rule allowed for 5 cards. Marked version 1, as such logs were."""
    for seed in range(20):
        log = json.loads(autoplay_game(seed, bots="greedy").log())
        moves = log["actions"]
        for i in range(len(moves) - 1):
            if moves[i]["action"]["type"] == "move_in" and moves[i + 1]["action"]["type"] == "trade":
                old = moves[: i + 1] + [{"seat": moves[i]["seat"], "action": {"type": "end_attack"}}]
                return {**log, "version": 1, "actions": old}, i + 2
    raise AssertionError("no GreedyBot game in seeds 0-19 had a knockout trade")


def test_an_old_log_that_no_longer_replays_says_why():
    log, bad_move = old_rule_log()
    with pytest.raises(ReplayError) as caught:
        replay_log(log)
    message = str(caught.value)
    assert message.startswith(f"move {bad_move} ") and "isn't allowed in the trade phase" in message
    assert message.endswith(OLD_LOG_VERSIONS[1]) and "version 1 log, saved before 2026-12-08" in message
    # The same moves in a current log are just refused, with no note.
    with pytest.raises(ReplayError) as caught:
        replay_log({**log, "version": LOG_VERSION})
    assert "version 1" not in str(caught.value)


def test_an_old_log_the_rule_change_doesnt_touch_still_replays():
    log = json.loads(autoplay_game(4).log())
    old = {**log, "version": 1}
    assert check_log(old) == check_log(log) and check_log(old)["note"] is None
    old["final_state"] = {**old["final_state"], "turn": 0}
    check = check_log(old)
    assert check["same_state"] is False and check["note"] == OLD_LOG_VERSIONS[1]


def test_replay_script_explains_an_old_log_instead_of_crashing(tmp_path, capsys):
    log, bad_move = old_rule_log()
    path = tmp_path / "old.json"
    path.write_text(json.dumps(log))
    assert replay_script.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert out.startswith(f"The replay failed: move {bad_move} ")
    assert "This is a version 1 log, saved before 2026-12-08" in out and "Traceback" not in out

    # A log broken in a way nobody foresaw is reported, not a crash.
    path.write_text(json.dumps({**log, "actions": [{"seat": log["actions"][0]["seat"], "action": {"type": "place", "territory": [], "armies": 1}}]}))
    assert replay_script.main([str(path)]) == 1
    assert capsys.readouterr().out.startswith("The replay failed")


def test_a_finished_log_has_no_moves_after_the_end():
    log = json.loads(autoplay_game(6).log())
    log["actions"].append({"seat": 0, "action": {"type": "end_attack"}})
    with pytest.raises(ReplayError, match="the game was already over"):
        replay_log(log)


# ---- scripts/replay_log.py ------------------------------------------------------------


def test_replay_script_says_a_good_log_matches(tmp_path, capsys):
    path = tmp_path / "game-7.json"
    log = json.loads(autoplay_game(7).log())
    log["made_with"] = {"commit": "abc1234", "pyodide": "314.0.8"}  # the page adds this when saving
    path.write_text(json.dumps(log))
    assert replay_script.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "seed 7" in out and "Made with commit abc1234" in out
    assert "Same final state as the log: yes" in out and "The replay matches the log." in out


def test_replay_script_says_a_bad_log_doesnt_match(tmp_path, capsys):
    log = json.loads(autoplay_game(7).log())
    log["final_state"]["armies"][0] += 1
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(log))
    assert replay_script.main([str(path), "--quiet"]) == 1
    assert capsys.readouterr().out.strip() == "The replay does NOT match the log."

    path.write_text("{not json")
    assert replay_script.main([str(path)]) == 1
    assert "Couldn't read" in capsys.readouterr().out

    path.write_text(json.dumps({"format": "x"}))
    assert replay_script.main([str(path)]) == 1
    assert "The replay failed: this isn't a game log" in capsys.readouterr().out
