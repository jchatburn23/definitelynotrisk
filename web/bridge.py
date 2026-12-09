"""The Python side of the web page: the only Python the page runs besides
engine/ and bots/.

app.js loads this file into Pyodide after the files in web/py/. It holds the
game, asks the bots for their moves, and hands JavaScript plain JSON to show.
It never decides a rule: every move goes through ``engine.game.step``
(CLAUDE.md ground rule 1), and everything the page may offer comes from
``legal_actions`` and the other engine functions.

- ``HumanGame(seed, human_seat=0, bots="random")``: you against five
  bots: RandomBots, GreedyBots or HeuristicBots (``BOT_KINDS``), or the five
  personalities, one each (``"mixed"``, bots/personalities.py), in a seat
  order set by the deal (``personality_order``) and labelled like "Bot 2
  (Turtle)". ``TABLE_KINDS`` is what the page's Bots menu offers. Every
  method returns a JSON string. Every bot sees every move (``observe``),
  so HeuristicBots remember how each player has treated them.
- ``replay_log(log)`` and ``check_log(log)``: replay a downloaded game log
  (scripts/replay_log.py uses them).
- ``autoplay_game(seed)``: a whole HumanGame played through its JSON
  interface, with a bot in the human's seat. The page's check mode does the
  same in the browser (scripts/check_browser.py).
- ``speed_test(first_seed, games)``: times random games for the page.

Seeding is the same everywhere: the engine's rng is ``default_rng(seed)`` and
the bot in seat ``p`` gets child ``p`` of ``SeedSequence(seed).spawn(6)``, as
in ``random_bots(seed, 6)``. So a HumanGame of RandomBots whose human seat is
autoplayed by its RandomBot is exactly game ``seed`` of
scripts/random_games.py and scripts/seed_result.py. With mixed personalities,
which personality sits where comes from child 6 of ``SeedSequence(seed)``,
after the bots' children 0 to 5, so it takes no random numbers from the game
or the bots.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import platform
import time

import numpy as np

from bots.greedy_bot import GreedyBot
from bots.heuristic_bot import default_bot
from bots.personalities import PERSONALITIES, personality_bot
from bots.random_bot import RandomBot, random_bots
from engine import battle
from engine.actions import (
    Attack,
    Fortify,
    IllegalActionError,
    MoveIn,
    Place,
    SkipFortify,
    SkipTrade,
    TradeCards,
    action_from_dict,
    action_to_dict,
    legal_actions,
)
from engine.cards import (
    ARTILLERY,
    CAVALRY,
    FIXED_SET_VALUE,
    INFANTRY,
    MUST_TRADE_AT,
    ONE_OF_EACH_VALUE,
    SYMBOL_NAMES,
    TERRITORY_BONUS,
    card_symbol,
    is_wild,
    valid_sets,
)
from engine.game import (
    finishing_order,
    is_knockout_trade,
    is_terminal,
    new_game,
    observers,
    play_game,
    reinforcements,
    step,
    step_with_battle,
    trade_value,
    winner,
)
from engine.map_classic import (
    CONTINENT_BONUS,
    CONTINENT_IDS,
    CONTINENT_MASK,
    CONTINENT_NAMES,
    CONTINENT_TERRITORIES,
    NEIGHBOURS,
    NUM_CONTINENTS,
    NUM_TERRITORIES,
    TERRITORY_CONTINENT,
    TERRITORY_IDS,
    TERRITORY_NAMES,
)
from engine.rules import RuleSet
from engine.state import GameState

#: The bots a seat can hold: name -> (makes one from an rng, what the page
#: says about them). The personalities use eval/tournament.py's names.
BOT_KINDS = {
    "random": (RandomBot, "RandomBots, which pick random legal moves"),
    "greedy": (GreedyBot, "GreedyBots, which follow a few simple greedy rules"),
    "heuristic": (
        default_bot,
        "HeuristicBots with the champion's evolved weights, which weigh up each move and remember how every player has treated them",
    ),
    **{
        f"heuristic_{name}": (functools.partial(personality_bot, name), f"HeuristicBots with the {p.label} personality: {p.about}")
        for name, p in PERSONALITIES.items()
    },
}

#: Five personalities, one in each bot seat.
MIXED = "mixed"
_LABELS = [p.label for p in PERSONALITIES.values()]
MIXED_ABOUT = (
    "HeuristicBots with five personalities, one each: "
    + ", ".join(_LABELS[:-1])
    + f" and {_LABELS[-1]}; the deal sets who sits where"
)

#: What the page's Bots menu offers (and ?bots= accepts): every bot of one
#: kind, or the five personalities.
TABLE_KINDS = ("random", "greedy", "heuristic", MIXED)

#: The kind of bot that plays the human's seat when asked to, with mixed
#: personalities: HeuristicBot with DEFAULT weights (the evolved champion).
MIXED_AUTOPLAY = "heuristic"


try:  # In the browser, Pyodide turns a JavaScript null into jsnull, not None.
    from pyodide.ffi import jsnull as _JSNULL
except ImportError:  # plain Python, with no JavaScript around
    _JSNULL = None


def _missing(value) -> bool:
    """True for None, and for JavaScript's null as Pyodide passes it in."""
    return value is None or value is _JSNULL


def make_bots(seed: int, n: int, kind: str = "random") -> list:
    """``n`` bots of one kind for game ``seed``, seeded like ``random_bots``:
    seat ``p`` gets child ``p`` of ``SeedSequence(seed).spawn(n)``."""
    return seat_bots(seed, [kind] * n)


def personality_order(seed: int) -> list[str]:
    """The five personalities in the order deal ``seed`` seats them, as
    bot kinds: a permutation drawn from child 6 of ``SeedSequence(seed)``
    (children 0 to 5 seed the bots, and the engine has ``default_rng(seed)``)."""
    names = [f"heuristic_{name}" for name in PERSONALITIES]
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(7)[6])
    return [names[i] for i in rng.permutation(len(names))]


def seat_kinds(seed: int, human_seat: int, bots: str, autoplay: str | None = None, n: int = 6) -> list[str]:
    """The kind of bot in every seat of a game against ``bots`` (a
    ``TABLE_KINDS`` name or any ``BOT_KINDS`` name): ``autoplay`` in the
    human's seat (if None, the same kind as the others, or HeuristicBot with
    mixed personalities), and with mixed personalities the five in
    ``personality_order(seed)``, in seat order."""
    if bots != MIXED and bots not in BOT_KINDS:
        raise ValueError(f"unknown bots {bots!r} (known: {', '.join([*BOT_KINDS, MIXED])})")
    if autoplay is None:
        autoplay = MIXED_AUTOPLAY if bots == MIXED else bots
    if bots == MIXED:
        if n - 1 != len(PERSONALITIES):
            raise ValueError(f"mixed personalities need {len(PERSONALITIES) + 1} players, not {n}")
        others = iter(personality_order(seed))
        return [autoplay if p == human_seat else next(others) for p in range(n)]
    return [autoplay if p == human_seat else bots for p in range(n)]


def bot_label(bot) -> str:
    """What a bot is, for logs and labels: "GreedyBot", "HeuristicBot", or
    "HeuristicBot (Turtle)" for a personality."""
    name = getattr(bot, "name", None)
    return f"{type(bot).__name__} ({name})" if name else type(bot).__name__


def seat_bots(seed: int, kinds: list) -> list:
    """One bot per seat for game ``seed``, of the kind ``kinds[p]`` names in
    ``BOT_KINDS``, seeded like ``random_bots``: seat ``p`` gets child ``p``
    of ``SeedSequence(seed).spawn(len(kinds))``, whatever its kind."""
    for kind in kinds:
        if kind not in BOT_KINDS:
            raise ValueError(f"unknown bots {kind!r} (known: {', '.join(BOT_KINDS)})")
    children = np.random.SeedSequence(seed).spawn(len(kinds))
    return [BOT_KINDS[kind][0](np.random.default_rng(s)) for kind, s in zip(kinds, children)]


#: Identifies a game log file. Bump LOG_VERSION when its layout changes, or
#: when a rule changes so that old logs' moves may no longer be allowed.
LOG_FORMAT = "definitelynotrisk game log"
LOG_VERSION = 2

#: Older log versions that are still replayed, and why one of them may fail.
#: Version 2 has the same layout as version 1; only the rules changed.
OLD_LOG_VERSIONS = {
    1: (
        "This is a version 1 log, saved before 2026-12-08, when the rule for trading after a knockout "
        "was fixed (CLAUDE.md section 4.3). Now, after knocking a player out, you must trade if you hold "
        "5 or more cards, and stop as soon as you hold fewer; with fewer than 5 there is no trade until "
        "your next turn. So an old game in which a knockout left a player holding 5 or more cards went "
        "differently, and its log can't be replayed with today's engine."
    ),
}

# Verbs for the game log: "You place" but "Bot 3 places".
_THIRD_PERSON = {
    "attack": "attacks",
    "blitz": "blitzes",
    "draw": "draws",
    "fortify": "fortifies",
    "knock": "knocks",
    "lose": "loses",
    "move": "moves",
    "place": "places",
    "take": "takes",
    "trade": "trades",
    "win": "wins",
}


def versions() -> str:
    """Python and numpy versions, as JSON."""
    return json.dumps({"python": platform.python_version(), "numpy": np.__version__})


def territories() -> str:
    """The 42 territories in index order, as JSON: id, display name,
    continent and neighbours (indices). The pages take every name and border
    from here, so no map data is written into them (CLAUDE.md section 9)."""
    return json.dumps(
        [
            {
                "id": TERRITORY_IDS[i],
                "name": TERRITORY_NAMES[i],
                "continent": CONTINENT_NAMES[TERRITORY_CONTINENT[i]],
                "neighbours": list(NEIGHBOURS[i]),
            }
            for i in range(NUM_TERRITORIES)
        ]
    )


# ---- You against five bots ----------------------------------------------------


class HumanGame:
    """One human against five bots, for the game page.

    Seat ``human_seat`` is the human; every other seat is a bot of the kind
    ``bots`` names in ``BOT_KINDS`` (RandomBot by default), or with ``bots
    = "mixed"`` one of the five personalities each (``seat_kinds``), an AI,
    and the page says so (ground rule 7). The engine's rng is
    ``default_rng(seed)`` and the bots come from ``seat_bots``, seeded like
    ``make_bots(seed, 6, bots)``.

    The page asks for ``view()``, which holds everything it shows and every
    move it may offer, all worked out by the engine. It sends the human's
    moves to ``act()`` as JSON, such as ``{"type": "place", "territory": 11,
    "armies": 3}`` (``action_from_dict`` in engine/actions.py). The engine
    checks each one and applies it with ``step()``; a move it refuses changes
    nothing and comes back with the reason. ``bot_step()`` makes the next bot
    move. Every method returns a JSON string.

    ``autoplay_action()`` asks the bot for the human's seat what it would
    do. It's of the kind ``autoplay`` names, or the same kind as the others
    if that's None (or JavaScript's null; HeuristicBot with mixed
    personalities), seeded like the others (``seat_bots``). The page uses it
    for "let a bot play for me" (the same kind) and for its check mode (a
    RandomBot, whose moves can always be clicked). With RandomBots, if it
    makes every human move, the game is exactly game ``seed`` of
    scripts/random_games.py.
    """

    def __init__(self, seed: int, human_seat: int = 0, bots: str = "random", autoplay: str | None = None) -> None:
        self.rules = RuleSet()
        n = self.rules.num_players
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"the seed must be a whole number, 0 or more, not {seed!r}")
        if not isinstance(human_seat, int) or isinstance(human_seat, bool) or not 0 <= human_seat < n:
            raise ValueError(f"the human's seat must be 0 to {n - 1}, not {human_seat!r}")
        self.seed = seed
        self.human_seat = human_seat
        self.bot_kind = bots
        kinds = seat_kinds(seed, human_seat, bots, None if _missing(autoplay) else autoplay, n)
        self.autoplay_kind = kinds[human_seat]
        self.bots = seat_bots(seed, kinds)  # bots[human_seat] only plays when autoplay asks it to
        self.bot_name = type(self.bots[(human_seat + 1) % n]).__name__
        # Personalities show in the bots' names: "Bot 2 (Turtle)".
        self.styles = {p: bot.name for p, bot in enumerate(self.bots) if p != human_seat and getattr(bot, "name", None)}
        self._observers = observers(self.bots)  # every bot, the human seat's included, sees every move
        self.rng = np.random.default_rng(seed)
        self.state = new_game(self.rules, self.rng)
        self.actions: list[dict] = []  # {"seat", "action"} for every move, in order: the game log
        self.autoplay_moves = 0
        # (holder, round the hold began) for each continent, for the page.
        self._holds = [(owner, 1 if owner is not None else None) for owner in continent_holders(self.state)]

    # -- What the page calls --

    def start(self) -> str:
        """The opening view, plus a log line saying whose turn it is."""
        return json.dumps({"ok": True, "events": self._turn_start(self.state), "view": self._view()})

    def view(self) -> str:
        """Everything the page shows now (see ``_view``)."""
        return json.dumps(self._view())

    def act(self, text: str) -> str:
        """Apply the human's move, sent as action JSON.

        Returns ``{"ok": true, "events": [...], "view": {...}}``, or
        ``{"ok": false, "error": "why"}`` with nothing changed.
        """
        try:
            data = json.loads(text)
        except (TypeError, ValueError) as err:
            return _refuse(f"that isn't valid JSON: {err}")
        state = self.state
        if is_terminal(state):
            return _refuse("the game is over")
        if state.current_player != self.human_seat:
            return _refuse(f"it's {self.name(state.current_player)}'s turn, not yours")
        try:
            events = self._apply(action_from_dict(data))
        except IllegalActionError as err:
            return _refuse(str(err))
        return json.dumps({"ok": True, "events": events, "view": self._view()})

    def bot_step(self) -> str:
        """The bot whose turn it is makes one move. Same reply as ``act``."""
        state = self.state
        if is_terminal(state):
            return _refuse("the game is over")
        if state.current_player == self.human_seat:
            return _refuse("it's your turn: the bots are waiting for you")
        events = self._apply(self.bots[state.current_player].choose_action(state))
        return json.dumps({"ok": True, "events": events, "view": self._view()})

    def autoplay_action(self) -> str:
        """The move the human's seat's bot picks now, as
        ``{"ok": true, "action": {...}}``. Send it to ``act()`` to play it."""
        state = self.state
        if is_terminal(state) or state.current_player != self.human_seat:
            return _refuse("autoplay only moves for you, on your turn")
        self.autoplay_moves += 1
        return json.dumps({"ok": True, "action": action_to_dict(self.bots[self.human_seat].choose_action(state))})

    def win_chance(self, source: int, target: int, commit: int) -> str:
        """The chance that a blitz from ``source`` on ``target`` with
        ``commit`` troops takes it, from ``battle.attacker_win_chance`` with
        the game's dice mode (Balanced Blitz by default: SMG Studio's method,
        used with permission)."""
        state = self.state
        options = self._attack_options() if self._humans_phase("attack") else {}
        pair = options.get((source, target))
        if pair is None:
            return _refuse("that isn't an attack you can make now")
        if isinstance(commit, bool) or not isinstance(commit, int) or not 1 <= commit <= pair["max_commit"]:
            return _refuse(f"you can commit 1 to {pair['max_commit']} troops, not {commit!r}")
        chance = battle.attacker_win_chance(commit, pair["defenders"], state.rules.dice_mode)
        return json.dumps({"ok": True, "commit": commit, "win_chance": chance})

    def over(self) -> bool:
        return is_terminal(self.state)

    def your_turn(self) -> bool:
        return not self.over() and self.state.current_player == self.human_seat

    def log(self) -> str:
        """The game log as JSON (see ``_log``)."""
        return json.dumps(self._log())

    def move_at(self, i: int) -> str:
        """Move number ``i`` (0 is the first) as it went into the log,
        ``{"seat", "action"}``, or null if there's no such move yet. The
        page's check mode uses it to confirm each click made exactly the move
        it meant to."""
        return json.dumps(self.actions[i] if 0 <= i < len(self.actions) else None)

    def log_summary(self) -> str:
        """The number of moves and a fingerprint of the log, for comparing
        the browser's game with Python's without sending the whole log."""
        log = self._log()
        return json.dumps({"actions": len(log["actions"]), "sha256": log_digest(log)})

    def check_own_log(self) -> str:
        """Replay this game's own log and say whether it ends the same way."""
        return json.dumps(check_log(self._log()))

    # -- Names --

    def name(self, seat: int) -> str:
        """"You" for the human, "Bot 3" for the bot in seat 3, or "Bot 3
        (Turtle)" for a personality."""
        if seat == self.human_seat:
            return "You"
        style = self.styles.get(seat)
        return f"Bot {seat} ({style})" if style else f"Bot {seat}"

    def _obj(self, seat: int) -> str:
        """The name in the middle of a sentence: "you" or "Bot 3"."""
        return "you" if seat == self.human_seat else self.name(seat)

    def _does(self, seat: int, verb: str) -> str:
        """"You place" or "Bot 3 places"."""
        return f"{self.name(seat)} {verb if seat == self.human_seat else _THIRD_PERSON[verb]}"

    def _loses(self, seat: int, n: int) -> str:
        return f"{self._obj(seat)} {'lose' if seat == self.human_seat else 'loses'} {n}"

    # -- The view --

    def _humans_phase(self, phase: str) -> bool:
        state = self.state
        return state.phase == phase and state.current_player == self.human_seat

    def _view(self) -> dict:
        """Everything the page needs, decided by the engine. Bots' cards and
        the draw pile stay hidden: the page sees only what a player at the
        table could see (CLAUDE.md section 6)."""
        state = self.state
        over = is_terminal(state)
        yours = not over and state.current_player == self.human_seat
        land, troops = state.territory_counts(), state.army_counts()
        players = [
            {
                "seat": p,
                "name": self.name(p),
                "short": "You" if p == self.human_seat else f"Bot {p}",  # without the personality
                "ai": p != self.human_seat,
                # The bot ("HeuristicBot (Turtle)") and its personality, if any.
                "bot": None if p == self.human_seat else bot_label(self.bots[p]),
                "style": self.styles.get(p),
                "territories": int(land[p]),
                "armies": int(troops[p]),
                # Armies at the start of their next turn if the board stayed
                # as it is, before any card trade (engine: reinforcements).
                "next_turn_armies": 0 if p in state.eliminated else reinforcements(state, p),
                "cards": len(state.hands[p]),
                "out": p in state.eliminated,
            }
            for p in range(state.num_players)
        ]
        continents = []
        for c, owner in enumerate(continent_holders(state)):
            held, since = self._holds[c]
            continents.append(
                {
                    "id": CONTINENT_IDS[c],
                    "name": CONTINENT_NAMES[c],
                    "bonus": int(CONTINENT_BONUS[c]),
                    "owner": owner,
                    # The round the holder completed it (1 for a continent
                    # dealt whole), or None if not held or not known.
                    "since": since if owner is not None and held == owner else None,
                    "territories": list(CONTINENT_TERRITORIES[c]),
                }
            )
        return {
            "seed": self.seed,
            "human_seat": self.human_seat,
            "bots": {
                "kind": self.bot_kind,
                "name": self.bot_name,
                "plural": "mixed personalities" if self.bot_kind == MIXED else f"{self.bot_name}s",
                "about": MIXED_ABOUT if self.bot_kind == MIXED else BOT_KINDS[self.bot_kind][1],
                "autoplay": bot_label(self.bots[self.human_seat]),
            },
            "players": players,
            "turn_order": list(state.turn_order),
            "current_player": state.current_player,
            "your_turn": yours,
            "bot_to_move": not over and not yours,
            "phase": state.phase,
            "round": state.round,
            "max_rounds": state.rules.max_rounds,
            "turn": state.turn,
            "armies_to_place": state.armies_to_place,
            "owners": state.owners.tolist(),
            "armies": state.armies.tolist(),
            "continents": continents,
            "hand": [self._card(c) for c in state.hands[self.human_seat]],
            "hand_sets": [self._set(cards) for cards in valid_sets(state.hands[self.human_seat])],
            "set_values": self._set_values(),
            "card_bonus": TERRITORY_BONUS if self.rules.territory_card_bonus else 0,
            "must_trade_at": MUST_TRADE_AT,
            "dice_mode": state.rules.dice_mode,
            "legal": self._legal() if yours else None,
            "moves": len(self.actions),
            "over": over,
            "result": game_result(self.seed, state, len(self.actions)) if over else None,
        }

    def _card(self, card: int) -> dict:
        wild = is_wild(card)
        return {
            "id": card,
            "symbol": SYMBOL_NAMES[card_symbol(card)],
            "territory": None if wild else card,
            "name": "Wild" if wild else TERRITORY_NAMES[card],
            "yours": not wild and int(self.state.owners[card]) == self.human_seat,
        }

    def _set(self, cards) -> dict:
        """A valid set of the human's and what trading it now would give,
        from ``trade_value`` (the engine)."""
        gain = trade_value(self.state, self.human_seat, cards)
        return {
            "cards": [int(c) for c in cards],
            "armies": gain.armies,
            "bonus_territory": gain.bonus_territory,
            "bonus_armies": gain.bonus_armies,
        }

    def _set_values(self) -> list[dict]:
        """What each kind of set pays with fixed cards, for the page's key
        (from engine/cards.py). Empty for progressive cards, whose values
        depend on how many sets have been traded, and with no cards."""
        if self.rules.card_mode != "fixed":
            return []
        three = [(f"3 {SYMBOL_NAMES[s]}", FIXED_SET_VALUE[s]) for s in (INFANTRY, CAVALRY, ARTILLERY)]
        return [{"name": name, "armies": armies} for name, armies in three + [("one of each", ONE_OF_EACH_VALUE)]]

    def _legal(self) -> dict:
        """The moves the human may make now, in a form the page can use,
        all taken from ``legal_actions`` (the engine)."""
        state = self.state
        actions = legal_actions(state)
        phase = state.phase
        if phase == "trade":
            sets = [self._set(a.cards) for a in actions if isinstance(a, TradeCards)]
            return {
                "sets": sets,
                "can_skip": any(isinstance(a, SkipTrade) for a in actions),
                "after_knockout": is_knockout_trade(state),
            }
        if phase == "reinforce":
            return {
                "territories": sorted({a.territory for a in actions if isinstance(a, Place)}),
                "armies_to_place": state.armies_to_place,
            }
        if phase == "attack":
            options = list(self._attack_options(actions).values())
            for o in options:
                o["win_chance"] = battle.attacker_win_chance(o["max_commit"], o["defenders"], state.rules.dice_mode)
            return {"attacks": options}
        if phase == "move_in":
            source, target, _ = state.pending_move_in
            amounts = [a.armies for a in actions if isinstance(a, MoveIn)]
            return {"source": source, "target": target, "min": min(amounts), "max": max(amounts)}
        if phase == "fortify":
            moves: dict[int, dict] = {}
            for a in actions:
                if isinstance(a, Fortify):
                    moves.setdefault(a.source, {"source": a.source, "max": a.armies, "targets": []})["targets"].append(a.target)
            return {"moves": list(moves.values())}
        raise ValueError(f"unknown phase {phase!r}")

    def _attack_options(self, actions=None) -> dict:
        """Each attack the human can make, keyed by (source, target), with
        the most troops a blitz can commit and the most dice a single roll
        can use (from ``legal_actions``)."""
        state = self.state
        options: dict[tuple[int, int], dict] = {}
        for a in legal_actions(state) if actions is None else actions:
            if isinstance(a, Attack):
                o = options.setdefault(
                    (a.source, a.target),
                    {
                        "source": a.source,
                        "target": a.target,
                        "defender": int(state.owners[a.target]),
                        "defenders": int(state.armies[a.target]),
                    },
                )
                if a.blitz:
                    o["max_commit"] = a.commit
                else:
                    o["max_dice"] = a.dice
        return options

    # -- Moves and what they did --

    def _apply(self, action) -> list[dict]:
        """Apply one move for whoever's turn it is, log it, and describe it."""
        before = self.state
        after, fight = step_with_battle(before, action, self.rng)  # raises IllegalActionError, changing nothing
        self.state = after
        self.actions.append({"seat": before.current_player, "action": action_to_dict(action)})
        for observe in self._observers:
            observe(before, action, after)
        for c, owner in enumerate(continent_holders(after)):
            if owner != self._holds[c][0]:
                self._holds[c] = (owner, after.round if owner is not None else None)
        return self._describe(before, action, after, fight)

    def _describe(self, before: GameState, action, after: GameState, fight) -> list[dict]:
        """Lines for the page's game log, e.g. "Bot 3 takes Brazil from you".
        Each is ``{"kind", "seat", "text", "territories"}`` plus details for
        attacks. Only says what everyone at the table could see."""
        seat = before.current_player
        events: list[dict] = []

        def add(kind: str, text: str, places=(), **details) -> None:
            events.append({"kind": kind, "seat": seat, "text": text, "territories": [int(t) for t in places], **details})

        if isinstance(action, TradeCards):
            gain = after.armies_to_place - before.armies_to_place
            cards = ", ".join(_card_label(c) for c in action.cards)
            text = f"{self._does(seat, 'trade')} {cards} for {gain} armies"
            bonus = np.flatnonzero(after.armies != before.armies).tolist()
            for t in bonus:
                text += f", +{int(after.armies[t] - before.armies[t])} on {TERRITORY_NAMES[t]}"
            add("trade", text, bonus)
        elif isinstance(action, Place):
            t = int(action.territory)
            add("place", f"{self._does(seat, 'place')} {int(action.armies)} on {TERRITORY_NAMES[t]}", [t])
        elif isinstance(action, Attack):
            source, target = int(action.source), int(action.target)
            defender = int(before.owners[target])
            where = f"{TERRITORY_NAMES[target]} from {TERRITORY_NAMES[source]}"
            losses = f"{self._loses(seat, fight.attacker_losses)}, {self._loses(defender, fight.defender_losses)}"
            if action.blitz:
                text = f"{self._does(seat, 'blitz')} {where}: {losses}"
            else:
                dice = f"{'-'.join(map(str, fight.attacker_dice))} v {'-'.join(map(str, fight.defender_dice))}"
                text = f"{self._does(seat, 'attack')} {where}, rolling {dice}: {losses}"
            add(
                "attack",
                text,
                [source, target],
                defender=defender,
                source=source,
                target=target,
                blitz=bool(action.blitz),
                attacker_dice=list(fight.attacker_dice),
                defender_dice=list(fight.defender_dice),
                attacker_losses=fight.attacker_losses,
                defender_losses=fight.defender_losses,
                captured=fight.captured,
            )
            if fight.captured:
                add("capture", f"{self._does(seat, 'take')} {TERRITORY_NAMES[target]} from {self._obj(defender)}", [target], defender=defender)
                if defender in after.eliminated and defender not in before.eliminated:
                    text = f"{self._does(seat, 'knock')} {self._obj(defender)} out"
                    taken = len(before.hands[defender])
                    if taken:
                        whose = "your" if defender == self.human_seat else "their"
                        text += f" and {'take' if seat == self.human_seat else 'takes'} {whose} {taken} card{'s' * (taken != 1)}"
                    add("knockout", text, defender=defender, cards=taken)
        elif isinstance(action, MoveIn):
            _, target, _ = before.pending_move_in
            add("move_in", f"{self._does(seat, 'move')} {int(action.armies)} into {TERRITORY_NAMES[target]}", [target])
        elif isinstance(action, Fortify):
            source, target = int(action.source), int(action.target)
            add(
                "fortify",
                f"{self._does(seat, 'move')} {int(action.armies)} from {TERRITORY_NAMES[source]} to {TERRITORY_NAMES[target]}",
                [source, target],
            )

        # Fortifying or skipping it ends the turn, which may draw a card. Only
        # the drawer sees which card it is.
        if isinstance(action, Fortify | SkipFortify) and len(after.hands[seat]) > len(before.hands[seat]):
            if seat == self.human_seat:
                add("card", f"You draw a card: {_card_label(after.hands[seat][-1])}")
            else:
                add("card", f"{self._does(seat, 'draw')} a card")
        if is_terminal(after):
            champion = winner(after)
            if champion is None:
                add("game_over", f"The game ends in a draw: round {after.rules.max_rounds} was the last")
            else:
                ending = "You own" if champion == self.human_seat else "It owns"
                add("game_over", f"{self._does(champion, 'win')}! {ending} all {NUM_TERRITORIES} territories")
        elif after.turn != before.turn:
            events += self._turn_start(after)
        return events

    def _turn_start(self, state: GameState) -> list[dict]:
        seat = state.current_player
        whose = "Your" if seat == self.human_seat else f"{self.name(seat)}'s"
        text = f"Round {state.round}: {whose} turn, {state.armies_to_place} armies to place"
        return [{"kind": "turn", "seat": seat, "text": text, "territories": []}]

    # -- The log --

    def _log(self) -> dict:
        """The game log: the seed, the rules and every move in order, plus
        how it ended. ``scripts/replay_log.py`` replays it. The final state
        shows every hand and the draw pile, so the page offers the log only
        once the game is over."""
        state = self.state
        over = is_terminal(state)
        return {
            "format": LOG_FORMAT,
            "version": LOG_VERSION,
            "seed": self.seed,
            "engine_rng": "numpy.random.default_rng(seed)",
            "human_seat": self.human_seat,
            # Each seat's bot, by name: "HeuristicBot (Turtle)" for a personality.
            "players": ["human" if p == self.human_seat else bot_label(self.bots[p]) for p in range(state.num_players)],
            "autoplay_moves": self.autoplay_moves,
            "rules": dataclasses.asdict(self.rules),
            "actions": self.actions,
            "over": over,
            "result": game_result(self.seed, state, len(self.actions)) if over else None,
            "final_state": json.loads(state.to_json()),
        }


def continent_holders(state: GameState) -> list:
    """Who holds each whole continent, in continent order, or None."""
    found = []
    for c in range(NUM_CONTINENTS):
        holders = set(state.owners[CONTINENT_MASK[c]].tolist())
        found.append(int(holders.pop()) if len(holders) == 1 else None)
    return found


def _refuse(reason: str) -> str:
    return json.dumps({"ok": False, "error": reason})


def _card_label(card: int) -> str:
    """"Brazil (artillery)" or "a wild card"."""
    return "a wild card" if is_wild(card) else f"{TERRITORY_NAMES[card]} ({SYMBOL_NAMES[card_symbol(card)]})"


# ---- Game logs ------------------------------------------------------------------


class ReplayError(ValueError):
    """A game log that can't be replayed. The message says why."""


def log_digest(log: dict) -> str:
    """A SHA-256 fingerprint of a game log, the same on any computer."""
    text = json.dumps(log, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def replay_log(log: dict) -> GameState:
    """Replay a game log from the start and return the state it ends in.

    Sets the game up from the log's seed and rules, exactly as HumanGame did,
    then applies every logged move with ``step()``. Each move must be by the
    player whose turn it was and must be allowed, or ``ReplayError`` says
    which move went wrong. A log from an older version in
    ``OLD_LOG_VERSIONS`` is replayed too, and if a move is refused the error
    also says why an old log may not replay.
    """
    if not isinstance(log, dict) or log.get("format") != LOG_FORMAT:
        raise ReplayError(f"this isn't a game log from the game page (its format should be {LOG_FORMAT!r})")
    version = log.get("version")
    if version != LOG_VERSION and version not in OLD_LOG_VERSIONS:
        raise ReplayError(f"this log is version {version!r}; this code reads version {LOG_VERSION}")
    try:
        return _replay(log)
    except ReplayError as err:
        if version in OLD_LOG_VERSIONS:
            raise ReplayError(f"{err}\n{OLD_LOG_VERSIONS[version]}") from None
        raise


def _replay(log: dict) -> GameState:
    try:
        rules = RuleSet(**log["rules"])
        seed = log["seed"]
        rng = np.random.default_rng(seed)
        moves = list(log["actions"])
    except (KeyError, TypeError, ValueError) as err:
        raise ReplayError(f"the log's seed, rules or actions are missing or broken: {err}") from None
    state = new_game(rules, rng)
    for i, entry in enumerate(moves, 1):
        if not isinstance(entry, dict):
            raise ReplayError(f"move {i} isn't a {{\"seat\", \"action\"}} object: {entry!r}")
        if is_terminal(state):
            raise ReplayError(f"move {i}: the game was already over")
        if entry.get("seat") != state.current_player:
            raise ReplayError(f"move {i} is by seat {entry.get('seat')!r}, but it was seat {state.current_player}'s turn")
        try:
            state = step(state, action_from_dict(entry.get("action")), rng)
        except IllegalActionError as err:
            raise ReplayError(f"move {i} {json.dumps(entry.get('action'))} was refused: {err}") from None
    return state


def check_log(log: dict) -> dict:
    """Replay ``log`` and compare the end with what the log recorded.

    Returns ``{"actions", "over", "same_state", "same_result", "result",
    "note"}``. ``note`` is None, or for an old log that doesn't match, why
    an old log may not replay (``OLD_LOG_VERSIONS``).
    """
    state = replay_log(log)
    over = is_terminal(state)
    result = game_result(log["seed"], state, len(log["actions"])) if over else None
    same_state = json.loads(state.to_json()) == log.get("final_state")
    same_result = result == log.get("result") and over == log.get("over")
    old = OLD_LOG_VERSIONS.get(log.get("version"))
    return {
        "actions": len(log["actions"]),
        "over": over,
        "same_state": same_state,
        "same_result": same_result,
        "result": result,
        "note": old if old and not (same_state and same_result) else None,
    }


def autoplay_game(seed: int, human_seat: int = 0, bots: str = "random", autoplay: str | None = None) -> HumanGame:
    """Play a whole HumanGame through its JSON interface, with the bot for
    the human's seat (``autoplay``, as in ``HumanGame``) choosing every human
    move: the same steps the page's check mode takes in the browser, where
    ``autoplay`` is "random"."""
    game = HumanGame(seed, human_seat, bots, autoplay)
    while not game.over():
        if game.your_turn():
            move = json.loads(game.autoplay_action())
            reply = json.loads(game.act(json.dumps(move["action"])))
        else:
            reply = json.loads(game.bot_step())
        if not reply["ok"]:
            raise RuntimeError(f"move {len(game.actions) + 1} was refused: {reply['error']}")
    return game


# ---- Random games, for checking and timing ----------------------------------------


def game_result(seed: int, state, moves: int) -> dict:
    """What the browser and Python must agree on for one game."""
    return {
        "seed": seed,
        "winner": winner(state),
        "finishing_order": finishing_order(state),
        "turn_order": list(state.turn_order),
        "rounds": state.round,
        "turns": state.turn,
        "moves": moves,
    }


def speed_test(first_seed: int, games: int) -> str:
    """Play games ``first_seed`` to ``first_seed + games - 1`` with
    ``play_game``. Returns JSON with the moves, the seconds they took (only
    the play, not the bookkeeping) and every game's result, so the browser
    and Python can be compared game by game."""
    rules = RuleSet()
    moves = 0
    seconds = 0.0
    results = []
    for seed in range(first_seed, first_seed + games):
        start = time.perf_counter()
        state, n = play_game(rules, random_bots(seed, rules.num_players), np.random.default_rng(seed))
        seconds += time.perf_counter() - start
        moves += n
        results.append(game_result(seed, state, n))
    return json.dumps({"games": games, "moves": moves, "seconds": seconds, "results": results})
