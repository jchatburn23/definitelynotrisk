"""The engine's public interface (CLAUDE.md section 5.1).

Written so far:

- ``new_game(rules, rng) -> GameState``: random setup (section 4.4).
- ``reinforcements(state, player)``: armies for the start of a turn (section 4.2).
- ``trade_value(state, player, cards)``: what trading a set would give.
- ``is_knockout_trade(state)``: is this the forced trading after a knockout?
- ``step(state, action, rng) -> GameState``: every part of a turn
  (trading, placing, attacking, moving in, fortifying), knocking players
  out, winning, and the draw at ``max_rounds``. It never changes the old
  state.
- ``step_with_battle(state, action, rng)``: the same, plus what an attack
  did (losses, and the dice of a single roll), for the web page to show.
- ``is_terminal(state)``, ``winner(state)`` and ``finishing_order(state)``.
- ``play_game(rules, players, rng)``: plays a whole game with one player
  object per seat, showing every move to the bots that ``observe``
  (``observers``).
- ``legal_actions(state)`` is in actions.py.

Still to come:

- ``observation(state, player) -> numpy array``, for the learning code

``GameState.to_json()`` and ``GameState.from_json()`` in state.py handle the
web page, saved games and replays.

All randomness comes from the ``numpy.random.Generator`` passed in, so the
same seed and the same actions always give the same game (ground rule 3).
"""

from __future__ import annotations

import operator
from typing import NamedTuple

import numpy as np

from engine import battle
from engine.actions import (
    Attack,
    EndAttack,
    Fortify,
    IllegalActionError,
    MoveIn,
    Place,
    SkipFortify,
    SkipTrade,
    TradeCards,
)
from engine.cards import (
    MUST_TRADE_AT,
    TERRITORY_BONUS,
    card_name,
    has_set,
    is_valid_set,
    is_wild,
    new_deck,
    set_value,
)
from engine.map_classic import (
    ADJACENCY,
    CONTINENT_BONUS,
    CONTINENT_MASK,
    NUM_TERRITORIES,
    TERRITORY_NAMES,
    connected_groups,
)
from engine.rules import RuleSet
from engine.state import GameState


def new_game(rules: RuleSet, rng: np.random.Generator) -> GameState:
    """Set up a new game at random, like the app's auto setup.

    1. The turn order is shuffled.
    2. The 42 territories are shuffled and dealt one at a time in turn
       order, so everyone gets the same number, give or take one. With 4
       or 5 players 42 doesn't split evenly, and the first two players in
       turn order get one extra.
    3. Every territory gets 1 army. Each player's other starting armies are
       then placed one at a time on their own territories, each army on a
       territory picked at random.
    4. The deck is shuffled.

    The first player's turn then starts. Nobody holds cards yet, so it
    starts at the reinforce phase.
    """
    if rules.neutral_player:
        raise NotImplementedError("the neutral player isn't built yet")
    n = rules.num_players

    turn_order = tuple(int(p) for p in rng.permutation(n))

    owners = np.empty(NUM_TERRITORIES, dtype=np.int64)
    deal_order = rng.permutation(NUM_TERRITORIES)
    owners[deal_order] = np.array(turn_order)[np.arange(NUM_TERRITORIES) % n]

    armies = np.ones(NUM_TERRITORIES, dtype=np.int64)
    for player in range(n):
        mine = np.flatnonzero(owners == player)
        extra = rules.starting_armies_each - len(mine)
        armies[mine] += rng.multinomial(extra, np.full(len(mine), 1 / len(mine)))

    state = GameState(
        rules=rules,
        owners=owners,
        armies=armies,
        turn_order=turn_order,
        current_player=turn_order[0],
        phase="reinforce",
        turn=1,
        round=1,
        armies_to_place=0,
        hands=((),) * n,
        draw_pile=new_deck(rules, rng),
        sets_traded=0,
        captured_this_turn=False,
        pending_move_in=None,
        eliminated=(),
    )
    _begin_turn(state)
    return state


def reinforcements(state: GameState, player: int) -> int:
    """Armies ``player`` gets at the start of a turn, before any card trade.

    ``max(3, territories // 3)``, plus the bonus for each continent the
    player owns all of (section 4.2). Call it at the start of the turn:
    continent bonuses count continents owned then.
    """
    owned = state.owners == player
    base = max(3, int(owned.sum()) // 3)
    # A continent is whole if none of its territories belongs to anyone else.
    whole = ~(CONTINENT_MASK & ~owned).any(axis=1)
    return base + int(CONTINENT_BONUS[whole].sum())


def _begin_turn(state: GameState) -> None:
    """Start the current player's turn. Changes ``state``: pass a fresh copy.

    The armies to place are worked out now, from what the player owns at the
    start of the turn. The turn starts with trading if the player holds a
    valid set, and otherwise goes straight to placing armies.
    """
    player = state.current_player
    state.armies_to_place = reinforcements(state, player)
    state.captured_this_turn = False
    state.phase = "trade" if has_set(state.hands[player]) else "reinforce"


# --- step() -----------------------------------------------------------------

_ALLOWED = {
    "trade": "TradeCards or SkipTrade",
    "reinforce": "Place",
    "attack": "Attack or EndAttack",
    "move_in": "MoveIn",
    "fortify": "Fortify or SkipFortify",
}


def step(state: GameState, action, rng: np.random.Generator) -> GameState:
    """Apply ``action`` for the current player and return the new state.

    ``state`` is never changed. An action that isn't allowed raises
    ``IllegalActionError`` with the reason. ``legal_actions(state)`` in
    actions.py lists the allowed actions.
    """
    phase = state.phase
    if phase == "trade":
        if isinstance(action, TradeCards):
            return _trade(state, action)
        if isinstance(action, SkipTrade):
            return _skip_trade(state)
    elif phase == "reinforce":
        if isinstance(action, Place):
            return _place(state, action)
    elif phase == "attack":
        if isinstance(action, Attack):
            return _attack(state, action, rng)[0]
        if isinstance(action, EndAttack):
            return _end_attack(state)
    elif phase == "move_in":
        if isinstance(action, MoveIn):
            return _move_in(state, action)
    elif phase == "fortify":
        if isinstance(action, Fortify):
            return _fortify(state, action)
        if isinstance(action, SkipFortify):
            new = state.copy()
            _end_turn(new)
            return new
    elif phase == "game_over":
        raise IllegalActionError("the game is over")
    else:
        raise ValueError(f"unknown phase {phase!r}")
    raise IllegalActionError(
        f"{type(action).__name__} isn't allowed in the {phase} phase (allowed: {_ALLOWED[phase]})"
    )


class BattleResult(NamedTuple):
    """What one attack did, from ``step_with_battle()``.

    - ``attacker_losses``, ``defender_losses``: troops each side lost.
    - ``attacker_dice``, ``defender_dice``: a single roll's dice, highest
      first. Both are empty for a blitz, which is settled with one draw from
      its table (battle.py), so it has no dice to show.
    - ``captured``: True if the attacker took the territory.
    """

    attacker_losses: int
    defender_losses: int
    attacker_dice: tuple[int, ...]
    defender_dice: tuple[int, ...]
    captured: bool


def step_with_battle(state: GameState, action, rng: np.random.Generator) -> tuple[GameState, BattleResult | None]:
    """Like ``step()``, but also return what an attack did.

    Returns ``(new state, BattleResult)`` for an attack and ``(new state,
    None)`` for anything else. It draws exactly the same random numbers as
    ``step()``, so a game can mix the two and still be the same game. The web
    page uses it to show the dice of single rolls and the losses of a blitz.
    """
    if state.phase == "attack" and isinstance(action, Attack):
        return _attack(state, action, rng)
    return step(state, action, rng), None


def _whole_number(value, what: str) -> int:
    if isinstance(value, bool):
        raise IllegalActionError(f"{what} must be a whole number, not {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise IllegalActionError(f"{what} must be a whole number, not {value!r}") from None


def _territory(value, what: str) -> int:
    t = _whole_number(value, what)
    if not 0 <= t < NUM_TERRITORIES:
        raise IllegalActionError(f"there's no territory {t} (territories are 0 to {NUM_TERRITORIES - 1})")
    return t


class TradeValue(NamedTuple):
    """What trading one set gives, from ``trade_value()``.

    - ``armies``: armies added to those still to place.
    - ``bonus_territory``: the territory that gets the +2 territory bonus
      straight away, or None.
    - ``bonus_armies``: 2 with a bonus territory, otherwise 0.
    """

    armies: int
    bonus_territory: int | None
    bonus_armies: int


def trade_value(state: GameState, player: int, cards) -> TradeValue:
    """What trading ``cards``, a valid set, would give ``player`` now.

    The set's value comes from ``rules.card_mode`` (section 4.3). With
    ``territory_card_bonus`` on, the first card, in the order given, whose
    territory the player owns gets +2 armies; at most one card per trade.
    ``step()`` uses this for every trade, so the page and the bots can ask
    what a set is worth without playing it. It doesn't check that the
    cards make a valid set or that the player holds them.
    """
    armies = set_value(cards, state.rules, state.sets_traded)
    if state.rules.territory_card_bonus:
        for card in cards:
            if not is_wild(card) and state.owners[card] == player:
                return TradeValue(armies, int(card), TERRITORY_BONUS)
    return TradeValue(armies, None, 0)


def _trade(state: GameState, action: TradeCards) -> GameState:
    player = state.current_player
    hand = state.hands[player]
    try:
        cards = tuple(_whole_number(c, "a card") for c in action.cards)
    except TypeError:
        raise IllegalActionError(f"TradeCards needs a tuple of 3 cards, not {action.cards!r}") from None
    if len(cards) != 3:
        raise IllegalActionError(f"a trade is exactly 3 cards, not {len(cards)}")
    if len(set(cards)) != 3:
        raise IllegalActionError(f"the same card can't be traded twice: {cards}")
    for card in cards:
        if card not in hand:
            raise IllegalActionError(f"player {player} doesn't hold card {card}")
    if not is_valid_set(cards):
        names = ", ".join(card_name(c) for c in cards)
        raise IllegalActionError(
            f"{names} isn't a valid set: trade three of one symbol, one of each, or any two plus a wild"
        )

    gain = trade_value(state, player, cards)
    new = state.copy()
    new.armies_to_place += gain.armies
    new.sets_traded += 1
    if gain.bonus_territory is not None:
        new.armies[gain.bonus_territory] += gain.bonus_armies
    kept = tuple(c for c in hand if c not in cards)
    new.hands = state.hands[:player] + (kept,) + state.hands[player + 1 :]
    new.draw_pile = state.draw_pile + cards  # traded cards go to the bottom
    # Trading goes on while it's forced (5 or more cards). Below that it stops
    # after a knockout, while at the start of a turn another set may still be
    # traded if the player wants.
    if len(kept) < MUST_TRADE_AT and (is_knockout_trade(state) or not has_set(kept)):
        new.phase = "reinforce"
    return new


def is_knockout_trade(state: GameState) -> bool:
    """True in the forced trading straight after a knockout (section 4.3).

    The trade phase comes at the start of a turn, before any attack, or
    after the move-in that knocked a player out. So a trade phase after a
    capture this turn is always the knockout one. There, trading is forced
    while the player holds 5 or more cards, and stops as soon as they hold
    fewer, with no optional trade.
    """
    return state.phase == "trade" and state.captured_this_turn


def _skip_trade(state: GameState) -> GameState:
    held = len(state.hands[state.current_player])
    if held >= MUST_TRADE_AT:
        raise IllegalActionError(
            f"player {state.current_player} holds {held} cards, so must trade until holding "
            f"fewer than {MUST_TRADE_AT}"
        )
    new = state.copy()
    new.phase = "reinforce"
    return new


def _place(state: GameState, action: Place) -> GameState:
    player = state.current_player
    territory = _territory(action.territory, "the territory")
    armies = _whole_number(action.armies, "the number of armies")
    owner = int(state.owners[territory])
    if owner != player:
        raise IllegalActionError(
            f"player {player} can't place armies on {TERRITORY_NAMES[territory]}: it belongs to player {owner}"
        )
    left = state.armies_to_place
    if not 1 <= armies <= left:
        raise IllegalActionError(f"player {player} can place 1 to {left} armies, not {armies}")

    new = state.copy()
    new.armies[territory] += armies
    new.armies_to_place -= armies
    if new.armies_to_place == 0:
        new.phase = "attack"
    return new


def _attack(state: GameState, action: Attack, rng: np.random.Generator) -> tuple[GameState, BattleResult]:
    player = state.current_player
    source = _territory(action.source, "the source")
    target = _territory(action.target, "the target")
    source_name, target_name = TERRITORY_NAMES[source], TERRITORY_NAMES[target]
    if state.owners[source] != player:
        raise IllegalActionError(
            f"player {player} can't attack from {source_name}: it belongs to player {int(state.owners[source])}"
        )
    spare = int(state.armies[source]) - 1
    if spare < 1:
        raise IllegalActionError(f"can't attack from {source_name}: it has only 1 army (it needs at least 2)")
    if state.owners[target] == player:
        raise IllegalActionError(f"can't attack {target_name}: player {player} owns it already")
    if not ADJACENCY[source, target]:
        raise IllegalActionError(f"{source_name} and {target_name} don't share a border")
    if not isinstance(action.blitz, bool):
        raise IllegalActionError(f"blitz must be True or False, not {action.blitz!r}")
    defenders = int(state.armies[target])

    if action.blitz:
        if action.dice is not None:
            raise IllegalActionError("dice is only for single rolls (blitz=False); a blitz uses commit")
        commit = spare if action.commit is None else _whole_number(action.commit, "commit")
        if not 1 <= commit <= spare:
            raise IllegalActionError(f"can commit 1 to {spare} troops from {source_name}, not {commit}")
        attacker_losses, defender_losses = battle.blitz(commit, defenders, rng, state.rules.dice_mode)
        # The roll that captures never costs the attacker a troop, so the
        # last roll used min(3, attackers left) dice (battle.blitz docstring).
        fewest_to_move = min(3, commit - attacker_losses)
        dice_shown = ((), ())
    else:
        if action.commit is not None:
            raise IllegalActionError("commit is only for a blitz; a single roll uses dice")
        most_dice = min(3, spare)
        dice = most_dice if action.dice is None else _whole_number(action.dice, "dice")
        if not 1 <= dice <= most_dice:
            raise IllegalActionError(f"can roll 1 to {most_dice} dice from {source_name}, not {dice}")
        if not state.rules.defender_always_max:
            raise NotImplementedError("defenders choosing their dice isn't built yet")
        roll = battle.roll_dice(dice, min(2, defenders), rng)
        attacker_losses, defender_losses = roll.attacker_losses, roll.defender_losses
        fewest_to_move = dice
        dice_shown = (roll.attacker_dice, roll.defender_dice)

    new = state.copy()
    new.armies[source] -= attacker_losses
    new.armies[target] -= defender_losses
    captured = bool(new.armies[target] == 0)
    if captured:
        _capture(new, source, target, fewest_to_move)
    return new, BattleResult(int(attacker_losses), int(defender_losses), *dice_shown, captured)


def _capture(state: GameState, source: int, target: int, fewest_to_move: int) -> None:
    """The current player takes ``target``. Changes ``state``: pass a fresh copy."""
    player = state.current_player
    loser = int(state.owners[target])
    state.owners[target] = player
    state.captured_this_turn = True
    if not (state.owners == loser).any():
        # Knocked out: the attacker takes the loser's cards.
        state.eliminated += (loser,)
        hands = list(state.hands)
        hands[player] = hands[player] + hands[loser]
        hands[loser] = ()
        state.hands = tuple(hands)
    if (state.owners == player).all():
        # That was the last territory. Move in the fewest armies so the
        # board stays whole, and the game ends with no more decisions.
        state.armies[source] -= fewest_to_move
        state.armies[target] += fewest_to_move
        state.phase = "game_over"
        return
    state.pending_move_in = (source, target, fewest_to_move)
    state.phase = "move_in"


def _move_in(state: GameState, action: MoveIn) -> GameState:
    source, target, fewest = state.pending_move_in
    armies = _whole_number(action.armies, "the number of armies")
    most = int(state.armies[source]) - 1
    if not fewest <= armies <= most:
        raise IllegalActionError(
            f"must move {fewest} to {most} armies from {TERRITORY_NAMES[source]} "
            f"into {TERRITORY_NAMES[target]}, not {armies}"
        )
    new = state.copy()
    new.armies[source] -= armies
    new.armies[target] += armies
    new.pending_move_in = None
    if len(new.hands[new.current_player]) >= MUST_TRADE_AT:
        # 5 or more cards after a knockout: trade until holding fewer than 5,
        # place those armies, then carry on attacking (section 4.3). With
        # fewer than 5 there's no trade at all until the next turn.
        new.phase = "trade"
    else:
        new.phase = "attack"
    return new


def _end_attack(state: GameState) -> GameState:
    new = state.copy()
    new.phase = "fortify"
    return new


def _fortify(state: GameState, action: Fortify) -> GameState:
    player = state.current_player
    source = _territory(action.source, "the source")
    target = _territory(action.target, "the target")
    armies = _whole_number(action.armies, "the number of armies")
    source_name, target_name = TERRITORY_NAMES[source], TERRITORY_NAMES[target]
    for t, name in ((source, source_name), (target, target_name)):
        if state.owners[t] != player:
            raise IllegalActionError(
                f"player {player} can't fortify with {name}: it belongs to player {int(state.owners[t])}"
            )
    if source == target:
        raise IllegalActionError("a fortify needs two different territories")
    if state.rules.fortify_mode == "adjacent":
        if not ADJACENCY[source, target]:
            raise IllegalActionError(f"{source_name} and {target_name} don't share a border (fortify_mode='adjacent')")
    else:
        groups = connected_groups(state.owners == player)
        if groups[source] != groups[target]:
            raise IllegalActionError(
                f"{source_name} and {target_name} aren't joined by a chain of player {player}'s territories"
            )
    most = int(state.armies[source]) - 1
    if not 1 <= armies <= most:
        raise IllegalActionError(f"can move 1 to {most} armies from {source_name}, not {armies} (1 stays behind)")
    new = state.copy()
    new.armies[source] -= armies
    new.armies[target] += armies
    _end_turn(new)
    return new


def _end_turn(state: GameState) -> None:
    """Finish the current player's turn. Changes ``state``: pass a fresh copy.

    A player who captured a territory this turn draws the top card (at most
    one a turn; none if the pile is empty). Play then passes to the next
    player in turn order who is still in the game. Passing the end of the
    turn order starts a new round; starting round ``max_rounds + 1`` ends
    the game as a draw instead.
    """
    player = state.current_player
    if state.captured_this_turn and state.draw_pile:
        hands = list(state.hands)
        hands[player] = hands[player] + state.draw_pile[:1]
        state.hands = tuple(hands)
        state.draw_pile = state.draw_pile[1:]

    order = state.turn_order
    i = order.index(player)
    next_round = state.round
    while True:
        i += 1
        if i == len(order):
            i = 0
            next_round += 1
        if order[i] not in state.eliminated:
            break
    if next_round > state.rules.max_rounds:
        state.phase = "game_over"  # a draw: nobody owns every territory
        return
    state.round = next_round
    state.current_player = order[i]
    state.turn += 1
    _begin_turn(state)


# --- The end of the game ------------------------------------------------------


def is_terminal(state: GameState) -> bool:
    """True once the game is over."""
    return state.phase == "game_over"


def winner(state: GameState) -> int | None:
    """The player who owns every territory, or None (the game is still on, or
    it ended as a draw at ``max_rounds``)."""
    first = int(state.owners[0])
    return first if (state.owners == first).all() else None


def is_draw(state: GameState) -> bool:
    """True if the game ended at ``max_rounds`` with nobody owning everything."""
    return is_terminal(state) and winner(state) is None


def finishing_order(state: GameState) -> list[int]:
    """Players from first to last, once the game is over (section 4.4).

    Players still in come first: after a win that's just the winner; after a
    draw they're ranked by territories, then armies, then seat number (most
    first, lower seat first). The knocked-out players follow in reverse
    order of being knocked out, so the last one out comes next.
    """
    if not is_terminal(state):
        raise ValueError("the game isn't over")
    territories, armies = state.territory_counts(), state.army_counts()
    still_in = [p for p in range(state.num_players) if p not in state.eliminated]
    still_in.sort(key=lambda p: (-territories[p], -armies[p], p))
    return still_in + list(reversed(state.eliminated))


def observers(players) -> list:
    """The ``observe`` methods of the players that have one, each player once.

    A bot may have an ``observe(before, action, after)`` method. Whoever runs
    a game (``play_game``, eval/tournament.py, web/bridge.py) calls it for
    every such bot after every move, whoever made it, so bots can remember
    what each player has done (bots/memory.py). ``before`` and ``after`` are
    whole states, hidden cards included: a bot must only use what a player at
    the table could see.
    """
    found = {}
    for player in players:
        observe = getattr(player, "observe", None)
        if observe is not None:
            found.setdefault(id(player), observe)
    return list(found.values())


def play_game(
    rules: RuleSet, players, rng: np.random.Generator, max_moves: int = 1_000_000, watchers=()
) -> tuple[GameState, int]:
    """Play a whole game and return ``(final state, number of moves)``.

    ``players[p]`` makes the decisions for seat ``p``: any object with a
    ``choose_action(state)`` method, such as ``RandomBot``. After every move,
    each player with an ``observe(before, action, after)`` method sees it
    (``observers``), and so does each of ``watchers`` (objects with
    ``observe`` that don't play, such as eval/table_stats.py's). All the
    game's own randomness (setup and dice) comes from ``rng``; bots use
    their own. ``max_moves`` is only a safety net against a bug that never
    ends a game.
    """
    if len(players) != rules.num_players:
        raise ValueError(f"need {rules.num_players} players, got {len(players)}")
    watching = observers(players) + [w.observe for w in watchers]
    state = new_game(rules, rng)
    moves = 0
    while state.phase != "game_over":
        action = players[state.current_player].choose_action(state)
        after = step(state, action, rng)
        for observe in watching:
            observe(state, action, after)
        state = after
        moves += 1
        if moves >= max_moves:
            raise RuntimeError(f"the game didn't end within {max_moves} moves")
    return state, moves
