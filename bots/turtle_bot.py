"""TurtleBot: takes the easiest small continent, stacks its border and waits.

A baseline (CLAUDE.md section 6, stage 0) that plays the strategy that beat
five HeuristicBots on 2026-12-08: sit in Australia, never attack without a
reason, and let the others wear each other down, then sweep with one big
stack. Its rules, decision by decision:

- **Home:** the continent it holds whole (Australia first, then South
  America, then any other); otherwise the easier of Australia and South
  America to take, where it has a foothold (a territory in it or next to
  it). Ease is its armies in and next to the continent / (the enemy armies
  in it + 1), Australia's counted 1.5 times. It keeps its home unless the
  other becomes twice as easy. With a foothold in neither, its home is the
  continent it owns the largest share of among those it can attack into
  (like GreedyBot's target).
- **Trade** whenever it can, the set that pays most (the +2 included).
- **Reinforce:** all its armies on one territory. Before it holds its home,
  that's the territory best placed to attack into it (most armies compared
  with the weakest enemy territory it borders there). Once it holds it,
  that's the home's most threatened border territory (enemy armies next to
  it minus its own); during a breakout, its stack.
- **Attack,** by blitz, only for one of these reasons, in this order:
  1. *Taking its home:* an enemy territory there, at a win chance of at
     least ``TAKE_CHANCE``.
  2. *A knockout chain:* a player it can reach holds cards, has at most
     ``CHAIN_TERRITORIES`` territories, and its own cards and theirs make a
     trade straight away; it attacks them at ``CHAIN_CHANCE`` or better.
  3. *A breakout:* when its biggest front-line stack is at least
     ``BREAKOUT_MIN`` armies and ``BREAKOUT_RATIO`` times the enemy armies
     next to it, it sweeps out with that stack for the rest of the turn,
     attacking at ``SWEEP_CHANCE`` or better (knockouts first, then the
     weakest territories), moving everything in.
  4. *A card:* if it hasn't taken a territory yet this turn, one capture
     with the fewest troops that give at least ``CARD_CHANCE`` (at most
     ``CARD_COMMIT``), preferring targets that don't break anyone's bonus.
     It moves in the fewest, so the stack stays home.
- **Move in:** the fewest after taking a territory for a card; otherwise
  all but one, unless the territory it attacked from still borders an enemy
  while it's taking its home (then about half).
- **Fortify** its biggest interior stack to its most threatened border it
  can reach, a border of its home if it holds one.

The thresholds were chosen on tuning games against HeuristicBots (seeds
10000 and up): patience pays. Taking its home only at 0.8 and breaking out
only at 40 troops roughly doubled its win rate over 0.6 and 12.

Blitz win chances come from ``bots.odds.win_chance`` with the game's
dice mode (Balanced Blitz by default: SMG Studio's method, used with
permission), exact except that stacks of 256 or more are rounded by under
1%. Every move it makes is legal: one ``legal_actions`` lists,
except that a card grab commits only some troops (``Attack(commit=k)``),
which ``step()`` accepts. Ties are broken with the rng passed in, and
numbers within ``TIE`` count as equal (``greedy_bot.top_items``), so the
same seed gives the same game on every computer. It has no memory of other
players. Python and numpy only, so it can run in the browser.
"""

from __future__ import annotations

import numpy as np

from bots.greedy_bot import top_items
from bots.odds import win_chance
from engine.actions import Attack, EndAttack, Fortify, MoveIn, Place, SkipFortify, TradeCards, move_in_choices
from engine.cards import MUST_TRADE_AT, valid_sets
from engine.game import trade_value
from engine.map_classic import (
    CONTINENT_INDEX,
    CONTINENT_TERRITORIES,
    NEIGHBOURS,
    NUM_CONTINENTS,
    NUM_TERRITORIES,
    TERRITORY_CONTINENT,
    connected_groups,
)
from engine.state import GameState

AUSTRALIA = CONTINENT_INDEX["australia"]
SOUTH_AMERICA = CONTINENT_INDEX["south_america"]
#: The small continents it makes its home, in order of preference.
HOMES = (AUSTRALIA, SOUTH_AMERICA)
#: Australia counts this much easier than South America.
AUSTRALIA_PREFERENCE = 1.5
#: It switches home only if the other is this many times easier.
SWITCH_RATIO = 2.0

#: Attack into its home continent at this win chance or better.
TAKE_CHANCE = 0.8
#: Attack a knockout chain's target at this win chance or better.
CHAIN_CHANCE = 0.6
#: A knockout chain's target has at most this many territories.
CHAIN_TERRITORIES = 3
#: Break out when the stack is at least this big ...
BREAKOUT_MIN = 40
#: ... and this many times the enemy armies next to it.
BREAKOUT_RATIO = 4.0
#: During a breakout, attack at this win chance or better.
SWEEP_CHANCE = 0.7
#: A card grab must be at least this likely ...
CARD_CHANCE = 0.9
#: ... with at most this many troops.
CARD_COMMIT = 6

_CONTINENT_OF = TERRITORY_CONTINENT.tolist()
_TERRITORIES = range(NUM_TERRITORIES)


class TurtleBot:
    """Follows the rules in this module's docstring. Ties are broken with
    ``rng``. Use one bot per seat per game: it remembers its home continent
    and what its last attack was for."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.home: int | None = None
        self._sweep_turn: int | None = None  # the turn it broke out in
        self._purpose: str | None = None  # why it made its last attack: "home", "chain", "sweep" or "card"

    def choose_action(self, state: GameState):
        phase = state.phase
        if phase == "attack":
            return self._attack(state)
        if phase == "reinforce":
            return self._reinforce(state)
        if phase == "move_in":
            return self._move_in(state)
        if phase == "fortify":
            return self._fortify(state)
        if phase == "trade":
            return self._trade(state)
        raise ValueError(f"no move to make in the {phase!r} phase")

    # -- Helpers --

    def _best(self, options):
        """The item with the highest score from ``(score, item)`` pairs; ties
        (``top_items``) are broken with the rng."""
        best = top_items(options)
        if len(best) == 1:
            return best[0]
        return best[int(self.rng.integers(len(best)))]

    def held(self, owners: list, me: int) -> list[int]:
        """The continents ``me`` owns whole, home continents first."""
        whole = [c for c in range(NUM_CONTINENTS) if all(owners[t] == me for t in CONTINENT_TERRITORIES[c])]
        return sorted(whole, key=lambda c: (c not in HOMES, HOMES.index(c) if c in HOMES else c))

    def home_continent(self, owners: list, armies: list, me: int) -> int | None:
        """The continent to take and hold (see the module docstring), or None
        if it owns every territory."""
        held = self.held(owners, me)
        if held:
            self.home = held[0]
            return self.home
        ease = {}
        for c in HOMES:
            members = CONTINENT_TERRITORIES[c]
            near = {n for t in members for n in NEIGHBOURS[t] if _CONTINENT_OF[n] != c}
            mine = sum(armies[t] for t in members if owners[t] == me) + sum(armies[n] for n in near if owners[n] == me)
            if mine:
                enemy = sum(armies[t] for t in members if owners[t] != me)
                ease[c] = mine / (enemy + 1) * (AUSTRALIA_PREFERENCE if c == AUSTRALIA else 1.0)
        if ease:
            best = self._best([(e, c) for c, e in ease.items()])
            if self.home in ease and ease[best] < SWITCH_RATIO * ease[self.home]:
                return self.home
            self.home = best
            return best
        # No foothold in either: the continent it owns most of, among those
        # it can attack into.
        options = []
        for c in range(NUM_CONTINENTS):
            members = CONTINENT_TERRITORIES[c]
            if any(owners[t] != me and any(owners[n] == me for n in NEIGHBOURS[t]) for t in members):
                options.append((sum(owners[t] == me for t in members) / len(members), c))
        if not options:
            return None
        tied = top_items(options)
        if self.home not in tied:
            self.home = tied[0] if len(tied) == 1 else tied[int(self.rng.integers(len(tied)))]
        return self.home

    @staticmethod
    def _enemy_next_to(t: int, owners: list, armies: list, me: int) -> int:
        return sum(armies[n] for n in NEIGHBOURS[t] if owners[n] != me)

    def _stack(self, owners: list, armies: list, me: int) -> int | None:
        """Its biggest territory that borders an enemy (lowest index on a tie)."""
        front = [t for t in _TERRITORIES if owners[t] == me and any(owners[n] != me for n in NEIGHBOURS[t])]
        return max(front, key=lambda t: (armies[t], -t)) if front else None

    def breakout(self, state: GameState) -> bool:
        """Whether its stack now dwarfs the enemy armies next to it."""
        me = state.current_player
        owners, armies = state.owners.tolist(), state.armies.tolist()
        s = self._stack(owners, armies, me)
        if s is None:
            return False
        return armies[s] >= BREAKOUT_MIN and armies[s] >= BREAKOUT_RATIO * self._enemy_next_to(s, owners, armies, me)

    # -- Each phase --

    def _trade(self, state: GameState):
        me = state.current_player
        options = []
        for cards in valid_sets(state.hands[me]):
            gain = trade_value(state, me, cards)
            options.append((gain.armies + gain.bonus_armies, TradeCards(cards)))
        return self._best(options)

    def _reinforce(self, state: GameState):
        me = state.current_player
        owners, armies = state.owners.tolist(), state.armies.tolist()
        left = state.armies_to_place
        held = self.held(owners, me)
        if held:
            if self.breakout(state):
                return Place(self._stack(owners, armies, me), left)
            # Stack the most threatened border of the continents it holds.
            border = [
                (self._enemy_next_to(t, owners, armies, me) - armies[t], t)
                for c in held
                for t in CONTINENT_TERRITORIES[c]
                if any(owners[n] != me for n in NEIGHBOURS[t])
            ]
            if border:
                return Place(self._best(border), left)
        home = self.home_continent(owners, armies, me)
        options = []
        for t in _TERRITORIES:
            if owners[t] == me:
                weakest = [armies[n] for n in NEIGHBOURS[t] if owners[n] != me and _CONTINENT_OF[n] == home]
                if weakest:
                    options.append((armies[t] - min(weakest), t))
        if not options:  # nothing next to its home: its biggest front-line stack
            s = self._stack(owners, armies, me)
            return Place(s if s is not None else int(np.flatnonzero(state.owners == me)[0]), left)
        return Place(self._best(options), left)

    def _attack(self, state: GameState):
        me = state.current_player
        owners, armies = state.owners.tolist(), state.armies.tolist()
        mode = state.rules.dice_mode
        held = self.held(owners, me)
        home = self.home_continent(owners, armies, me)

        def blitzes(min_chance, sources=None, targets=None):
            """(chance, source, target) for every full blitz at min_chance or better."""
            found = []
            for s in _TERRITORIES if sources is None else sources:
                if owners[s] != me or armies[s] < 2:
                    continue
                for t in NEIGHBOURS[s]:
                    if owners[t] != me and (targets is None or t in targets):
                        chance = win_chance(armies[s] - 1, armies[t], mode)
                        if chance >= min_chance:
                            found.append((chance, s, t))
            return found

        # 1. Taking its home.
        if home is not None and home not in held:
            members = set(CONTINENT_TERRITORIES[home])
            options = [((-armies[t], chance), (s, t)) for chance, s, t in blitzes(TAKE_CHANCE, targets=members)]
            if options:
                return self._blitz(state, self._best(options), "home")

        # 2. A knockout chain.
        if state.rules.card_mode != "none":
            held_count = state.territory_counts().tolist()
            mine = len(state.hands[me])
            chain = {
                t
                for t in _TERRITORIES
                if owners[t] != me
                and state.hands[owners[t]]
                and held_count[owners[t]] <= CHAIN_TERRITORIES
                and mine + len(state.hands[owners[t]]) >= MUST_TRADE_AT
            }
            if chain:
                options = [((-held_count[owners[t]], -armies[t], chance), (s, t)) for chance, s, t in blitzes(CHAIN_CHANCE, targets=chain)]
                if options:
                    return self._blitz(state, self._best(options), "chain")

        # 3. A breakout: decided at the first attack of the turn, kept for the turn.
        if self._sweep_turn != state.turn and not state.captured_this_turn and self.breakout(state):
            self._sweep_turn = state.turn
        if self._sweep_turn == state.turn:
            s = self._stack(owners, armies, me)
            if s is not None:
                held_count = state.territory_counts().tolist()
                options = [
                    ((held_count[owners[t]] == 1, -armies[t], chance), (s, t))
                    for chance, s, t in blitzes(SWEEP_CHANCE, sources=[s])
                ]
                if options:
                    return self._blitz(state, self._best(options), "sweep")

        # 4. A card, with as few troops as will do.
        if state.rules.card_mode != "none" and not state.captured_this_turn:
            options = []
            for s in _TERRITORIES:
                if owners[s] != me or armies[s] < 2:
                    continue
                for t in NEIGHBOURS[s]:
                    if owners[t] == me:
                        continue
                    for k in range(1, min(CARD_COMMIT, armies[s] - 1) + 1):
                        if win_chance(k, armies[t], mode) >= CARD_CHANCE:
                            c = _CONTINENT_OF[t]
                            breaks = all(owners[x] == owners[t] for x in CONTINENT_TERRITORIES[c])
                            options.append(((not breaks, -k, armies[s]), (s, t, k)))
                            break
            if options:
                s, t, k = self._best(options)
                self._purpose = "card"
                return Attack(s, t, blitz=True, commit=k)
        return EndAttack()

    def _blitz(self, state: GameState, pair: tuple[int, int], purpose: str) -> Attack:
        s, t = pair
        self._purpose = purpose
        return Attack(s, t, blitz=True, commit=int(state.armies[s]) - 1)

    def _move_in(self, state: GameState):
        choices = move_in_choices(state)
        fewest, most = choices[0], choices[-1]
        if self._purpose == "card":
            return MoveIn(fewest)
        source, _, _ = state.pending_move_in
        me = state.current_player
        if self._purpose == "home" and any(state.owners[n] != me for n in NEIGHBOURS[source]):
            return MoveIn(choices[len(choices) // 2])  # about half (legal_actions' middle choice)
        return MoveIn(most)

    def _fortify(self, state: GameState):
        me = state.current_player
        owners, armies = state.owners.tolist(), state.armies.tolist()
        held = set(self.held(owners, me))
        border, interior = [], []
        for t in _TERRITORIES:
            if owners[t] != me:
                continue
            if any(owners[n] != me for n in NEIGHBOURS[t]):
                border.append(t)
            elif armies[t] >= 2:
                interior.append(t)
        if not interior or not border:
            return SkipFortify()
        if state.rules.fortify_mode == "connected":
            groups = connected_groups(state.owners == me).tolist()
            reach = {s: [t for t in border if groups[t] == groups[s]] for s in interior}
        else:  # "adjacent"
            border_set = set(border)
            reach = {s: [t for t in NEIGHBOURS[s] if t in border_set] for s in interior}
        sources = [(armies[s], s) for s in interior if reach[s]]
        if not sources:
            return SkipFortify()
        source = self._best(sources)
        targets = reach[source]
        home_border = [t for t in targets if _CONTINENT_OF[t] in held]
        threat = [(self._enemy_next_to(t, owners, armies, me) - armies[t], t) for t in home_border or targets]
        return Fortify(source, self._best(threat), armies[source] - 1)
