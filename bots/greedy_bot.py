"""GreedyBot: a baseline that follows a few simple, fixed rules.

The second baseline (CLAUDE.md section 6, stage 0), after RandomBot. It has
no memory of other players and no idea of truces: it just grabs what looks
easy. Its rules, decision by decision:

- **Trade** whenever it can, choosing the set that pays the most armies
  (the +2 territory bonus counts).
- **Target continent:** of the continents it doesn't own yet and can attack
  into, the one it owns the largest share of. Ties go to its previous target
  if that's one of them, otherwise to the rng.
- **Reinforce:** all armies on one territory. If it's *under pressure* (an
  enemy stack next to a continent it owns has at least a 50% blitz chance of
  taking a border territory), that's the most threatened such territory.
  Otherwise it's the territory best placed to attack into the target
  continent: the most armies compared with the weakest enemy territory it
  borders there.
- **Attack** by blitz with every troop that can go, while the win chance is
  at least 0.7 (``bots.odds.win_chance``, with the game's dice mode:
  Balanced Blitz by default, SMG Studio's method, used with permission;
  exact, except that stacks of 256 or more are rounded by under 1%). It
  prefers, in order: knocking a player out (more so if they hold cards),
  targets in its target continent, weakly held territories, then the best
  win chance. If it hasn't captured anything yet this turn, it also takes
  one easy capture (at least 0.6) to earn a card.
- **Move in** all but one army, unless the territory it attacked from still
  borders an enemy; then about half (the "half" move-in that
  ``legal_actions`` offers).
- **Fortify** its biggest interior stack (a territory with no enemy
  neighbours) to its most threatened border it can reach: the one with the
  most enemy armies next to it compared with its own.

Every action it picks is one that ``legal_actions`` lists. Ties are broken
with the rng passed in, so the same rng gives the same moves (ground rule
3). Numbers within ``TIE`` (1e-9) of each other count as a tie, and win
chances are rounded to 12 decimal places, so the moves are the same on every
computer. Python and numpy only, so it can run in the browser.
"""

from __future__ import annotations

import numpy as np

from bots.odds import win_chance
from engine.actions import Attack, EndAttack, Fortify, MoveIn, Place, SkipFortify, TradeCards
from engine.cards import valid_sets
from engine.game import trade_value
from engine.map_classic import (
    CONTINENT_TERRITORIES,
    NEIGHBOURS,
    NUM_CONTINENTS,
    NUM_TERRITORIES,
    TERRITORY_CONTINENT,
    connected_groups,
)
from engine.state import GameState

#: Attack while the blitz win chance is at least this.
ATTACK_CHANCE = 0.7
#: With no capture yet this turn, one attack this likely is worth it for the card.
CARD_CHANCE = 0.6
#: An enemy stack with at least this chance of taking a border territory of a
#: continent the bot owns puts it under pressure.
PRESSURE_CHANCE = 0.5

#: Numbers this close count as equal when comparing options, like
#: HeuristicBot's ``TIE``. Win chances can differ in their last binary digit
#: between computers, so exact comparisons could break ties differently.
TIE = 1e-9

_CONTINENT_OF = TERRITORY_CONTINENT.tolist()
_TERRITORIES = range(NUM_TERRITORIES)


def top_items(options: list) -> list:
    """The items with the highest score from ``(score, item)`` pairs, in the
    order given. Scores are numbers or tuples of numbers, compared from the
    first number on. Numbers within ``TIE`` of the highest count as equal:
    for tuples, every score whose first number is within ``TIE`` of the
    highest first number stays in, then the same for the second number among
    those, and so on."""
    if not isinstance(options[0][0], tuple):
        top = max(score for score, _ in options)
        return [item for score, item in options if score >= top - TIE]
    for i in range(len(options[0][0])):
        top = max(score[i] for score, _ in options)
        options = [o for o in options if o[0][i] >= top - TIE]
    return [item for _, item in options]


class GreedyBot:
    """Follows the fixed rules in this module's docstring. Ties are broken
    with ``rng``. Use one bot per seat per game: it remembers its target
    continent between moves."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.target = None  # the target continent it chose last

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
        (see ``top_items``) are broken with the rng."""
        best = top_items(options)
        if len(best) == 1:
            return best[0]
        return best[int(self.rng.integers(len(best)))]

    def target_continent(self, owners: list, me: int) -> int | None:
        """The continent to push into: of those it doesn't own yet and can
        attack into, the one it owns the largest share of. None if it can't
        attack anywhere (it owns every territory)."""
        reachable = [False] * NUM_CONTINENTS
        for t in _TERRITORIES:
            if owners[t] != me and not reachable[_CONTINENT_OF[t]]:
                if any(owners[n] == me for n in NEIGHBOURS[t]):
                    reachable[_CONTINENT_OF[t]] = True
        options = []
        for c in range(NUM_CONTINENTS):
            if reachable[c]:
                members = CONTINENT_TERRITORIES[c]
                options.append((sum(owners[t] == me for t in members) / len(members), c))
        if not options:
            return None
        tied = top_items(options)
        if self.target not in tied:
            self.target = tied[0] if len(tied) == 1 else tied[int(self.rng.integers(len(tied)))]
        return self.target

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
        mode = state.rules.dice_mode

        # Under pressure: a border of a continent it owns could fall.
        threatened = []
        for c in range(NUM_CONTINENTS):
            members = CONTINENT_TERRITORIES[c]
            if any(owners[t] != me for t in members):
                continue
            for t in members:
                enemies = [armies[n] for n in NEIGHBOURS[t] if owners[n] != me]
                if enemies and max(enemies) >= 2:
                    chance = win_chance(max(enemies) - 1, armies[t], mode)
                    if chance >= PRESSURE_CHANCE:
                        threatened.append(((chance, sum(enemies) - armies[t]), t))
        if threatened:
            return Place(self._best(threatened), left)

        # Otherwise get ready to attack into the target continent.
        target = self.target_continent(owners, me)
        options = []
        for t in _TERRITORIES:
            if owners[t] != me:
                continue
            weakest = [armies[n] for n in NEIGHBOURS[t] if owners[n] != me and _CONTINENT_OF[n] == target]
            if weakest:
                options.append((armies[t] - min(weakest), t))
        return Place(self._best(options), left)

    def _attack(self, state: GameState):
        me = state.current_player
        owners, armies = state.owners.tolist(), state.armies.tolist()
        mode = state.rules.dice_mode
        target = self.target_continent(owners, me)
        held = state.territory_counts().tolist()
        strong, easy = [], []
        for source in _TERRITORIES:
            if owners[source] != me or armies[source] < 2:
                continue
            spare = armies[source] - 1
            for t in NEIGHBOURS[source]:
                defender = owners[t]
                if defender == me:
                    continue
                chance = win_chance(spare, armies[t], mode)
                if chance < CARD_CHANCE:
                    continue
                attack = Attack(source, t, blitz=True, commit=spare)
                if chance >= ATTACK_CHANCE:
                    knockout = held[defender] == 1
                    cards = len(state.hands[defender]) if knockout else 0
                    score = (knockout, cards, _CONTINENT_OF[t] == target, -armies[t], chance)
                    strong.append((score, attack))
                else:
                    easy.append((chance, attack))
        if strong:
            return self._best(strong)
        if easy and not state.captured_this_turn:
            return self._best(easy)
        return EndAttack()

    def _move_in(self, state: GameState):
        source, _, fewest = state.pending_move_in
        me = state.current_player
        armies = int(state.armies[source])
        most = armies - 1
        if any(state.owners[n] != me for n in NEIGHBOURS[source]):
            # Same as the "half" choice in actions.move_in_choices.
            return MoveIn(min(max(armies // 2, fewest), most))
        return MoveIn(most)

    def _fortify(self, state: GameState):
        me = state.current_player
        owners, armies = state.owners.tolist(), state.armies.tolist()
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
        threat = [(sum(armies[n] for n in NEIGHBOURS[t] if owners[n] != me) - armies[t], t) for t in reach[source]]
        return Fortify(source, self._best(threat), armies[source] - 1)
