"""Named features for HeuristicBot (CLAUDE.md section 6, stage 1).

HeuristicBot scores every candidate move with ``weights · features`` and
plays the best. This module works out the features; bots/heuristic_bot.py
holds the weights and makes the choice.

``FEATURES`` lists every feature with its group and what it measures. Each is
roughly 0 to 1; a few are changes, roughly -1 to 1. A feature that doesn't
apply to a kind of move is 0 for it, and "doing nothing" (ending attacks,
skipping a trade or a fortify) scores 0 on everything, so it's the bar the
other choices must clear. Where a feature is about the board after a move
whether it's an attack or ending attacks (``leaves_prey``), an attack scores
the change it makes and ending attacks scores 0, which ranks the moves the
same way as scoring both. Many attack features are multiplied by ``W``, the
attack's exact blitz win chance: they're what a capture would bring, so they
count as expected values.

**Placing, moving in and fortifying** also count how much they improve the
best attack the bot could then make (bots/heuristic_bot.py): the features of
the new best-scoring attack, less those of the old. So the bot puts troops
where they'll attack what it wants to attack, judged with the same weights.

**Public information only.** A ``Context`` reads the board, whose turn it
is, the bot's own hand, how many cards everyone holds and the bot's
``Memory`` (bots/memory.py), which includes the traded cards known to be in
the draw pile. It never reads other players' cards or the draw pile itself
(CLAUDE.md section 6).

**Trade or wait** (the ``cards`` group, M5 step 1). Skipping an optional
trade scores only ``cards_held``; each set's features say what waiting might
add (``wait_for_ten``: the odds of the next card, from bots/deck.py), whether
waiting still ends in a forced trade at 5 next turn, and how much the armies
are needed now: against a threat to a continent I own, or for a knockout
they'd make possible.

**Knockouts this turn** (``kill_*``, M5 step 1) come from the knockout
planner (bots/knockout.py): the chance of taking every territory the
defender holds this turn, from one stack or several, if I start with this
attack, and what their cards would bring: a trade straight away, the armies
of the forced trades, and the chance of a second knockout after.

**Exact dice.** Win chances and expected losses come from the exact blitz
tables in engine/battle.py, with the game's dice mode (Balanced Blitz by
default: SMG Studio's method, used with permission), never from sampling.
Stacks of 256 or more are looked up rounded by less than 1%, so that long
stalemates with huge stacks stay fast (``blitz_stats`` in bots/odds.py).

Python and numpy only, so it can run in the browser.
"""

from __future__ import annotations

from typing import NamedTuple

from bots.deck import deck_size, forced_trade_armies, next_card_odds, symbol_counts, ten_or_wild_chance
from bots.knockout import KO_MAX, Planner
from bots.odds import blitz_stats
from engine.cards import MUST_TRADE_AT, ONE_OF_EACH_VALUE, fixed_value, is_wild
from engine.game import trade_value
from engine.map_classic import (
    CONTINENT_BONUS,
    CONTINENT_TERRITORIES,
    NEIGHBOURS,
    NUM_CONTINENTS,
    NUM_TERRITORIES,
    TERRITORY_CONTINENT,
)

# ---- The features ------------------------------------------------------------------

#: (name, group, what it measures). "W" is the attack's blitz win chance.
FEATURES: tuple[tuple[str, str, str], ...] = (
    # Decisions: a fixed score for acting at all. Doing nothing scores 0.
    ("attack", "decision", "1 for every attack: the fixed cost (or pull) of attacking at all"),
    ("fortify", "decision", "1 for every fortify"),
    ("trade", "decision", "1 for every card trade"),
    # Board
    ("win_chance", "board", "attack: W, the exact chance the blitz takes the territory"),
    ("expected_losses", "board", "attack: expected attacking troops lost, as a share of all my troops"),
    ("expected_kills", "board", "attack: expected defending troops killed, as a share of all the defender's troops"),
    ("continent_income", "board", "attack: W x how much taking it raises my continent progress, each continent counted by bonus / 7 (continent_progress with INCOME_VALUE): big bonuses count most over a long game"),
    ("continent_holdable", "board", "attack: W x how much taking it raises my continent progress, each continent counted by bonus per border territory (continent_progress with CONTINENT_VALUE): easy to hold counts most"),
    ("takes_continent", "board", "attack: W x bonus / 7 if taking it completes a continent"),
    ("breaks_continent", "board", "attack: W x bonus / 7 if the defender owns that whole continent"),
    ("earns_card", "board", "attack: W if I haven't captured anything yet this turn, so a capture earns a card"),
    ("border_exposure", "board", "place, move in, fortify: change in exposure of the territories it changes (negative is safer); exposure is enemy armies next to a territory / (those + its armies)"),
    ("stack", "board", "place: share of my troops on the territory that gets the armies, afterwards; fortify: how much it grows the bigger front-line stack of the two territories, as a share of my troops (front line: next to an enemy)"),
    ("trade_armies", "board", "trade: armies the set pays, +2 territory bonus included, / 10"),
    ("cards_held", "board", "trade or skip it: cards I'd hold afterwards / 5"),
    ("spends_wild", "board", "trade: wild cards in the set / 2"),
    # Cards: trade now or wait (only trades and skipping them)
    ("wait_for_ten", "cards", "trade: the chance my next card is a wild or turns my hand into one holding a 10 x (10 - what this set pays) / 10: what waiting might add. The odds come from the unseen cards (the deck less my hand and the traded cards known to be in the pile; bots/deck.py). Fixed cards only"),
    ("forced_next_turn", "cards", "trade: 1 if I hold 4 or more cards, so if I wait and draw a card I must trade at 5 next turn anyway"),
    ("trade_defends", "cards", "trade: how much the set's armies cut the biggest threat to a continent I own, if they and my reinforcements all went on the territory there that most needs them: the cut in the best enemy stack's blitz chance of taking it x bonus / 7"),
    ("trade_knockout", "cards", "trade: how much the set's armies raise my best chance of knocking out a player holding cards this turn (the knockout planner, with my reinforcements and the set's armies placed first)"),
    # Threats and the leader
    ("target_strength", "threats", "attack: W x the defender's strength, the average of its shares of territories, troops and income"),
    ("target_income", "threats", "attack: W x the armies the defender got last turn (cards included) / the most anyone got"),
    ("target_closeness", "threats", "attack: W x how close the defender is to winning, (its share of territories)^2"),
    ("leader_gap", "threats", "attack: W x how much stronger the leader is than the next player (ratio - 1, at most 1), if the defender is the leader"),
    ("press_win", "threats", "attack: W x how close I am to winning, (my share of territories)^2"),
    ("removes_threat", "threats", "attack: W x the threat the target's stack poses to a continent I own: its blitz chance of taking a territory there x bonus / 7"),
    ("defend_continent", "threats", "place, move in, fortify: how much it cuts the chance that the strongest enemy stack next door takes a territory of a continent I own, x bonus / 7"),
    ("feeds_leader", "threats", "attack: dominance x expected losses (of all my troops), when neither I nor the defender is the leader: fighting each other feeds the leader"),
    ("contain_leader", "threats", "place, fortify: dominance x how much it raises my armies on the territories next to the leader's biggest stack, compared with that stack (at most 1), if I'm not the leader"),
    # Knockout chains
    ("knockout", "knockout", "attack: W if it's the defender's last territory"),
    ("knockout_cards", "knockout", "attack: W x what that knockout pays in cards: 1 if theirs and mine make 5 or more (a trade straight away), otherwise their cards / 5"),
    ("prey", "knockout", "attack: W x how easy and rewarding the defender is to knock out soon: their cards / 5 x (1 - their troops / mine) x (1 - (their territories - 1) / 8)"),
    ("my_knockout_risk", "knockout", "attack, trade: change in my own risk of being such prey, my cards / 5 x (1 - my troops / the strongest opponent's)"),
    ("leaves_prey", "knockout", "attack (ending attacks scores 0): the change it makes to how easy and rewarding the defender is for the leader to knock out next turn, if the defender holds cards and borders the leader and neither of us is the leader: what their cards pay the leader x (1 - their troops / the leader's troops and income) x (1 - (their territories - 1) / 8)"),
    ("kill_chance", "knockout", "attack: the knockout planner's chance of taking every territory the defender holds this turn, starting with this attack (bots/knockout.py; W itself on their last territory; 0 if they hold more than 4)"),
    ("kill_cards", "knockout", "attack: kill_chance x what their cards give me: 1 if theirs and mine make 5 or more (a trade straight away), otherwise their cards / 5"),
    ("kill_armies", "knockout", "attack: kill_chance x the armies the forced trades after that knockout would pay mid-turn / 10 (their cards drawn from the unseen ones)"),
    ("kill_chain", "knockout", "attack: kill_chance x the best chance of knocking out another player this turn after it, with those armies placed first: a knockout chain"),
    # Greed limits
    ("thin_after", "greed", "attack: W x the chance the strongest enemy stack next to the captured territory takes it back, if the troops expected to survive all move in"),
    ("bonus_breaks", "greed", "attack: W if it breaks a player's continent bonus after I've already broken another player's this turn"),
    ("becomes_leader", "greed", "attack: W x my lead in territories after it (/ 7, at most 1) x the share of the board I don't own: leading early makes me a target"),
    ("bonus_retaliation", "greed", "attack: W x how well the defender can hit back, if it breaks their continent bonus: their armies next to my territories / (those + my armies next to theirs)"),
    # Relationships (from Memory)
    ("truce_partner", "relations", "attack: how long my border with the defender has been quiet: quiet turns / 8, at most 1"),
    ("hit_back", "relations", "attack: W x how much the defender has attacked me lately (fading; 3 attacks = 1)"),
    ("grudge", "relations", "attack: W x the defender's slower-fading record against me: territories taken / 4 + bonuses broken + truces broken, at most 1"),
    ("ongoing_war", "relations", "attack: W x how much I've attacked the defender lately (3 attacks = 1): carrying on a fight, not starting a new one"),
    ("join_in", "relations", "attack: W x how much the others have attacked the defender lately (4 attacks = 1), if the defender is the leader"),
    ("bonus_truce", "relations", "attack: W x how long the defender has left my continent bonus alone while able to break it (turns / 4, at most 1), if it breaks their bonus: tit-for-tat on bonuses"),
    ("kingmaking", "relations", "attack: W x the leader's gap, if it knocks out a player who isn't the leader, I'm not the leader, and the cards don't pay a trade straight away"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f[0] for f in FEATURES)
FEATURE_GROUPS: dict[str, str] = {name: group for name, group, _ in FEATURES}
GROUPS: tuple[str, ...] = tuple(dict.fromkeys(group for _, group, _ in FEATURES))
INDEX: dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}
NUM_FEATURES = len(FEATURES)

(
    ATTACK, FORTIFY, TRADE,
    WIN_CHANCE, EXPECTED_LOSSES, EXPECTED_KILLS, CONTINENT_INCOME, CONTINENT_HOLDABLE, TAKES_CONTINENT,
    BREAKS_CONTINENT, EARNS_CARD, BORDER_EXPOSURE, STACK, TRADE_ARMIES, CARDS_HELD, SPENDS_WILD,
    WAIT_FOR_TEN, FORCED_NEXT_TURN, TRADE_DEFENDS, TRADE_KNOCKOUT,
    TARGET_STRENGTH, TARGET_INCOME, TARGET_CLOSENESS, LEADER_GAP, PRESS_WIN, REMOVES_THREAT, DEFEND_CONTINENT,
    FEEDS_LEADER, CONTAIN_LEADER,
    KNOCKOUT, KNOCKOUT_CARDS, PREY, MY_KNOCKOUT_RISK, LEAVES_PREY, KILL_CHANCE, KILL_CARDS, KILL_ARMIES, KILL_CHAIN,
    THIN_AFTER, BONUS_BREAKS, BECOMES_LEADER, BONUS_RETALIATION,
    TRUCE_PARTNER, HIT_BACK, GRUDGE, ONGOING_WAR, JOIN_IN, BONUS_TRUCE, KINGMAKING,
) = range(NUM_FEATURES)  # fmt: skip
assert FEATURE_NAMES[KINGMAKING] == "kingmaking" and FEATURE_NAMES[STACK] == "stack"
assert FEATURE_NAMES[LEAVES_PREY] == "leaves_prey" and FEATURE_NAMES[BONUS_TRUCE] == "bonus_truce"
assert FEATURE_NAMES[WAIT_FOR_TEN] == "wait_for_ten" and FEATURE_NAMES[KILL_CHAIN] == "kill_chain"

#: The features added in M5 step 1 (trade or wait, the knockout planner).
#: They cost time to work out, so a bot whose weight for one is 0 skips it
#: (``Context(skip=...)``): bots without them play exactly as before.
SKIPPABLE: frozenset[int] = frozenset(
    {WAIT_FOR_TEN, FORCED_NEXT_TURN, TRADE_DEFENDS, TRADE_KNOCKOUT, KILL_CHANCE, KILL_CARDS, KILL_ARMIES, KILL_CHAIN}
)
_KILL = frozenset({KILL_CHANCE, KILL_CARDS, KILL_ARMIES, KILL_CHAIN})

#: Quiet turns for a full-strength truce_partner (bots/memory.py counts them).
TRUCE_FULL = 8
#: Turns of leaving my bonus alone for a full-strength bonus_truce
#: (bots/memory.py counts them).
RESPECT_FULL = 4

# ---- The map -----------------------------------------------------------------------

_CONTINENT_OF = TERRITORY_CONTINENT.tolist()
_BONUS = CONTINENT_BONUS.tolist()
_SIZE = [len(m) for m in CONTINENT_TERRITORIES]
_TERRITORIES = range(NUM_TERRITORIES)


def _entry_territories(c: int) -> int:
    """Territories of continent ``c`` that border another continent."""
    return sum(any(_CONTINENT_OF[n] != c for n in NEIGHBOURS[t]) for t in CONTINENT_TERRITORIES[c])


#: How much each continent is worth holding: its bonus per territory that
#: borders another continent (the ones to guard), scaled so the best is 1.
#: Australia 1, North America 0.83, Asia 0.7, Europe 0.63, South America
#: and Africa 0.5.
_PER_ENTRY = [_BONUS[c] / _entry_territories(c) for c in range(NUM_CONTINENTS)]
CONTINENT_VALUE: tuple[float, ...] = tuple(v / max(_PER_ENTRY) for v in _PER_ENTRY)

#: How much each continent pays: its bonus / 7, so Asia is 1, North America
#: and Europe 0.71, Africa 0.43, South America and Australia 0.29.
INCOME_VALUE: tuple[float, ...] = tuple(b / 7 for b in _BONUS)


def continent_progress(owners, player: int, value=CONTINENT_VALUE) -> float:
    """How far ``player`` has got towards continents: the sum over continents
    of value x (share of it they own)^2, with ``CONTINENT_VALUE`` (easy to
    hold) or ``INCOME_VALUE`` (big bonus). Owning more of a continent always
    raises it, and the last territories count most. ``owners`` is a list or
    array of owners by territory."""
    total = 0.0
    for c, members in enumerate(CONTINENT_TERRITORIES):
        mine = sum(1 for t in members if owners[t] == player)
        total += value[c] * (mine / len(members)) ** 2
    return total


# ---- The board -----------------------------------------------------------------------


class BoardStats(NamedTuple):
    """Public facts about the board, by player (0 for players who are out).

    - ``territories``, ``troops``: what each player holds on the board.
    - ``income``: the armies they'd get at the start of a turn, before
      cards: ``max(3, territories // 3)`` plus continent bonuses.
    - ``continent_owner``: who owns each whole continent, or -1.
    - ``strength``: the average of a player's shares of all territories, all
      troops and all income. The strengths of players still in add up to 1.
    - ``leader``: the strongest player (the lowest seat on a tie).
    - ``dominance``: how much stronger the leader is than the next player,
      ``strength ratio - 1``, from 0 to at most 1 (twice as strong).
    """

    territories: list
    troops: list
    income: list
    continent_owner: list
    strength: list
    leader: int
    dominance: float


def board_stats(owners: list, armies: list, num_players: int) -> BoardStats:
    """``BoardStats`` for a board given as lists of owners and armies."""
    n = num_players
    territories = [0] * n
    troops = [0] * n
    for o, a in zip(owners, armies):
        territories[o] += 1
        troops[o] += a
    continent_owner = []
    for members in CONTINENT_TERRITORIES:
        first = owners[members[0]]
        for t in members:
            if owners[t] != first:
                continent_owner.append(-1)
                break
        else:
            continent_owner.append(first)
    income = [max(3, k // 3) if k else 0 for k in territories]
    for c, o in enumerate(continent_owner):
        if o >= 0:
            income[o] += _BONUS[c]
    all_troops = max(1, sum(troops))
    all_income = max(1, sum(income))
    strength = [
        (territories[p] / NUM_TERRITORIES + troops[p] / all_troops + income[p] / all_income) / 3
        if territories[p]
        else 0.0
        for p in range(n)
    ]
    leader = max(range(n), key=lambda p: (strength[p], -p))
    second = max((strength[p] for p in range(n) if p != leader), default=0.0)
    dominance = min(1.0, max(0.0, strength[leader] / second - 1)) if second > 0 else 0.0
    return BoardStats(territories, troops, income, continent_owner, strength, leader, dominance)


# ---- One decision's worth of features ---------------------------------------------------


def dense(terms) -> list[float]:
    """A full feature vector (one number per feature) from ``(index, value)``
    terms. Terms for the same feature add up."""
    f = [0.0] * NUM_FEATURES
    for i, x in terms:
        f[i] += x
    return f


def as_dict(vector) -> dict[str, float]:
    """A feature vector as ``{name: value}``."""
    return dict(zip(FEATURE_NAMES, vector))


class Context:
    """What the features need about one moment, from one player's view.

    Built once per decision from ``state``, the player ``me`` and their
    ``memory`` (None means no memory: every relationship is 0). It copies the
    board and works out the per-player facts up front; per-territory facts
    are worked out when first asked for and kept. Feature methods return
    lists of ``(feature index, value)`` terms, which ``dense`` turns into a
    vector.

    ``next_turn=True`` is for fortifying, the end of the turn: attacks it
    considers are next turn's, so a first capture would earn a card again.

    ``skip`` is a set of feature indices from ``SKIPPABLE`` not to work out
    (HeuristicBot passes those it gives weight 0, as they cost time).
    """

    def __init__(self, state, me: int, memory=None, next_turn: bool = False, skip=frozenset()) -> None:
        self.state = state
        self.me = me
        self.memory = memory
        self.skip = skip
        self.kill_on = not _KILL <= skip
        self.mode = state.rules.dice_mode
        self.cards_in_play = state.rules.card_mode != "none"
        self.owners = owners = state.owners.tolist()
        self.armies = armies = state.armies.tolist()
        n = state.num_players
        self.stats = stats = board_stats(owners, armies, n)
        territories, troops = stats.territories, stats.troops
        self.leader, self.dominance = stats.leader, stats.dominance

        # Card counts are public; the cards themselves only for my own hand.
        self.hand = state.hands[me]
        self.cards = [len(h) for h in state.hands]
        to_place = state.armies_to_place if state.current_player == me else 0
        self.my_troops = max(1, troops[me] + to_place)
        self.my_count = [sum(1 for t in members if owners[t] == me) for members in CONTINENT_TERRITORIES]
        self.captured = state.captured_this_turn and not next_turn
        self.opponents = [p for p in range(n) if p != me and territories[p] > 0]
        self.strongest = max((troops[p] for p in self.opponents), default=0)
        self.risk_now = self.risk(len(self.hand), self.my_troops)
        # Losing troops can only raise the risk if I hold cards and someone is
        # stronger than me (risk() is 0 otherwise).
        self.at_risk = bool(self.hand) and self.cards_in_play and self.strongest > 0
        self.closeness = [(k / NUM_TERRITORIES) ** 2 for k in territories]
        self.most_other_territories = max((territories[p] for p in self.opponents), default=0)

        # The leader, from where I sit. Fighting someone else feeds them
        # (feeds_leader); armies next to their biggest stack contain it
        # (contain_leader); weak players holding cards are their prey
        # (leaves_prey).
        leader = self.leader
        self.other_leader = leader != me and self.dominance > 0
        self.big_stack: int | None = None
        self.next_to_big: frozenset = frozenset()
        self.contain_now = 0
        if self.other_leader:
            big = max((t for t in _TERRITORIES if owners[t] == leader), key=lambda t: (armies[t], -t))
            self.big_stack = big
            self.next_to_big = frozenset(x for x in NEIGHBOURS[big] if owners[x] == me)
            self.contain_now = sum(armies[x] for x in self.next_to_big)
        self.leader_strike = troops[leader] + stats.income[leader]

        # Relationships, read once from memory (bots/memory.py).
        zero = [0.0] * n
        self.truce, self.aggression, self.grudge, self.war, self.others_on = (list(zero) for _ in range(5))
        self.respect = list(zero)
        income_seen = list(stats.income)
        self.broken_this_turn: frozenset = frozenset()
        if memory is not None:
            attacks = memory.attacks
            for d in self.opponents:
                self.truce[d] = min(1.0, memory.quiet[me][d] / TRUCE_FULL)
                self.aggression[d] = min(1.0, attacks[d][me] / 3)
                self.grudge[d] = min(
                    1.0, memory.taken[d][me] / 4 + memory.bonuses_broken[d][me] + memory.truces_broken[d][me]
                )
                self.war[d] = min(1.0, attacks[me][d] / 3)
                on_d = sum(row[d] for row in attacks) - attacks[me][d] - attacks[d][d]
                self.others_on[d] = min(1.0, on_d / 4)
                self.respect[d] = min(1.0, memory.bonus_respect[d][me] / RESPECT_FULL)
            for p in range(n):
                if memory.income[p] is not None and territories[p]:
                    income_seen[p] = memory.income[p]
            if state.current_player == me:
                self.broken_this_turn = frozenset(memory.broken_this_turn)
        most_income = max([income_seen[p] for p in range(n) if territories[p]] + [1])
        self.income_share = [income_seen[p] / most_income if territories[p] else 0.0 for p in range(n)]

        self._enemy_adjacent: dict[int, int] = {}
        self._defender: dict[int, tuple] = {}
        self._target: dict[int, tuple] = {}
        self._threat: dict[int, float] = {}
        self._hit_back: dict[int, float] = {}
        self._prey_now: dict[int, float | None] = {}
        self._take: dict[tuple[int, int], float] = {}
        self._planner: Planner | None = None
        self._kill: dict[tuple[int, int, int], list] = {}
        self._kill_armies: dict[int, float] = {}
        self._kill_chain: dict[int, float] = {}
        self._defends: dict[int, float] = {}
        self._knockout_gain: dict[int, float] = {}
        self._ten: float | None = None

    # -- Small facts --

    def enemy_adjacent(self, t: int) -> int:
        """Armies next to ``t`` held by anyone but me."""
        got = self._enemy_adjacent.get(t)
        if got is None:
            owners, armies, me = self.owners, self.armies, self.me
            got = sum(armies[x] for x in NEIGHBOURS[t] if owners[x] != me)
            self._enemy_adjacent[t] = got
        return got

    def exposure(self, t: int, armies: int) -> float:
        """Enemy armies next to ``t`` / (those + ``armies``); 0 with no enemy next door."""
        enemy = self.enemy_adjacent(t)
        return enemy / (enemy + armies) if enemy else 0.0

    def guard(self, t: int) -> float:
        """bonus / 7 if ``t`` is in a continent I own whole, else 0."""
        c = _CONTINENT_OF[t]
        return _BONUS[c] / 7 if self.stats.continent_owner[c] == self.me else 0.0

    def take_chance(self, t: int, armies: int) -> float:
        """The best blitz chance any enemy stack next to ``t`` has of taking
        it if it holds ``armies`` (1 if it holds none and a stack could come)."""
        key = (t, armies)
        best = self._take.get(key)
        if best is None:
            owners, stacks, me, mode = self.owners, self.armies, self.me, self.mode
            best = 0.0
            for x in NEIGHBOURS[t]:
                if owners[x] != me and stacks[x] >= 2:
                    if armies <= 0:
                        best = 1.0
                        break
                    chance = blitz_stats(stacks[x] - 1, armies, mode)[0]
                    if chance > best:
                        best = chance
            self._take[key] = best
        return best

    def threat_from(self, n: int) -> float:
        """The biggest threat enemy territory ``n``'s stack poses to a
        continent I own: its chance of taking a neighbouring territory there
        x bonus / 7."""
        got = self._threat.get(n)
        if got is None:
            got = 0.0
            attackers = self.armies[n] - 1
            if attackers >= 1:
                for b in NEIGHBOURS[n]:
                    if self.owners[b] == self.me:
                        g = self.guard(b)
                        if g:
                            # 0 armies: just captured, waiting for the move-in.
                            held = self.armies[b]
                            chance = blitz_stats(attackers, held, self.mode)[0] if held > 0 else 1.0
                            got = max(got, g * chance)
            self._threat[n] = got
        return got

    def risk(self, cards: int, troops: float) -> float:
        """The risk of being knockout prey: my cards / 5 x (1 - my troops /
        the strongest opponent's), each part 0 to 1."""
        if not self.cards_in_play or cards <= 0 or self.strongest <= 0:
            return 0.0
        return min(1.0, cards / 5) * min(1.0, max(0.0, 1 - troops / self.strongest))

    def hit_back_power(self, d: int) -> float:
        """How well player ``d`` can hit back at me: their armies on
        territories next to mine / (those + my armies on territories next to
        theirs). 0 if none of theirs borders mine."""
        got = self._hit_back.get(d)
        if got is None:
            owners, armies, me = self.owners, self.armies, self.me
            theirs = mine = 0
            for t in _TERRITORIES:
                o = owners[t]
                if o == d and any(owners[x] == me for x in NEIGHBOURS[t]):
                    theirs += armies[t]
                elif o == me and any(owners[x] == d for x in NEIGHBOURS[t]):
                    mine += armies[t]
            got = theirs / (theirs + mine) if theirs else 0.0
            self._hit_back[d] = got
        return got

    def feeds(self, d: int) -> float:
        """The leader's dominance if neither I nor ``d`` is the leader (my
        losses fighting ``d`` then feed the leader), else 0."""
        return self.dominance if self.other_leader and d != self.leader else 0.0

    def prey_for_leader(self, d: int, troops: float, territories: float) -> float:
        """How easy and rewarding player ``d`` would be for the leader to
        knock out next turn if they held ``troops`` on ``territories``: what
        their cards pay the leader (1 if both hands make a trade straight
        away, else their cards / 5) x (1 - their troops / the leader's troops
        and income) x (1 - (their territories - 1) / 8)."""
        if territories < 1:
            return 0.0
        cards = self.cards[d]
        payout = 1.0 if self.cards[self.leader] + cards >= MUST_TRADE_AT else min(1.0, cards / 5)
        return payout * max(0.0, 1 - troops / self.leader_strike) * max(0.0, 1 - (territories - 1) / 8)

    def prey_now(self, d: int) -> float | None:
        """``prey_for_leader`` for ``d`` as the board stands, or None if
        ``d`` can't be the leader's prey: they hold no cards, are the leader,
        don't border the leader, or I'm the leader."""
        if d in self._prey_now:
            return self._prey_now[d]
        got = None
        leader, owners = self.leader, self.owners
        if self.cards_in_play and self.cards[d] and d != leader and self.me != leader:
            if any(owners[t] == d and any(owners[x] == leader for x in NEIGHBOURS[t]) for t in _TERRITORIES):
                got = self.prey_for_leader(d, self.stats.troops[d], self.stats.territories[d])
        self._prey_now[d] = got
        return got

    def contain(self, change: int) -> float:
        """contain_leader for changing my armies next to the leader's
        biggest stack by ``change``."""
        if not change or self.big_stack is None:
            return 0.0
        a = self.armies[self.big_stack]
        now = self.contain_now
        return self.dominance * (min(1.0, (now + change) / a) - min(1.0, now / a))

    # -- Attacks --

    def defender_terms(self, d: int) -> tuple[list, list]:
        """The attack terms that depend only on the defender ``d``:
        ``(U, V)``, where U counts as it is and V is multiplied by W."""
        got = self._defender.get(d)
        if got is not None:
            return got
        me, stats = self.me, self.stats
        U = [(ATTACK, 1.0)]
        if self.truce[d]:
            U.append((TRUCE_PARTNER, self.truce[d]))
        V = [
            (WIN_CHANCE, 1.0),
            (TARGET_STRENGTH, stats.strength[d]),
            (TARGET_INCOME, self.income_share[d]),
            (TARGET_CLOSENESS, self.closeness[d]),
            (PRESS_WIN, self.closeness[me]),
        ]
        if self.cards_in_play and not self.captured:
            V.append((EARNS_CARD, 1.0))
        if d == self.leader:
            if self.dominance:
                V.append((LEADER_GAP, self.dominance))
            if self.others_on[d]:
                V.append((JOIN_IN, self.others_on[d]))
        mine = stats.territories[me]
        lead = (mine + 1 - self.most_other_territories) / 7
        if lead > 0:
            V.append((BECOMES_LEADER, min(1.0, lead) * (1 - (mine + 1) / NUM_TERRITORIES)))
        for index, value in ((HIT_BACK, self.aggression[d]), (GRUDGE, self.grudge[d]), (ONGOING_WAR, self.war[d])):
            if value:
                V.append((index, value))
        if self.cards_in_play and self.cards[d]:
            prey = (
                min(1.0, self.cards[d] / 5)
                * max(0.0, 1 - stats.troops[d] / self.my_troops)
                * max(0.0, 1 - (stats.territories[d] - 1) / 8)
            )
            if prey:
                V.append((PREY, prey))
        if stats.territories[d] == 1:
            V.append((KNOCKOUT, 1.0))
            payout = 0.0
            if self.cards_in_play and self.cards[d]:
                payout = 1.0 if len(self.hand) + self.cards[d] >= MUST_TRADE_AT else self.cards[d] / 5
                V.append((KNOCKOUT_CARDS, payout))
            if d != self.leader and me != self.leader and self.dominance and payout < 1:
                V.append((KINGMAKING, self.dominance * (1 - payout)))
        got = (U, V)
        self._defender[d] = got
        return got

    def target_terms(self, n: int) -> tuple[list, list]:
        """All the attack terms for enemy territory ``n`` that don't depend on
        how many troops attack: ``(U, V)``, where V is multiplied by W."""
        got = self._target.get(n)
        if got is not None:
            return got
        d = self.owners[n]
        U, V = self.defender_terms(d)
        V = list(V)
        c = _CONTINENT_OF[n]
        m, size = self.my_count[c], _SIZE[c]
        progress = ((m + 1) ** 2 - m * m) / (size * size)
        V.append((CONTINENT_INCOME, INCOME_VALUE[c] * progress))
        V.append((CONTINENT_HOLDABLE, CONTINENT_VALUE[c] * progress))
        if m + 1 == size:
            V.append((TAKES_CONTINENT, _BONUS[c] / 7))
        if self.stats.continent_owner[c] == d:
            V.append((BREAKS_CONTINENT, _BONUS[c] / 7))
            if any(p != d for p in self.broken_this_turn):
                V.append((BONUS_BREAKS, 1.0))
            power = self.hit_back_power(d)
            if power:
                V.append((BONUS_RETALIATION, power))
            if self.respect[d]:
                V.append((BONUS_TRUCE, self.respect[d]))
        threat = self.threat_from(n)
        if threat:
            V.append((REMOVES_THREAT, threat))
        got = (U, V)
        self._target[n] = got
        return got

    def attack_extras(self, n: int, attackers: int) -> tuple[float, float, float, float, float, float]:
        """The attack features that depend on the troops: ``(W,
        expected_losses, expected_kills, thin, my_knockout_risk,
        leaves_prey)``, where thin_after is ``W x thin`` and feeds_leader is
        ``feeds(defender) x expected_losses``."""
        defenders = self.armies[n]
        win, lost, killed, survivors = blitz_stats(attackers, defenders, self.mode)
        thin = self.take_chance(n, max(1, round(survivors))) if win > 0 else 0.0
        risk = self.risk(len(self.hand), self.my_troops - lost) - self.risk_now if self.risk_now or self.at_risk else 0.0
        d = self.owners[n]
        their_troops = self.stats.troops[d]
        leaves = 0.0
        now = self.prey_now(d)
        if now is not None:
            # Taken: they lose every army there and the territory. Held: they
            # lose what the attack kills when it fails.
            land = self.stats.territories[d]
            after = win * self.prey_for_leader(d, their_troops - defenders, land - 1)
            if win < 1:
                killed_if_held = (killed - win * defenders) / (1 - win)
                after += (1 - win) * self.prey_for_leader(d, their_troops - killed_if_held, land)
            leaves = after - now
        return win, lost / self.my_troops, killed / their_troops, thin, risk, leaves

    def attack_terms(self, n: int, attackers: int, source: int | None = None) -> list:
        """Every term of a blitz on enemy territory ``n`` with ``attackers``
        troops, from ``source`` (needed for the ``kill_*`` terms; without it
        they're left out)."""
        U, V = self.target_terms(n)
        win, losses, kills, thin, risk, leaves = self.attack_extras(n, attackers)
        terms = list(U)
        terms += [(i, win * x) for i, x in V]
        terms += [(EXPECTED_LOSSES, losses), (EXPECTED_KILLS, kills), (THIN_AFTER, win * thin), (MY_KNOCKOUT_RISK, risk)]
        feeds = self.feeds(self.owners[n])
        if feeds:
            terms.append((FEEDS_LEADER, feeds * losses))
        if leaves:
            terms.append((LEAVES_PREY, leaves))
        if source is not None:
            terms += self.kill_terms(source, n, attackers)
        return terms

    # -- Knockouts this turn (the planner) --

    @property
    def planner(self) -> Planner:
        """The knockout planner for this board (bots/knockout.py), made when
        first needed."""
        if self._planner is None:
            self._planner = Planner(self.owners, self.armies, self.me, self.mode)
        return self._planner

    def pile_known(self) -> tuple:
        """The traded cards my memory knows are in the draw pile."""
        return tuple(self.memory.pile_known) if self.memory is not None else ()

    def kill_terms(self, source: int, n: int, attackers: int) -> list:
        """The ``kill_*`` terms of blitzing enemy territory ``n`` from
        ``source`` with ``attackers`` troops."""
        if not self.kill_on:
            return []
        d = self.owners[n]
        if self.stats.territories[d] > KO_MAX:
            return []
        key = (source, n, attackers)
        got = self._kill.get(key)
        if got is not None:
            return got
        chance = self.planner.opening(d, source, n, attackers)[0]
        got = []
        if chance > 0:
            skip = self.skip
            if KILL_CHANCE not in skip:
                got.append((KILL_CHANCE, chance))
            if KILL_CARDS not in skip and self.cards_in_play and self.cards[d]:
                payout = 1.0 if len(self.hand) + self.cards[d] >= MUST_TRADE_AT else self.cards[d] / 5
                got.append((KILL_CARDS, chance * payout))
            if KILL_ARMIES not in skip:
                armies = self.kill_armies(d)
                if armies:
                    got.append((KILL_ARMIES, chance * armies / 10))
            if KILL_CHAIN not in skip:
                chain = self.kill_chain(d)
                if chain:
                    got.append((KILL_CHAIN, chance * chain))
        self._kill[key] = got
        return got

    def kill_armies(self, d: int) -> float:
        """The armies I'd expect from the forced trades after knocking out
        ``d`` and taking their cards (0 if I'd hold fewer than 5)."""
        got = self._kill_armies.get(d)
        if got is None:
            got = 0.0
            if self.cards_in_play and self.cards[d]:
                state = self.state
                got = forced_trade_armies(state.rules, self.hand, self.cards[d], state.sets_traded, self.pile_known())
            self._kill_armies[d] = got
        return got

    def kill_chain(self, d: int) -> float:
        """The best chance of a second knockout this turn once the best plan
        to knock out ``d`` has worked, with the armies of the forced trades
        their cards bring placed first."""
        got = self._kill_chain.get(d)
        if got is None:
            plan = self.planner.best(d)
            got = 0.0 if plan is None else self.planner.next_knockout(plan, int(round(self.kill_armies(d))))
            self._kill_chain[d] = got
        return got

    # -- Placing, moving in, fortifying --

    def place_terms(self, placements) -> list:
        """Terms for placing armies, ``placements`` being ``(territory,
        armies)`` pairs (one, or two for a split), not counting the attacks
        they make possible."""
        armies = self.armies
        exposure = defend = stack = 0.0
        placed = contained = 0
        for t, k in placements:
            a = armies[t]
            exposure += self.exposure(t, a + k) - self.exposure(t, a)
            g = self.guard(t)
            if g:
                defend += g * (self.take_chance(t, a) - self.take_chance(t, a + k))
            if self.enemy_adjacent(t):
                stack += k * (a + k)
            if t in self.next_to_big:
                contained += k
            placed += k
        terms = [(BORDER_EXPOSURE, exposure), (DEFEND_CONTINENT, defend), (STACK, stack / (placed * self.my_troops))]
        if contained:
            terms.append((CONTAIN_LEADER, self.contain(contained)))
        return terms

    def _moved(self, s: int, s_after: int, t: int, t_before: int, t_after: int) -> tuple[float, float]:
        """(exposure change, defend_continent) for troops moving from ``s``
        (left with ``s_after``) to ``t`` (from ``t_before`` to ``t_after``)."""
        a_s = self.armies[s]
        exposure = (self.exposure(t, t_after) - self.exposure(t, t_before)) + (
            self.exposure(s, s_after) - self.exposure(s, a_s)
        )
        defend = 0.0
        g = self.guard(t)
        if g:
            defend += g * (self.take_chance(t, t_before) - self.take_chance(t, t_after))
        g = self.guard(s)
        if g:
            defend += g * (self.take_chance(s, a_s) - self.take_chance(s, s_after))
        return exposure, defend

    def move_in_terms(self, source: int, target: int, armies: int) -> list:
        """Terms for moving ``armies`` into ``target``, just captured from
        ``source``, not counting the attacks they make possible."""
        exposure, defend = self._moved(source, self.armies[source] - armies, target, 0, armies)
        return [(BORDER_EXPOSURE, exposure), (DEFEND_CONTINENT, defend)]

    def fortify_terms(self, source: int, target: int, armies: int) -> list:
        """Terms for fortifying ``armies`` from ``source`` to ``target``, not
        counting the attacks they make possible."""
        a_s, a_t = self.armies[source], self.armies[target]
        exposure, defend = self._moved(source, a_s - armies, target, a_t, a_t + armies)
        stack = 0.0
        if self.enemy_adjacent(target):
            biggest = max(a_t, a_s if self.enemy_adjacent(source) else 0)
            stack = (a_t + armies - biggest) / self.my_troops
        terms = [(FORTIFY, 1.0), (BORDER_EXPOSURE, exposure), (DEFEND_CONTINENT, defend), (STACK, stack)]
        near = self.next_to_big
        contained = armies * ((target in near) - (source in near))
        if contained:
            terms.append((CONTAIN_LEADER, self.contain(contained)))
        return terms

    # -- Cards --

    def trade_terms(self, cards) -> list:
        """Terms for trading ``cards``, a valid set from my hand."""
        gain = trade_value(self.state, self.me, cards)
        armies = gain.armies + gain.bonus_armies
        held = len(self.hand) - 3
        terms = [(TRADE, 1.0), (TRADE_ARMIES, armies / 10), (CARDS_HELD, held / 5)]
        wild = sum(1 for c in cards if is_wild(c))
        if wild:
            terms.append((SPENDS_WILD, wild / 2))
        risk = self.risk(held, self.my_troops + armies) - self.risk_now
        if risk:
            terms.append((MY_KNOCKOUT_RISK, risk))
        skip = self.skip
        if WAIT_FOR_TEN not in skip and self.state.rules.card_mode == "fixed":
            value = fixed_value(cards)
            if value < ONE_OF_EACH_VALUE:
                chance = self.ten_or_wild()
                if chance:
                    terms.append((WAIT_FOR_TEN, chance * (ONE_OF_EACH_VALUE - value) / 10))
        if FORCED_NEXT_TURN not in skip and len(self.hand) >= MUST_TRADE_AT - 1:
            terms.append((FORCED_NEXT_TURN, 1.0))
        if TRADE_DEFENDS not in skip:
            cut = self.defends(gain.armies)
            if cut:
                terms.append((TRADE_DEFENDS, cut))
        if TRADE_KNOCKOUT not in skip:
            more = self.knockout_gain(gain.armies)
            if more:
                terms.append((TRADE_KNOCKOUT, more))
        return terms

    def ten_or_wild(self) -> float:
        """The chance my next card is a wild or turns my whole hand into one
        holding a 10, from the unseen cards (bots/deck.py)."""
        if self._ten is None:
            rules = self.state.rules
            pile = deck_size(rules) - sum(self.cards)  # public: the deck less every hand
            odds = next_card_odds(rules, self.hand, self.pile_known(), pile)
            self._ten = ten_or_wild_chance(symbol_counts(self.hand), odds)
        return self._ten

    def defends(self, armies: int) -> float:
        """How much ``armies`` more cut the biggest threat to a continent I
        own, on top of my armies still to place, if all went on the
        territory there where they cut it most (x bonus / 7)."""
        got = self._defends.get(armies)
        if got is None:
            got = 0.0
            owners, stacks, me = self.owners, self.armies, self.me
            to_place = self.state.armies_to_place if self.state.current_player == me else 0
            for t in _TERRITORIES:
                if owners[t] == me and self.enemy_adjacent(t):
                    g = self.guard(t)
                    if g:
                        a = stacks[t] + to_place
                        cut = g * (self.take_chance(t, a) - self.take_chance(t, a + armies))
                        if cut > got:
                            got = cut
            self._defends[armies] = got
        return got

    def knockout_gain(self, armies: int) -> float:
        """How much ``armies`` more raise my best chance of knocking out a
        player holding cards this turn, on top of my armies still to place
        (the knockout planner, placing them all on the best stack)."""
        got = self._knockout_gain.get(armies)
        if got is None:
            got = 0.0
            victims = [d for d in self.planner.victims() if self.cards[d]] if self.cards_in_play else []
            if victims:
                to_place = self.state.armies_to_place if self.state.current_player == self.me else 0
                planner = self.planner

                def best(extra):
                    plans = [planner.best(d, extra) for d in victims]
                    return max((p.chance for p in plans if p is not None), default=0.0)

                got = best(to_place + armies) - best(to_place)
            self._knockout_gain[armies] = got
        return got

    def skip_trade_terms(self) -> list:
        """Terms for not trading (when that's allowed)."""
        return [(CARDS_HELD, len(self.hand) / 5)]
